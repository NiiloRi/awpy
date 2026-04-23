# ruff: noqa: FBT003
# Polars expressions use positional boolean literals heavily
# (``pl.lit(True)``, ``then(False)``, ``fill_null(False)``). Disabling
# ``FBT003`` at the file level keeps the expressions readable.
"""AWP-specific player analytics.

This module answers the practical coaching questions:

* Who actually uses the AWP? (per-player AWP usage share)
* Where do they hold it? (per-callout / per-facing-bucket breakdown)
* How often do they hold scoped vs unscoped?
* How well do they do from each hold? (kills, deaths while holding, opening
  kills)
* How does all of the above split across CT and T sides?

The layer is rule-based and transparent. Every threshold lives on
:class:`AwpAnalysisConfig`.

Opt-in parse
------------

Because the AWP analytics need properties that are not in the default
:func:`Demo.parse` fetch, the caller must explicitly request them::

    demo.parse(player_props=awpy.awp.AWP_ANALYSIS_PLAYER_PROPS)

If a required column is missing, the helpers raise a clear ``KeyError``
pointing at this constant.

Core concepts
-------------

* **AWP active** — a player tick where ``active_weapon_name`` names the
  AWP. We compare case-insensitively against :data:`AWP_WEAPON_NAMES` so
  both the human-readable ``"AWP"`` (Source 2 schema) and the
  ``"weapon_awp"`` item-name form are accepted.
* **Scoped** — an AWP-active tick where ``zoom_lvl > 0``. Scope toggles
  happen mid-hold all the time (players scope in for the peek, unscope to
  reposition, re-scope), so scope changes do **not** break a hold segment.
  The ``scoped_share`` column on a segment is the fraction of its ticks
  that were scoped.
* **AWP owned** — a player tick where an AWP is in the player's
  ``inventory`` list. Detection is case-insensitive and handles the same
  aliases as active-weapon detection (``"AWP"`` / ``"awp"`` /
  ``"weapon_awp"``). See :func:`_awp_inventory_list_expr`.
* **AWP hold segment** — a contiguous run of AWP-active ticks for a single
  player in a single round where ``place`` and the facing bucket
  (:attr:`AwpAnalysisConfig.n_facing_buckets`) stay constant and the tick
  stream has no gap larger than
  :attr:`AwpAnalysisConfig.tick_gap_threshold`. A run shorter than
  :attr:`AwpAnalysisConfig.min_hold_ticks` is discarded as "pass-through".

Outputs
-------

Three progressively coarser tables:

* :func:`awp_hold_segments` — one row per hold segment (the rawest view;
  join key ``(steamid, round_num, start_tick)``).
* :func:`awp_callout_breakdown` — one row per
  ``(steamid, side, place, facing_bucket)`` summarising hold count,
  duration, and kill/death/opening counts. The "where does this player
  hold AWP most" table.
* :func:`awp_player_summary` — one row per ``(steamid, side)`` with
  AWP-usage shares and overall kill/death/opening stats. The leaderboard
  view.

All three are deterministic: the same demo always yields the same rows
in the same order.

Known limits in this first version
----------------------------------

* Weapon detection is based on ``active_weapon_name``, so a player who has
  the AWP on their back but is holding a pistol does NOT count as
  AWP-active. That is intentional — we are measuring *use*, not possession.
* The facing bucket is a simple yaw slice; pitch is ignored. This is
  deliberately coarse — the goal is "which direction" at a callout, not a
  full look-vector cluster.
* Contact-to-shot latency and first-shot success are **not** computed in
  this version; the schema is friendly to adding them later.
* Visibility integration is not wired in; hold effectiveness is judged by
  kill / death / opening-kill outcomes only.
* Round phase integration is not built in here, but
  :func:`awp_hold_segments` emits ``start_tick`` / ``end_tick`` that can
  be joined to :mod:`awpy.phases` output by the caller.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import polars as pl

if TYPE_CHECKING:
    import awpy.demo

# Case-insensitive set of strings that identify the AWP weapon. demoparser2
# uses ``"AWP"`` in ``active_weapon_name`` on CS2 demos; some older / other
# tooling uses ``"weapon_awp"``. We match both so callers don't have to
# normalise the input themselves.
AWP_WEAPON_NAMES: tuple[str, ...] = ("awp", "weapon_awp")

# Player props that :func:`Demo.parse` must include for the AWP analysis
# helpers to work. Pass this list to ``demo.parse(player_props=...)``
# before calling any function in this module.
AWP_ANALYSIS_PLAYER_PROPS: list[str] = [
    "inventory",
    "active_weapon_name",
    "zoom_lvl",
    "pitch",
    "yaw",
]

_TICK_REQUIRED_COLS: tuple[str, ...] = (
    "round_num",
    "tick",
    "steamid",
    "name",
    "side",
    "place",
    "active_weapon_name",
    "zoom_lvl",
    "yaw",
)


@dataclass(frozen=True)
class AwpAnalysisConfig:
    """Tunables for the AWP analysis helpers.

    Attributes:
        min_hold_ticks: Minimum segment length in ticks. Runs shorter than
            this are treated as pass-through and discarded. The default
            (64) is roughly one second at a 64-tickrate demo.
        tick_gap_threshold: Maximum allowed gap in ticks between two
            consecutive AWP-active ticks before we consider it a new
            segment. Guards against mid-segment death + respawn.
        n_facing_buckets: Number of yaw slices. 16 = 22.5° per bucket, a
            good balance between "which direction" resolution and sample
            size.
        min_kills_for_breakdown: Suppress extremely sparse
            ``(place, bucket)`` cells in the callout breakdown that have
            fewer than this many holds. Set to 0 to keep everything.
        first_shot_success_window_ticks: Maximum gap in ticks between the
            first AWP shot in a hold and a kill by the same player for
            that shot to count as a "first-shot success". Default is 96
            ticks (~1.5s at 64 tickrate) — a loose but conservative
            coaching metric, not a pixel-accurate hit percentage.
        min_hold_time_for_breakdown: Minimum total hold ticks required
            for a ``(place, facing_bucket)`` cell to appear in the
            callout breakdown. Complements ``min_kills_for_breakdown`` for
            pruning one-off holds.
        short_hold_threshold_ticks: Hold shorter than this is considered a
            "short hold" for the aggressive-peek style heuristic in
            :func:`awp_player_style`.
    """

    min_hold_ticks: int = 64
    tick_gap_threshold: int = 32
    n_facing_buckets: int = 16
    min_kills_for_breakdown: int = 0
    first_shot_success_window_ticks: int = 96
    min_hold_time_for_breakdown: int = 0
    short_hold_threshold_ticks: int = 128


DEFAULT_AWP_CONFIG = AwpAnalysisConfig()


# ---------------------------------------------------------------------------
# Column validation
# ---------------------------------------------------------------------------


def _missing_columns(df: pl.DataFrame, required: tuple[str, ...]) -> list[str]:
    return [col for col in required if col not in df.columns]


def _require_awp_columns(demo: awpy.demo.Demo) -> None:
    missing = _missing_columns(demo.ticks, _TICK_REQUIRED_COLS)
    if missing:
        err_msg = (
            f"demo.ticks is missing AWP-analysis columns: {missing}. "
            "Re-parse with: demo.parse(player_props=awpy.awp.AWP_ANALYSIS_PLAYER_PROPS)."
        )
        raise KeyError(err_msg)


# ---------------------------------------------------------------------------
# Expression helpers
# ---------------------------------------------------------------------------


def _awp_weapon_str_expr(col: str) -> pl.Expr:
    """Boolean expression: is the string in ``col`` an AWP weapon name.

    Case-insensitive and accepts the aliases in :data:`AWP_WEAPON_NAMES`
    (``"awp"`` and ``"weapon_awp"``).
    """
    return pl.col(col).fill_null("").str.to_lowercase().is_in(list(AWP_WEAPON_NAMES))


def _awp_inventory_list_expr(col: str) -> pl.Expr:
    """Boolean expression: does the inventory list contain an AWP weapon name.

    Applies exactly the same case-insensitive normalization as
    :func:`_awp_weapon_str_expr` on every list element so that
    inventory-based ownership stays consistent with active-weapon
    detection. Handles ``"AWP"``, ``"awp"`` and ``"weapon_awp"`` alike.
    """
    return (
        pl.col(col)
        .list.eval(pl.element().fill_null("").str.to_lowercase().is_in(list(AWP_WEAPON_NAMES)))
        .list.any()
    )


def _facing_bucket_expr(yaw_col: str, n_buckets: int) -> pl.Expr:
    """Bucket a yaw value (in degrees, any range) into ``[0, n_buckets)``."""
    bucket_width = 360.0 / n_buckets
    normalized = ((pl.col(yaw_col) % 360.0) + 360.0) % 360.0
    return (normalized / bucket_width).floor().cast(pl.Int32)


def _facing_center_expr(bucket_col: str, n_buckets: int) -> pl.Expr:
    """Center of each facing bucket in degrees (0..360)."""
    bucket_width = 360.0 / n_buckets
    return pl.col(bucket_col).cast(pl.Float64) * bucket_width + bucket_width / 2.0


# ---------------------------------------------------------------------------
# Hold segmentation
# ---------------------------------------------------------------------------


def _annotate_ticks(ticks: pl.DataFrame, config: AwpAnalysisConfig) -> pl.DataFrame:
    """Add ``is_awp_active``, ``is_scoped`` and ``facing_bucket`` columns."""
    return ticks.with_columns(
        _awp_weapon_str_expr("active_weapon_name").alias("is_awp_active"),
        (pl.col("zoom_lvl").fill_null(0.0) > 0).alias("is_scoped"),
        _facing_bucket_expr("yaw", config.n_facing_buckets).alias("facing_bucket"),
    )


def awp_hold_segments(
    demo: awpy.demo.Demo,
    config: AwpAnalysisConfig | None = None,
) -> pl.DataFrame:
    """Extract per-player AWP hold segments from tick data.

    A segment is a contiguous AWP-active run for a single (player, round,
    side) where ``place`` and the facing bucket do not change and there
    are no tick gaps larger than :attr:`AwpAnalysisConfig.tick_gap_threshold`.
    Scope toggles do **not** split a segment — the ``scoped_share`` column
    captures the fraction of the segment's ticks that were scoped.
    Runs shorter than :attr:`AwpAnalysisConfig.min_hold_ticks` are dropped.

    Each segment is enriched with kill / death / opening counts taken from
    :attr:`Demo.kills`. A kill counts toward the segment when the attacker
    is the segment's player, the kill's tick lies in ``[start_tick,
    end_tick]``, and the kill weapon is an AWP. A death counts as
    "death while holding" when the victim is the segment's player and the
    death tick falls inside any of that player's hold segments (the
    weapon used by the attacker is not required to be an AWP).

    Args:
        demo: A parsed :class:`awpy.demo.Demo` whose ``ticks`` include the
            props in :data:`AWP_ANALYSIS_PLAYER_PROPS`.
        config: Optional :class:`AwpAnalysisConfig`. Defaults to
            :data:`DEFAULT_AWP_CONFIG`.

    Returns:
        pl.DataFrame with columns:
            ``steamid``, ``name``, ``side``, ``round_num``,
            ``start_tick``, ``end_tick``, ``duration_ticks``, ``place``,
            ``facing_bucket``, ``facing_degrees``, ``scoped_share``,
            ``kills``, ``deaths_while_holding``, ``opening_kill``,
            ``opening_death_while_holding``.
        Sorted by ``(steamid, round_num, start_tick)``.
    """
    if config is None:
        config = DEFAULT_AWP_CONFIG
    _require_awp_columns(demo)

    ticks = _annotate_ticks(demo.ticks, config)

    # Keep only AWP-active ticks; sort to prepare the run-length scan.
    active = ticks.filter(pl.col("is_awp_active")).sort(["steamid", "round_num", "tick"])

    if active.is_empty():
        return _empty_segments_frame()

    # Run-length encoding: a new segment starts whenever any of
    # (place, facing_bucket) changes, the tick stream gaps, or the
    # (steamid, round_num) group changes. ``shift(1).over(...)`` gives us
    # the previous-row value inside each (steamid, round_num) window; the
    # first row of every group becomes null and is treated as a boundary.
    #
    # ``is_scoped`` is intentionally NOT a break condition — scope toggles
    # happen mid-hold constantly (players scope in/out while still holding
    # the same angle). ``scoped_share`` below captures how much of the
    # hold was spent scoped, which is what downstream analytics want.
    group_keys = ["steamid", "round_num"]
    active = active.with_columns(
        pl.col("place").shift(1).over(group_keys).alias("_prev_place"),
        pl.col("facing_bucket").shift(1).over(group_keys).alias("_prev_facing"),
        pl.col("tick").shift(1).over(group_keys).alias("_prev_tick"),
    )

    tick_gap = pl.col("tick") - pl.col("_prev_tick")
    break_mask = (
        pl.col("_prev_place").is_null()
        | (pl.col("place") != pl.col("_prev_place"))
        | (pl.col("facing_bucket") != pl.col("_prev_facing"))
        | (tick_gap > config.tick_gap_threshold)
    )
    active = active.with_columns(
        break_mask.cast(pl.Int64).cum_sum().over(group_keys).alias("_segment_id")
    )

    segments = active.group_by(
        ["steamid", "name", "side", "round_num", "_segment_id"]
    ).agg(
        pl.col("tick").min().alias("start_tick"),
        pl.col("tick").max().alias("end_tick"),
        pl.col("place").first().alias("place"),
        pl.col("facing_bucket").first().alias("facing_bucket"),
        pl.col("is_scoped").cast(pl.Float64).mean().alias("scoped_share"),
        pl.col("tick").count().alias("_n_samples"),
    ).with_columns(
        (pl.col("end_tick") - pl.col("start_tick") + 1).alias("duration_ticks"),
    )

    segments = segments.filter(pl.col("duration_ticks") >= config.min_hold_ticks)
    if segments.is_empty():
        return _empty_segments_frame()

    segments = segments.with_columns(
        _facing_center_expr("facing_bucket", config.n_facing_buckets).alias("facing_degrees"),
    )

    # Attach kills, shots, first-shot success, death-before-shot, and
    # normalised kills_per_1000_ticks.
    segments = _attach_segment_stats(segments, demo, config)

    return (
        segments.drop(["_segment_id", "_n_samples"])
        .select(
            [
                "steamid",
                "name",
                "side",
                "round_num",
                "start_tick",
                "end_tick",
                "duration_ticks",
                "place",
                "facing_bucket",
                "facing_degrees",
                "scoped_share",
                "kills",
                "deaths_while_holding",
                "opening_kill",
                "opening_death_while_holding",
                "shots",
                "first_shot_tick",
                "ticks_to_first_shot",
                "first_shot_success",
                "died_before_shooting",
                "kills_per_1000_ticks",
            ]
        )
        .sort(["steamid", "round_num", "start_tick"])
    )


def _empty_segments_frame() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "steamid": pl.UInt64,
            "name": pl.Utf8,
            "side": pl.Utf8,
            "round_num": pl.UInt32,
            "start_tick": pl.Int64,
            "end_tick": pl.Int64,
            "duration_ticks": pl.Int64,
            "place": pl.Utf8,
            "facing_bucket": pl.Int32,
            "facing_degrees": pl.Float64,
            "scoped_share": pl.Float64,
            "kills": pl.UInt32,
            "deaths_while_holding": pl.UInt32,
            "opening_kill": pl.UInt32,
            "opening_death_while_holding": pl.UInt32,
            "shots": pl.UInt32,
            "first_shot_tick": pl.Int64,
            "ticks_to_first_shot": pl.Int64,
            "first_shot_success": pl.Boolean,
            "died_before_shooting": pl.Boolean,
            "kills_per_1000_ticks": pl.Float64,
        }
    )


def _awp_shots_frame(demo: awpy.demo.Demo) -> pl.DataFrame:
    """Return a normalised AWP-only shots frame (or an empty frame).

    Relies on :attr:`Demo.shots`, which demoparser2 derives from
    ``weapon_fire`` events. The returned frame always has the columns
    ``round_num``, ``tick``, ``steamid`` (if resolvable), ``weapon``.
    When ``demo.shots`` is missing columns or is empty, the result is
    empty with the right schema.
    """
    empty = pl.DataFrame(
        schema={
            "round_num": pl.Int64,
            "tick": pl.Int64,
            "steamid": pl.Int64,
            "weapon": pl.Utf8,
        }
    )
    shots = getattr(demo, "shots", None)
    if shots is None or shots.is_empty() or "weapon" not in shots.columns:
        return empty
    if "player_steamid" not in shots.columns or "tick" not in shots.columns:
        return empty
    return (
        shots.filter(_awp_weapon_str_expr("weapon"))
        .select(
            pl.col("round_num"),
            pl.col("tick"),
            pl.col("player_steamid").alias("steamid"),
            pl.col("weapon"),
        )
    )


def _attach_segment_stats(
    segments: pl.DataFrame,
    demo: awpy.demo.Demo,
    config: AwpAnalysisConfig,
) -> pl.DataFrame:
    """Attach kill / death / shot / first-shot-success stats to segments."""
    # First compute kill/death/opening stats (the previous behaviour).
    segments = _attach_kill_stats(segments, demo)

    # Attach shot counts + first-shot tick via ``demo.shots``.
    awp_shots = _awp_shots_frame(demo)

    if awp_shots.is_empty():
        shot_agg_empty = True
    else:
        shot_agg_empty = False
        shot_attributions = (
            segments.select(["steamid", "round_num", "start_tick", "end_tick"])
            .join(
                awp_shots.select(
                    pl.col("round_num"),
                    pl.col("tick").alias("_shot_tick"),
                    pl.col("steamid").alias("_shot_steamid"),
                ),
                on="round_num",
                how="left",
            )
            .filter(
                pl.col("_shot_steamid").is_not_null()
                & (pl.col("_shot_steamid") == pl.col("steamid"))
                & (pl.col("_shot_tick") >= pl.col("start_tick"))
                & (pl.col("_shot_tick") <= pl.col("end_tick"))
            )
            .group_by(["steamid", "round_num", "start_tick"])
            .agg(
                pl.len().alias("shots"),
                pl.col("_shot_tick").min().alias("first_shot_tick"),
            )
        )

    if shot_agg_empty:
        segments = segments.with_columns(
            pl.lit(0, dtype=pl.UInt32).alias("shots"),
            pl.lit(None, dtype=pl.Int64).alias("first_shot_tick"),
        )
    else:
        segments = segments.join(
            shot_attributions, on=["steamid", "round_num", "start_tick"], how="left"
        ).with_columns(
            pl.col("shots").fill_null(0).cast(pl.UInt32),
        )

    # first_shot_success: the first AWP shot in the hold led to a kill
    # by the same player within the configured window. We approximate by
    # checking ``demo.kills`` for an AWP kill by the segment's player at
    # or shortly after ``first_shot_tick``.
    success_window = config.first_shot_success_window_ticks
    kills = demo.kills
    if (
        kills.is_empty()
        or "weapon" not in kills.columns
        or shot_agg_empty
    ):
        segments = segments.with_columns(
            pl.lit(False, dtype=pl.Boolean).alias("first_shot_success"),
        )
    else:
        awp_player_kills = kills.filter(_awp_weapon_str_expr("weapon")).select(
            pl.col("round_num"),
            pl.col("tick").alias("_kill_tick_fs"),
            pl.col("attacker_steamid").alias("_attacker_steamid_fs"),
        )
        success_mark = (
            segments.select(["steamid", "round_num", "start_tick", "first_shot_tick"])
            .filter(pl.col("first_shot_tick").is_not_null())
            .join(awp_player_kills, on="round_num", how="left")
            .filter(
                pl.col("_attacker_steamid_fs").is_not_null()
                & (pl.col("_attacker_steamid_fs") == pl.col("steamid"))
                & (pl.col("_kill_tick_fs") >= pl.col("first_shot_tick"))
                & (
                    pl.col("_kill_tick_fs")
                    <= pl.col("first_shot_tick") + success_window
                )
            )
            .group_by(["steamid", "round_num", "start_tick"])
            .agg(pl.lit(True).alias("first_shot_success"))
        )
        segments = (
            segments.join(
                success_mark,
                on=["steamid", "round_num", "start_tick"],
                how="left",
            )
            .with_columns(
                pl.col("first_shot_success")
                .fill_null(False)
                .cast(pl.Boolean)
                .alias("first_shot_success")
            )
        )

    # ``ticks_to_first_shot`` — null when there was no shot.
    return segments.with_columns(
        pl.when(pl.col("first_shot_tick").is_not_null())
        .then(pl.col("first_shot_tick") - pl.col("start_tick"))
        .otherwise(None)
        .alias("ticks_to_first_shot"),
        # died_before_shooting: segment player died in this segment and
        # they did not fire an AWP shot before dying.
        (
            (pl.col("deaths_while_holding") > 0)
            & pl.col("first_shot_tick").is_null()
        ).alias("died_before_shooting"),
        # kills_per_1000_ticks: rate normaliser so "many quick peeks"
        # and "few long holds" can be compared fairly.
        pl.when(pl.col("duration_ticks") > 0)
        .then(pl.col("kills").cast(pl.Float64) * 1000.0 / pl.col("duration_ticks"))
        .otherwise(0.0)
        .alias("kills_per_1000_ticks"),
    )


def _attach_kill_stats(segments: pl.DataFrame, demo: awpy.demo.Demo) -> pl.DataFrame:
    """Attach ``kills`` / ``deaths_while_holding`` / opening counts to segments."""
    kills = demo.kills
    if kills.is_empty() or "weapon" not in kills.columns:
        return segments.with_columns(
            pl.lit(0, dtype=pl.UInt32).alias("kills"),
            pl.lit(0, dtype=pl.UInt32).alias("deaths_while_holding"),
            pl.lit(0, dtype=pl.UInt32).alias("opening_kill"),
            pl.lit(0, dtype=pl.UInt32).alias("opening_death_while_holding"),
        )

    awp_kills = kills.filter(_awp_weapon_str_expr("weapon"))

    # First kill of each round — the opening kill.
    openers = (
        kills.sort(["round_num", "tick", "event_id"])
        .group_by("round_num", maintain_order=True)
        .first()
        .select(
            pl.col("round_num"),
            pl.col("tick").alias("_opener_tick"),
            pl.col("attacker_steamid").alias("_opener_attacker_steamid"),
            pl.col("victim_steamid").alias("_opener_victim_steamid"),
            _awp_weapon_str_expr("weapon").alias("_opener_is_awp"),
        )
    )

    # Kill attribution: a row per (segment, kill-in-segment). Count kills
    # where attacker matches the segment's player.
    kill_attributions = (
        segments.select(["steamid", "round_num", "start_tick", "end_tick"])
        .join(
            awp_kills.select(
                pl.col("round_num"),
                pl.col("tick").alias("_kill_tick"),
                pl.col("attacker_steamid").alias("_attacker_steamid"),
            ),
            on="round_num",
            how="left",
        )
        .filter(
            pl.col("_attacker_steamid").is_not_null()
            & (pl.col("_attacker_steamid") == pl.col("steamid"))
            & (pl.col("_kill_tick") >= pl.col("start_tick"))
            & (pl.col("_kill_tick") <= pl.col("end_tick"))
        )
        .group_by(["steamid", "round_num", "start_tick"])
        .agg(pl.len().alias("kills"))
    )

    # Death attribution: the attacker's weapon isn't required to be an
    # AWP — we care about "died while holding AWP".
    death_attributions = (
        segments.select(["steamid", "round_num", "start_tick", "end_tick"])
        .join(
            kills.select(
                pl.col("round_num"),
                pl.col("tick").alias("_death_tick"),
                pl.col("victim_steamid").alias("_victim_steamid"),
            ),
            on="round_num",
            how="left",
        )
        .filter(
            pl.col("_victim_steamid").is_not_null()
            & (pl.col("_victim_steamid") == pl.col("steamid"))
            & (pl.col("_death_tick") >= pl.col("start_tick"))
            & (pl.col("_death_tick") <= pl.col("end_tick"))
        )
        .group_by(["steamid", "round_num", "start_tick"])
        .agg(pl.len().alias("deaths_while_holding"))
    )

    # Opening attribution: the opener's attacker / victim falls inside
    # this segment's window and used an AWP (for the kill) or was
    # holding one (for the death).
    opening_kills = (
        segments.select(["steamid", "round_num", "start_tick", "end_tick"])
        .join(openers, on="round_num", how="left")
        .filter(
            pl.col("_opener_tick").is_not_null()
            & pl.col("_opener_is_awp")
            & (pl.col("_opener_attacker_steamid") == pl.col("steamid"))
            & (pl.col("_opener_tick") >= pl.col("start_tick"))
            & (pl.col("_opener_tick") <= pl.col("end_tick"))
        )
        .group_by(["steamid", "round_num", "start_tick"])
        .agg(pl.len().alias("opening_kill"))
    )

    opening_deaths = (
        segments.select(["steamid", "round_num", "start_tick", "end_tick"])
        .join(openers, on="round_num", how="left")
        .filter(
            pl.col("_opener_tick").is_not_null()
            & (pl.col("_opener_victim_steamid") == pl.col("steamid"))
            & (pl.col("_opener_tick") >= pl.col("start_tick"))
            & (pl.col("_opener_tick") <= pl.col("end_tick"))
        )
        .group_by(["steamid", "round_num", "start_tick"])
        .agg(pl.len().alias("opening_death_while_holding"))
    )

    attached = (
        segments.join(kill_attributions, on=["steamid", "round_num", "start_tick"], how="left")
        .join(death_attributions, on=["steamid", "round_num", "start_tick"], how="left")
        .join(opening_kills, on=["steamid", "round_num", "start_tick"], how="left")
        .join(opening_deaths, on=["steamid", "round_num", "start_tick"], how="left")
    )
    return attached.with_columns(
        pl.col("kills").fill_null(0).cast(pl.UInt32),
        pl.col("deaths_while_holding").fill_null(0).cast(pl.UInt32),
        pl.col("opening_kill").fill_null(0).cast(pl.UInt32),
        pl.col("opening_death_while_holding").fill_null(0).cast(pl.UInt32),
    )


# ---------------------------------------------------------------------------
# Player-level summary
# ---------------------------------------------------------------------------


def awp_player_summary(
    demo: awpy.demo.Demo,
    config: AwpAnalysisConfig | None = None,
    *,
    segments: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Per-player, per-side AWP usage + performance summary.

    Args:
        demo: A parsed demo with :data:`AWP_ANALYSIS_PLAYER_PROPS` on
            ``demo.ticks``.
        config: Optional :class:`AwpAnalysisConfig`.
        segments: Optional pre-computed :func:`awp_hold_segments` output.
            Reused as-is so the two helpers share work when called
            together.

    Returns:
        pl.DataFrame with columns:
            ``steamid``, ``name``, ``side``, ``total_ticks``,
            ``awp_active_ticks``, ``scoped_ticks``, ``awp_active_share``,
            ``scoped_share_of_awp_time``, ``awp_rounds``, ``awp_kills``,
            ``awp_deaths_while_holding``, ``opening_awp_kills``,
            ``opening_awp_deaths_while_holding``. Sorted by
            ``awp_active_share`` descending.
    """
    if config is None:
        config = DEFAULT_AWP_CONFIG
    _require_awp_columns(demo)

    ticks = _annotate_ticks(demo.ticks, config)

    # Owned = AWP in inventory (even if a pistol is active). Used to
    # separate "owns the AWP" vs "actively uses the AWP" vs "scoped".
    # Detection is routed through :func:`_awp_inventory_list_expr` so the
    # case-insensitive / multi-alias normalization matches active-weapon
    # detection — see the module docstring.
    has_inventory_col = "inventory" in ticks.columns
    owned_expr = (
        _awp_inventory_list_expr("inventory")
        if has_inventory_col
        else pl.lit(False)
    )
    ticks = ticks.with_columns(owned_expr.alias("_has_awp"))

    grouped = ticks.group_by(["steamid", "name", "side"]).agg(
        pl.len().alias("total_ticks"),
        pl.col("is_awp_active").cast(pl.Int64).sum().alias("awp_active_ticks"),
        (pl.col("is_awp_active") & pl.col("is_scoped"))
        .cast(pl.Int64)
        .sum()
        .alias("scoped_ticks"),
        # ``filter`` then ``n_unique`` — using ``when().otherwise(None).n_unique()``
        # would count null as a distinct value, which over-reports rounds.
        pl.col("round_num")
        .filter(pl.col("is_awp_active"))
        .n_unique()
        .alias("awp_rounds"),
        pl.col("_has_awp").cast(pl.Int64).sum().alias("awp_owned_ticks"),
        pl.col("round_num")
        .filter(pl.col("_has_awp"))
        .n_unique()
        .alias("awp_owned_rounds"),
    )
    grouped = grouped.with_columns(
        pl.when(pl.col("total_ticks") > 0)
        .then(pl.col("awp_active_ticks") / pl.col("total_ticks"))
        .otherwise(0.0)
        .alias("awp_active_share"),
        pl.when(pl.col("awp_active_ticks") > 0)
        .then(pl.col("scoped_ticks") / pl.col("awp_active_ticks"))
        .otherwise(0.0)
        .alias("scoped_share_of_awp_time"),
        pl.when(pl.col("awp_owned_ticks") > 0)
        .then(pl.col("awp_active_ticks") / pl.col("awp_owned_ticks"))
        .otherwise(0.0)
        .alias("awp_active_share_of_owned"),
    )

    # Attach per-player AWP kill/death/shot stats derived from segments so
    # the numbers stay consistent with the hold view.
    if segments is None:
        segments = awp_hold_segments(demo, config)

    if segments.is_empty():
        stats = pl.DataFrame(
            schema={
                "steamid": pl.UInt64,
                "side": pl.Utf8,
                "awp_kills": pl.UInt32,
                "awp_deaths_while_holding": pl.UInt32,
                "opening_awp_kills": pl.UInt32,
                "opening_awp_deaths_while_holding": pl.UInt32,
                "awp_shots": pl.UInt32,
                "first_shot_success_count": pl.UInt32,
                "segments_with_shot": pl.UInt32,
                "total_hold_ticks": pl.Int64,
                "avg_ticks_to_first_shot": pl.Float64,
                "died_before_shooting_count": pl.UInt32,
                "n_segments": pl.UInt32,
            }
        )
    else:
        stats = segments.group_by(["steamid", "side"]).agg(
            pl.col("kills").sum().cast(pl.UInt32).alias("awp_kills"),
            pl.col("deaths_while_holding").sum().cast(pl.UInt32).alias("awp_deaths_while_holding"),
            pl.col("opening_kill").sum().cast(pl.UInt32).alias("opening_awp_kills"),
            pl.col("opening_death_while_holding")
            .sum()
            .cast(pl.UInt32)
            .alias("opening_awp_deaths_while_holding"),
            pl.col("shots").sum().cast(pl.UInt32).alias("awp_shots"),
            pl.col("first_shot_success").sum().cast(pl.UInt32).alias("first_shot_success_count"),
            pl.col("first_shot_tick").is_not_null().sum().cast(pl.UInt32).alias("segments_with_shot"),
            pl.col("duration_ticks").sum().alias("total_hold_ticks"),
            pl.col("ticks_to_first_shot").drop_nulls().mean().alias("avg_ticks_to_first_shot"),
            pl.col("died_before_shooting").sum().cast(pl.UInt32).alias("died_before_shooting_count"),
            pl.len().cast(pl.UInt32).alias("n_segments"),
        )

    result = grouped.join(stats, on=["steamid", "side"], how="left").with_columns(
        pl.col("awp_kills").fill_null(0).cast(pl.UInt32),
        pl.col("awp_deaths_while_holding").fill_null(0).cast(pl.UInt32),
        pl.col("opening_awp_kills").fill_null(0).cast(pl.UInt32),
        pl.col("opening_awp_deaths_while_holding").fill_null(0).cast(pl.UInt32),
        pl.col("awp_shots").fill_null(0).cast(pl.UInt32),
        pl.col("first_shot_success_count").fill_null(0).cast(pl.UInt32),
        pl.col("segments_with_shot").fill_null(0).cast(pl.UInt32),
        pl.col("total_hold_ticks").fill_null(0),
        pl.col("died_before_shooting_count").fill_null(0).cast(pl.UInt32),
        pl.col("n_segments").fill_null(0).cast(pl.UInt32),
    ).with_columns(
        pl.when(pl.col("segments_with_shot") > 0)
        .then(pl.col("first_shot_success_count") / pl.col("segments_with_shot"))
        .otherwise(0.0)
        .alias("first_shot_success_rate"),
        pl.when(pl.col("n_segments") > 0)
        .then(pl.col("died_before_shooting_count") / pl.col("n_segments"))
        .otherwise(0.0)
        .alias("died_before_shooting_rate"),
        pl.when(pl.col("total_hold_ticks") > 0)
        .then(
            pl.col("awp_kills").cast(pl.Float64) * 1000.0 / pl.col("total_hold_ticks")
        )
        .otherwise(0.0)
        .alias("kills_per_1000_hold_ticks"),
    )
    return result.select(
        [
            "steamid",
            "name",
            "side",
            "total_ticks",
            "awp_active_ticks",
            "scoped_ticks",
            "awp_active_share",
            "scoped_share_of_awp_time",
            "awp_rounds",
            "awp_kills",
            "awp_deaths_while_holding",
            "opening_awp_kills",
            "opening_awp_deaths_while_holding",
            "awp_owned_ticks",
            "awp_owned_rounds",
            "awp_active_share_of_owned",
            "awp_shots",
            "segments_with_shot",
            "first_shot_success_count",
            "first_shot_success_rate",
            "avg_ticks_to_first_shot",
            "died_before_shooting_count",
            "died_before_shooting_rate",
            "n_segments",
            "total_hold_ticks",
            "kills_per_1000_hold_ticks",
        ]
    ).sort(["awp_active_share", "steamid"], descending=[True, False])


# ---------------------------------------------------------------------------
# Callout / facing breakdown
# ---------------------------------------------------------------------------


def awp_callout_breakdown(
    demo: awpy.demo.Demo,
    config: AwpAnalysisConfig | None = None,
    *,
    segments: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Per-player, per-side, per-(place, facing) AWP hold breakdown.

    This is the "where does this player hold AWP most?" view. For each
    (steamid, side, place, facing_bucket) it reports how many hold
    segments landed there, their total and average duration, and the
    kill/death/opening counts that happened inside those segments.

    Args:
        demo: A parsed demo with :data:`AWP_ANALYSIS_PLAYER_PROPS`.
        config: Optional :class:`AwpAnalysisConfig`. Controls the facing
            bucket count and the sparse-cell filter.
        segments: Optional pre-computed :func:`awp_hold_segments` output.

    Returns:
        pl.DataFrame with columns:
            ``steamid``, ``name``, ``side``, ``place``, ``facing_bucket``,
            ``facing_degrees``, ``n_holds``, ``total_hold_ticks``,
            ``avg_hold_ticks``, ``avg_scoped_share``, ``kills``,
            ``deaths_while_holding``, ``opening_kills``,
            ``kills_per_hold``, ``deaths_per_hold``. Sorted by
            ``(steamid, total_hold_ticks desc)``.
    """
    if config is None:
        config = DEFAULT_AWP_CONFIG
    if segments is None:
        segments = awp_hold_segments(demo, config)

    if segments.is_empty():
        return pl.DataFrame(
            schema={
                "steamid": pl.UInt64,
                "name": pl.Utf8,
                "side": pl.Utf8,
                "place": pl.Utf8,
                "facing_bucket": pl.Int32,
                "facing_degrees": pl.Float64,
                "n_holds": pl.UInt32,
                "total_hold_ticks": pl.Int64,
                "avg_hold_ticks": pl.Float64,
                "avg_scoped_share": pl.Float64,
                "kills": pl.UInt32,
                "deaths_while_holding": pl.UInt32,
                "opening_kills": pl.UInt32,
                "kills_per_hold": pl.Float64,
                "deaths_per_hold": pl.Float64,
                "shots": pl.UInt32,
                "segments_with_shot": pl.UInt32,
                "first_shot_success_count": pl.UInt32,
                "first_shot_success_rate": pl.Float64,
                "kills_per_1000_hold_ticks": pl.Float64,
            }
        )

    grouped = segments.group_by(
        ["steamid", "name", "side", "place", "facing_bucket", "facing_degrees"]
    ).agg(
        pl.len().cast(pl.UInt32).alias("n_holds"),
        pl.col("duration_ticks").sum().alias("total_hold_ticks"),
        pl.col("duration_ticks").mean().alias("avg_hold_ticks"),
        pl.col("scoped_share").mean().alias("avg_scoped_share"),
        pl.col("kills").sum().cast(pl.UInt32).alias("kills"),
        pl.col("deaths_while_holding").sum().cast(pl.UInt32).alias("deaths_while_holding"),
        pl.col("opening_kill").sum().cast(pl.UInt32).alias("opening_kills"),
        pl.col("shots").sum().cast(pl.UInt32).alias("shots"),
        pl.col("first_shot_tick").is_not_null().sum().cast(pl.UInt32).alias("segments_with_shot"),
        pl.col("first_shot_success").sum().cast(pl.UInt32).alias("first_shot_success_count"),
    )

    grouped = grouped.with_columns(
        (pl.col("kills") / pl.col("n_holds")).alias("kills_per_hold"),
        (pl.col("deaths_while_holding") / pl.col("n_holds")).alias("deaths_per_hold"),
        pl.when(pl.col("segments_with_shot") > 0)
        .then(pl.col("first_shot_success_count") / pl.col("segments_with_shot"))
        .otherwise(0.0)
        .alias("first_shot_success_rate"),
        pl.when(pl.col("total_hold_ticks") > 0)
        .then(pl.col("kills").cast(pl.Float64) * 1000.0 / pl.col("total_hold_ticks"))
        .otherwise(0.0)
        .alias("kills_per_1000_hold_ticks"),
    )

    if config.min_kills_for_breakdown > 0:
        grouped = grouped.filter(pl.col("n_holds") >= config.min_kills_for_breakdown)
    if config.min_hold_time_for_breakdown > 0:
        grouped = grouped.filter(pl.col("total_hold_ticks") >= config.min_hold_time_for_breakdown)

    return grouped.select(
        [
            "steamid",
            "name",
            "side",
            "place",
            "facing_bucket",
            "facing_degrees",
            "n_holds",
            "total_hold_ticks",
            "avg_hold_ticks",
            "avg_scoped_share",
            "kills",
            "deaths_while_holding",
            "opening_kills",
            "kills_per_hold",
            "deaths_per_hold",
            "shots",
            "segments_with_shot",
            "first_shot_success_count",
            "first_shot_success_rate",
            "kills_per_1000_hold_ticks",
        ]
    ).sort(["steamid", "total_hold_ticks"], descending=[False, True])


# ---------------------------------------------------------------------------
# Shot-level AWP events
# ---------------------------------------------------------------------------


def awp_shot_events(
    demo: awpy.demo.Demo,
    config: AwpAnalysisConfig | None = None,
    *,
    segments: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Return a per-AWP-shot event frame with hold + outcome context.

    Each row is one AWP shot by one player, enriched with the surrounding
    hold segment (if the shot falls inside a segment) and a ``led_to_kill``
    flag that fires when the same player recorded a kill (with any weapon,
    including the AWP itself) within
    :attr:`AwpAnalysisConfig.first_shot_success_window_ticks` of the shot.

    The table is meant as a foundation layer for future analytics such as
    hit-rate approximations, first-shot clustering, or visibility-gated
    shot audits.

    Args:
        demo: A parsed demo with :data:`AWP_ANALYSIS_PLAYER_PROPS`.
        config: Optional :class:`AwpAnalysisConfig`.
        segments: Optional pre-computed :func:`awp_hold_segments`.

    Returns:
        pl.DataFrame with columns:
            ``round_num``, ``tick``, ``steamid``, ``name``, ``side``,
            ``place``, ``facing_bucket``, ``facing_degrees``, ``scoped``,
            ``hold_start_tick``, ``is_first_shot_in_hold``, ``led_to_kill``,
            ``led_to_awp_kill``.
        ``hold_start_tick`` is null when the shot falls outside any
        detected hold (e.g. a short flicker that didn't pass the min-hold
        filter). Sorted by ``(steamid, round_num, tick)``.
    """
    if config is None:
        config = DEFAULT_AWP_CONFIG

    shots = getattr(demo, "shots", None)
    empty_schema = {
        "round_num": pl.Int64,
        "tick": pl.Int64,
        "steamid": pl.Int64,
        "name": pl.Utf8,
        "side": pl.Utf8,
        "place": pl.Utf8,
        "facing_bucket": pl.Int32,
        "facing_degrees": pl.Float64,
        "scoped": pl.Boolean,
        "hold_start_tick": pl.Int64,
        "is_first_shot_in_hold": pl.Boolean,
        "led_to_kill": pl.Boolean,
        "led_to_awp_kill": pl.Boolean,
    }
    if shots is None or shots.is_empty() or "weapon" not in shots.columns:
        return pl.DataFrame(schema=empty_schema)
    if "player_steamid" not in shots.columns:
        return pl.DataFrame(schema=empty_schema)

    awp_shots = shots.filter(_awp_weapon_str_expr("weapon")).with_columns(
        _facing_bucket_expr("player_yaw", config.n_facing_buckets).alias("facing_bucket"),
        (pl.col("player_zoom_lvl").fill_null(0.0) > 0).alias("scoped"),
    )
    if awp_shots.is_empty():
        return pl.DataFrame(schema=empty_schema)

    awp_shots = awp_shots.with_columns(
        _facing_center_expr("facing_bucket", config.n_facing_buckets).alias("facing_degrees"),
    ).select(
        pl.col("round_num").cast(pl.Int64),
        pl.col("tick").cast(pl.Int64),
        pl.col("player_steamid").alias("steamid"),
        pl.col("player_name").alias("name"),
        pl.col("player_side").alias("side"),
        pl.col("player_place").alias("place"),
        pl.col("facing_bucket"),
        pl.col("facing_degrees"),
        pl.col("scoped"),
    )

    # Attach hold segment via range-join: segment owner + tick ∈ [start_tick, end_tick].
    if segments is None:
        segments = awp_hold_segments(demo, config)

    if segments.is_empty():
        shots_with_hold = awp_shots.with_columns(
            pl.lit(None, dtype=pl.Int64).alias("hold_start_tick"),
            pl.lit(False, dtype=pl.Boolean).alias("is_first_shot_in_hold"),
        )
    else:
        segs_narrow = segments.select(
            pl.col("steamid"),
            pl.col("round_num").cast(pl.Int64),
            pl.col("start_tick"),
            pl.col("end_tick"),
            pl.col("first_shot_tick"),
        )
        shots_with_hold = (
            awp_shots.join(segs_narrow, on=["steamid", "round_num"], how="left")
            .with_columns(
                pl.when(
                    pl.col("start_tick").is_not_null()
                    & (pl.col("tick") >= pl.col("start_tick"))
                    & (pl.col("tick") <= pl.col("end_tick"))
                )
                .then(pl.col("start_tick"))
                .otherwise(None)
                .alias("hold_start_tick"),
                pl.when(
                    pl.col("first_shot_tick").is_not_null()
                    & (pl.col("tick") == pl.col("first_shot_tick"))
                    & (pl.col("start_tick").is_not_null())
                    & (pl.col("tick") >= pl.col("start_tick"))
                    & (pl.col("tick") <= pl.col("end_tick"))
                )
                .then(True)
                .otherwise(False)
                .alias("is_first_shot_in_hold"),
            )
            # Keep only the matching segment row per shot (nulls become false).
            .sort(["steamid", "round_num", "tick", "hold_start_tick"], nulls_last=True)
            .unique(subset=["steamid", "round_num", "tick"], keep="first")
        )

    # led_to_kill / led_to_awp_kill flags within the success window.
    kills = demo.kills
    window = config.first_shot_success_window_ticks
    if kills.is_empty() or "weapon" not in kills.columns:
        shots_with_hold = shots_with_hold.with_columns(
            pl.lit(False, dtype=pl.Boolean).alias("led_to_kill"),
            pl.lit(False, dtype=pl.Boolean).alias("led_to_awp_kill"),
        )
    else:
        kills_narrow = kills.select(
            pl.col("round_num").cast(pl.Int64),
            pl.col("tick").alias("_kill_tick"),
            pl.col("attacker_steamid").alias("_attacker_steamid"),
            _awp_weapon_str_expr("weapon").alias("_kill_was_awp"),
        )
        led_matches = (
            shots_with_hold.select(["steamid", "round_num", "tick"])
            .join(kills_narrow, on="round_num", how="left")
            .filter(
                pl.col("_attacker_steamid").is_not_null()
                & (pl.col("_attacker_steamid") == pl.col("steamid"))
                & (pl.col("_kill_tick") >= pl.col("tick"))
                & (pl.col("_kill_tick") <= pl.col("tick") + window)
            )
            .group_by(["steamid", "round_num", "tick"])
            .agg(
                pl.lit(True).alias("led_to_kill"),
                pl.col("_kill_was_awp").any().alias("led_to_awp_kill"),
            )
        )
        shots_with_hold = (
            shots_with_hold.join(led_matches, on=["steamid", "round_num", "tick"], how="left")
            .with_columns(
                pl.col("led_to_kill").fill_null(False).cast(pl.Boolean),
                pl.col("led_to_awp_kill").fill_null(False).cast(pl.Boolean),
            )
        )

    return shots_with_hold.select(
        [
            "round_num",
            "tick",
            "steamid",
            "name",
            "side",
            "place",
            "facing_bucket",
            "facing_degrees",
            "scoped",
            "hold_start_tick",
            "is_first_shot_in_hold",
            "led_to_kill",
            "led_to_awp_kill",
        ]
    ).sort(["steamid", "round_num", "tick"])


# ---------------------------------------------------------------------------
# Phase-aware opt-in helper
# ---------------------------------------------------------------------------


def attach_phase_to_segments(
    segments_df: pl.DataFrame,
    phases_df: pl.DataFrame,
) -> pl.DataFrame:
    """Attach a ``phase`` column to segments based on each segment's start tick.

    The helper is opt-in — pass the output of
    :func:`awpy.phases.label_round_phases` when you have that module's
    layer available. A segment is tagged with the phase whose
    ``[start_tick, end_tick)`` contains its ``start_tick``. When the
    ``phases_df`` has no segment covering a given (round, tick), the
    ``phase`` column ends up null for that row.

    Args:
        segments_df: Output of :func:`awp_hold_segments`.
        phases_df: Output of :func:`awpy.phases.label_round_phases`.

    Returns:
        pl.DataFrame: ``segments_df`` plus a ``phase`` column.
    """
    if segments_df.is_empty():
        return segments_df.with_columns(pl.lit(None, dtype=pl.Utf8).alias("phase"))
    if phases_df.is_empty():
        return segments_df.with_columns(pl.lit(None, dtype=pl.Utf8).alias("phase"))

    sorted_segs = segments_df.sort(["round_num", "start_tick"])
    sorted_phases = phases_df.sort(["round_num", "start_tick"]).select(
        pl.col("round_num").cast(sorted_segs.schema["round_num"]),
        pl.col("start_tick").alias("_phase_start_tick"),
        pl.col("end_tick").alias("_phase_end_tick"),
        pl.col("phase"),
    )
    joined = sorted_segs.join_asof(
        sorted_phases,
        left_on="start_tick",
        right_on="_phase_start_tick",
        by="round_num",
        strategy="backward",
    )
    return joined.with_columns(
        pl.when(
            pl.col("_phase_end_tick").is_not_null()
            & (pl.col("start_tick") < pl.col("_phase_end_tick"))
        )
        .then(pl.col("phase"))
        .otherwise(None)
        .alias("phase"),
    ).drop(["_phase_start_tick", "_phase_end_tick"])


# ---------------------------------------------------------------------------
# Player style profile
# ---------------------------------------------------------------------------


def awp_player_style(
    demo: awpy.demo.Demo,
    config: AwpAnalysisConfig | None = None,
    *,
    segments: pl.DataFrame | None = None,
    summary: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Heuristic AWP style profile per player (aggregated across CT + T).

    The profile is rule-based and transparent — none of the scores are
    trained. They are coaching-friendly abstractions on top of the
    per-segment and per-player stats. See each column docstring below for
    the exact definition.

    Columns:
        * ``steamid``, ``name`` — player identity.
        * ``awp_rounds`` — rounds (across sides) where the player held AWP
          actively at some point.
        * ``awp_active_share`` — AWP-active ticks over total ticks across
          sides.
        * ``scoped_share_of_awp_time`` — scoped ticks over AWP-active
          ticks.
        * ``opening_involvement_rate`` — ``opening_awp_kills`` divided by
          ``max(awp_rounds, 1)``. High when the player is routinely the
          one opening rounds with the AWP.
        * ``top_callout_share`` — fraction of total AWP hold ticks spent
          at the single most-used (side, place, facing_bucket) cell. High
          = static, low = nomadic / rotate-heavy.
        * ``n_distinct_callouts`` — distinct (side, place, facing_bucket)
          cells that contain at least one hold; a higher number leans
          toward rotate-heavy style.
        * ``passive_hold_score`` — duration-weighted average of scoped
          share across segments. High = pre-aimed passive AWP; low =
          quick-peek / repeek style.
        * ``aggressive_peek_score`` — fraction of hold segments shorter
          than :attr:`AwpAnalysisConfig.short_hold_threshold_ticks` that
          had at least one shot. High = quick-peek shooter.
        * ``save_tendency`` — fraction of AWP-owned rounds where the
          player never made the AWP active. ``1 - awp_rounds /
          max(awp_owned_rounds, 1)``.
        * ``first_shot_success_rate`` — mirrors the per-player summary's
          metric (aggregated over sides).
        * ``died_before_shooting_rate`` — mirrors the per-player
          summary's metric.

    Args:
        demo: A parsed demo with :data:`AWP_ANALYSIS_PLAYER_PROPS`.
        config: Optional :class:`AwpAnalysisConfig`.
        segments: Optional pre-computed :func:`awp_hold_segments`.
        summary: Optional pre-computed :func:`awp_player_summary`.

    Returns:
        pl.DataFrame: One row per (``steamid``, ``name``), sorted by
        ``awp_active_share`` descending.
    """
    if config is None:
        config = DEFAULT_AWP_CONFIG
    if segments is None:
        segments = awp_hold_segments(demo, config)
    if summary is None:
        summary = awp_player_summary(demo, config, segments=segments)

    # Aggregate summary across sides.
    per_player = summary.group_by(["steamid", "name"]).agg(
        pl.col("total_ticks").sum().alias("total_ticks"),
        pl.col("awp_active_ticks").sum().alias("awp_active_ticks"),
        pl.col("scoped_ticks").sum().alias("scoped_ticks"),
        pl.col("awp_rounds").sum().alias("awp_rounds"),
        pl.col("awp_owned_rounds").sum().alias("awp_owned_rounds"),
        pl.col("opening_awp_kills").sum().alias("opening_awp_kills"),
        pl.col("first_shot_success_count").sum().alias("first_shot_success_count"),
        pl.col("segments_with_shot").sum().alias("segments_with_shot"),
        pl.col("died_before_shooting_count").sum().alias("died_before_shooting_count"),
        pl.col("n_segments").sum().alias("n_segments"),
    ).with_columns(
        pl.when(pl.col("total_ticks") > 0)
        .then(pl.col("awp_active_ticks") / pl.col("total_ticks"))
        .otherwise(0.0)
        .alias("awp_active_share"),
        pl.when(pl.col("awp_active_ticks") > 0)
        .then(pl.col("scoped_ticks") / pl.col("awp_active_ticks"))
        .otherwise(0.0)
        .alias("scoped_share_of_awp_time"),
        pl.when(pl.col("awp_rounds") > 0)
        .then(pl.col("opening_awp_kills") / pl.col("awp_rounds"))
        .otherwise(0.0)
        .alias("opening_involvement_rate"),
        pl.when(pl.col("segments_with_shot") > 0)
        .then(pl.col("first_shot_success_count") / pl.col("segments_with_shot"))
        .otherwise(0.0)
        .alias("first_shot_success_rate"),
        pl.when(pl.col("n_segments") > 0)
        .then(pl.col("died_before_shooting_count") / pl.col("n_segments"))
        .otherwise(0.0)
        .alias("died_before_shooting_rate"),
        pl.when(pl.col("awp_owned_rounds") > 0)
        .then(1.0 - pl.col("awp_rounds").cast(pl.Float64) / pl.col("awp_owned_rounds"))
        .otherwise(0.0)
        .alias("save_tendency"),
    )

    if segments.is_empty():
        shape_cols = per_player.with_columns(
            pl.lit(0.0).alias("top_callout_share"),
            pl.lit(0, dtype=pl.UInt32).alias("n_distinct_callouts"),
            pl.lit(0.0).alias("passive_hold_score"),
            pl.lit(0.0).alias("aggressive_peek_score"),
        )
    else:
        # Callout dispersion.
        cell_ticks = segments.group_by(
            ["steamid", "name", "side", "place", "facing_bucket"]
        ).agg(pl.col("duration_ticks").sum().alias("_cell_ticks"))
        dispersion = cell_ticks.group_by(["steamid", "name"]).agg(
            pl.when(pl.col("_cell_ticks").sum() > 0)
            .then(pl.col("_cell_ticks").max() / pl.col("_cell_ticks").sum())
            .otherwise(0.0)
            .alias("top_callout_share"),
            pl.len().cast(pl.UInt32).alias("n_distinct_callouts"),
        )

        # Duration-weighted passive score.
        passive = segments.with_columns(
            (pl.col("scoped_share") * pl.col("duration_ticks")).alias("_weighted")
        ).group_by(["steamid", "name"]).agg(
            pl.when(pl.col("duration_ticks").sum() > 0)
            .then(pl.col("_weighted").sum() / pl.col("duration_ticks").sum())
            .otherwise(0.0)
            .alias("passive_hold_score")
        )

        # Aggressive peek: short segments that had a shot.
        aggressive_peek = segments.with_columns(
            (
                (pl.col("duration_ticks") < config.short_hold_threshold_ticks)
                & (pl.col("shots") > 0)
            )
            .cast(pl.Float64)
            .alias("_short_shot"),
        ).group_by(["steamid", "name"]).agg(
            pl.col("_short_shot").mean().alias("aggressive_peek_score")
        )

        shape_cols = (
            per_player.join(dispersion, on=["steamid", "name"], how="left")
            .join(passive, on=["steamid", "name"], how="left")
            .join(aggressive_peek, on=["steamid", "name"], how="left")
            .with_columns(
                pl.col("top_callout_share").fill_null(0.0),
                pl.col("n_distinct_callouts").fill_null(0).cast(pl.UInt32),
                pl.col("passive_hold_score").fill_null(0.0),
                pl.col("aggressive_peek_score").fill_null(0.0),
            )
        )

    return shape_cols.select(
        [
            "steamid",
            "name",
            "awp_rounds",
            "awp_active_share",
            "scoped_share_of_awp_time",
            "opening_involvement_rate",
            "top_callout_share",
            "n_distinct_callouts",
            "passive_hold_score",
            "aggressive_peek_score",
            "save_tendency",
            "first_shot_success_rate",
            "died_before_shooting_rate",
        ]
    ).sort(["awp_active_share", "steamid"], descending=[True, False])


# ---------------------------------------------------------------------------
# Leaderboards
# ---------------------------------------------------------------------------


def awp_leaderboards(
    demo: awpy.demo.Demo,
    config: AwpAnalysisConfig | None = None,
    *,
    summary: pl.DataFrame | None = None,
    breakdown: pl.DataFrame | None = None,
    top_n: int = 5,
) -> dict[str, pl.DataFrame]:
    """Aggregate helper that produces several AWP leaderboards at once.

    Returns a dict keyed by leaderboard name. Useful as the first call in
    a scouting / coaching dashboard.

    Args:
        demo: A parsed demo with :data:`AWP_ANALYSIS_PLAYER_PROPS`.
        config: Optional :class:`AwpAnalysisConfig`.
        summary: Optional pre-computed :func:`awp_player_summary`.
        breakdown: Optional pre-computed :func:`awp_callout_breakdown`.
        top_n: Number of rows kept in per-player top / bottom slices of
            the callout breakdown (see returned keys).

    Returns:
        A ``dict[str, pl.DataFrame]`` with the following keys:
            * ``"by_awp_time_share"`` — per-player summary sorted by
              ``awp_active_share`` descending.
            * ``"by_scoped_share"`` — summary sorted by
              ``scoped_share_of_awp_time`` descending.
            * ``"by_awp_kills"`` — summary sorted by ``awp_kills`` desc.
            * ``"by_opening_awp_kills"`` — summary sorted by
              ``opening_awp_kills`` desc.
            * ``"top_effective_holds_per_player"`` — up to ``top_n``
              callout cells per player ranked by ``kills_per_1000_hold_ticks``.
            * ``"top_risky_holds_per_player"`` — up to ``top_n`` callout
              cells per player ranked by ``deaths_per_hold``.
    """
    if config is None:
        config = DEFAULT_AWP_CONFIG
    if summary is None:
        summary = awp_player_summary(demo, config)
    if breakdown is None:
        breakdown = awp_callout_breakdown(demo, config)

    result: dict[str, pl.DataFrame] = {
        "by_awp_time_share": summary.sort(
            ["awp_active_share", "steamid"], descending=[True, False]
        ),
        "by_scoped_share": summary.sort(
            ["scoped_share_of_awp_time", "steamid"], descending=[True, False]
        ),
        "by_awp_kills": summary.sort(
            ["awp_kills", "steamid"], descending=[True, False]
        ),
        "by_opening_awp_kills": summary.sort(
            ["opening_awp_kills", "steamid"], descending=[True, False]
        ),
    }

    if breakdown.is_empty():
        result["top_effective_holds_per_player"] = breakdown
        result["top_risky_holds_per_player"] = breakdown
        return result

    ranked_effective = breakdown.with_columns(
        pl.col("kills_per_1000_hold_ticks")
        .rank(method="ordinal", descending=True)
        .over("steamid")
        .alias("_rank_eff")
    ).filter(pl.col("_rank_eff") <= top_n).drop("_rank_eff")
    ranked_risky = breakdown.with_columns(
        pl.col("deaths_per_hold")
        .rank(method="ordinal", descending=True)
        .over("steamid")
        .alias("_rank_risk")
    ).filter(pl.col("_rank_risk") <= top_n).drop("_rank_risk")

    result["top_effective_holds_per_player"] = ranked_effective.sort(
        ["steamid", "kills_per_1000_hold_ticks"], descending=[False, True]
    )
    result["top_risky_holds_per_player"] = ranked_risky.sort(
        ["steamid", "deaths_per_hold"], descending=[False, True]
    )
    return result
