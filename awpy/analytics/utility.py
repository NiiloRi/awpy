# ruff: noqa: FBT003
# Polars expressions use positional booleans heavily (``pl.lit(True)`` etc.);
# disabling ``FBT003`` at the file level keeps the expressions readable.
"""First utility effectiveness / grenade impact layer.

This module sits on top of the :mod:`awpy.analytics` foundation and
produces *impact proxy* tables for smokes, flashbangs, molotov /
incendiary grenades and HE grenades. The tables are designed for
coaching and scouting use.

What this module *is*
---------------------

A rule-based, deterministic layer that links each thrown grenade to the
round-level outcome (did the thrower's side win the round / win the
opening duel / plant the bomb) and to a handful of temporal relations
(was the grenade thrown *before* the opening duel, *before* the plant,
*during* the post-plant window, …). On top of that it aggregates by
setup signature, by player and by phase / callout so that a coach can
see which utility patterns correlate with which outcomes.

What this module is **not**
---------------------------

This module does **not** make causal claims. Every metric is either:

* a direct observation (e.g. "this smoke landed on A Site"), or
* an *outcome-linked proxy* ("this setup was used in N rounds that the
  thrower's side won"), or
* a *temporal proxy* ("this flash detonated within 8 seconds before the
  opening duel").

Every docstring in this module labels its metrics accordingly. Do not
treat win-rate figures as effectiveness scores — they are correlation
signals, useful for prioritisation, not ground truth.

Public API
----------

* :class:`UtilityImpactConfig` — tunable time windows.
* :func:`grenade_impact_events` — per-grenade impact proxy table.
* :func:`smoke_setup_effectiveness` — per-signature smoke setup summary.
* :func:`smoke_player_impact`, :func:`flash_player_impact`,
  :func:`molotov_player_impact`, :func:`he_player_impact` —
  per-(player, side) summaries per grenade type.
* :func:`utility_player_summary` — combined per-(player, side) view.
* :func:`utility_phase_breakdown` — grenade_type x phase x callout
  roll-up.
* :func:`utility_outcome_breakdown` — configurable outcome-linked
  roll-up suitable for report filters.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import polars as pl

from awpy.analytics import (
    _is_flash_expr,
    _is_he_grenade_expr,
    _is_molotov_or_inc_expr,
    _is_smoke_grenade_expr,
    bomb_timeline,
    grenade_events_enriched,
    opening_duels,
    round_context,
    smoke_setups,
)

if TYPE_CHECKING:
    import awpy.demo


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UtilityImpactConfig:
    """Tunable time windows for :mod:`awpy.analytics.utility`.

    All windows are in seconds; the module converts them to ticks via
    ``demo.tickrate`` at call time. Defaults are coaching-oriented: an
    8-second pre-event window captures the typical "throw → event"
    latency, and the smoke / molotov active windows are the in-game
    detonation-cloud durations.
    """

    # Temporal proxy windows --------------------------------------------
    pre_opening_window_seconds: float = 8.0
    pre_plant_window_seconds: float = 10.0
    pre_contact_window_seconds: float = 6.0
    # Active-cloud windows ----------------------------------------------
    smoke_active_seconds: float = 18.0
    molotov_active_seconds: float = 7.0
    # HE damage attribution window (symmetric around end_tick) ----------
    he_damage_window_seconds: float = 2.0


DEFAULT_UTILITY_IMPACT_CONFIG = UtilityImpactConfig()


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _tickrate(demo: awpy.demo.Demo) -> int:
    """Return the demo tickrate, defaulting to 64 for malformed headers."""
    return int(getattr(demo, "tickrate", 64) or 64)


def _ensure_enriched(
    demo: awpy.demo.Demo,
    enriched: pl.DataFrame | None,
    phases_df: pl.DataFrame | None,
    presence: pl.DataFrame | None,
) -> pl.DataFrame:
    if enriched is not None:
        return enriched
    return grenade_events_enriched(demo, phases_df=phases_df, presence=presence)


def _ensure_round_ctx(
    demo: awpy.demo.Demo,
    round_ctx: pl.DataFrame | None,
) -> pl.DataFrame:
    if round_ctx is not None:
        return round_ctx
    return round_context(demo)


def _ensure_opening(
    demo: awpy.demo.Demo,
    opening: pl.DataFrame | None,
    phases_df: pl.DataFrame | None,
) -> pl.DataFrame:
    if opening is not None:
        return opening
    return opening_duels(demo, phases_df=phases_df)


def _ensure_bomb(
    demo: awpy.demo.Demo,
    bomb: pl.DataFrame | None,
    phases_df: pl.DataFrame | None,
) -> pl.DataFrame:
    if bomb is not None:
        return bomb
    return bomb_timeline(demo, phases_df=phases_df)


def _ensure_setups(
    demo: awpy.demo.Demo,
    setups: pl.DataFrame | None,
    enriched: pl.DataFrame | None,
    phases_df: pl.DataFrame | None,
    presence: pl.DataFrame | None,
) -> pl.DataFrame:
    if setups is not None:
        return setups
    return smoke_setups(
        demo, enriched=enriched, phases_df=phases_df, presence=presence
    )


def _attach_he_damage(
    he_events: pl.DataFrame,
    damages: pl.DataFrame,
    *,
    tickrate: int,
    window_seconds: float,
) -> pl.DataFrame:
    """Attach ``he_damage_dealt`` to HE rows.

    Attribution is a **temporal proxy**: for each HE detonation we sum
    ``dmg_health_real`` from ``demo.damages`` rows whose ``weapon``
    contains ``hegrenade``, same round and same attacker as the thrower,
    and whose tick is within ``window_seconds`` of the detonation
    ``end_tick``. When the parse lacks the required columns the column
    is filled with nulls so downstream aggregation can tell "damage not
    computable" from "damage = 0".
    """
    if he_events.is_empty():
        return he_events.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("he_damage_dealt")
        )

    needed = {"round_num", "attacker_steamid", "weapon", "tick", "dmg_health_real"}
    if damages.is_empty() or not needed.issubset(damages.columns):
        return he_events.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("he_damage_dealt")
        )

    he_damages = damages.filter(
        pl.col("weapon").fill_null("").str.to_lowercase().str.contains("hegrenade")
    )
    if he_damages.is_empty():
        return he_events.with_columns(pl.lit(0.0).alias("he_damage_dealt"))

    window_ticks = int(window_seconds * tickrate)

    dmg_narrow = he_damages.select(
        pl.col("round_num").cast(he_events.schema["round_num"]),
        pl.col("attacker_steamid")
        .cast(he_events.schema["thrower_steamid"])
        .alias("thrower_steamid"),
        pl.col("tick").alias("_dmg_tick"),
        pl.col("dmg_health_real").cast(pl.Float64).alias("_dmg"),
    )

    candidates = he_events.select(
        ["entity_id", "round_num", "thrower_steamid", "end_tick"]
    ).join(dmg_narrow, on=["round_num", "thrower_steamid"], how="left")

    aggregated = (
        candidates.filter(
            pl.col("_dmg_tick").is_not_null()
            & ((pl.col("_dmg_tick") - pl.col("end_tick")).abs() <= window_ticks)
        )
        .group_by("entity_id")
        .agg(pl.col("_dmg").sum().alias("he_damage_dealt"))
    )

    return he_events.join(aggregated, on="entity_id", how="left").with_columns(
        pl.col("he_damage_dealt").fill_null(0.0)
    )


def _attach_setup_signature(
    enriched: pl.DataFrame,
    setups: pl.DataFrame,
) -> pl.DataFrame:
    """Attach per-smoke ``setup_signature`` by joining on (round, side, start_tick window).

    A smoke belongs to the setup whose ``[start_tick, end_tick]`` envelope
    contains its ``start_tick``. Non-smoke grenades receive a null
    signature. Implementation: range-join each smoke against the matching
    setup row for its ``(round_num, side)`` and pick the enclosing
    interval.
    """
    if enriched.is_empty():
        return enriched.with_columns(
            pl.lit(None, dtype=pl.Utf8).alias("setup_signature")
        )
    if setups.is_empty():
        return enriched.with_columns(
            pl.lit(None, dtype=pl.Utf8).alias("setup_signature")
        )

    setups_narrow = setups.select(
        pl.col("round_num").cast(enriched.schema["round_num"]),
        pl.col("side").alias("thrower_side"),
        pl.col("start_tick").alias("_setup_start"),
        pl.col("end_tick").alias("_setup_end"),
        pl.col("setup_signature"),
    )

    joined = enriched.join(
        setups_narrow,
        on=["round_num", "thrower_side"],
        how="left",
    )

    # A smoke row qualifies when its own ``start_tick`` falls inside the
    # setup envelope. Non-smokes carry a null signature by construction
    # (the filter keeps non-smokes pristine).
    qualifies = (
        _is_smoke_grenade_expr()
        & pl.col("_setup_start").is_not_null()
        & (pl.col("start_tick") >= pl.col("_setup_start"))
        & (pl.col("start_tick") <= pl.col("_setup_end"))
    )
    joined = joined.with_columns(
        pl.when(qualifies)
        .then(pl.col("setup_signature"))
        .otherwise(None)
        .alias("setup_signature")
    )

    # Collapse duplicates introduced by the range join (a smoke can only
    # belong to one setup by construction).
    collapsed = (
        joined.sort(
            ["entity_id", "setup_signature"], nulls_last=True, descending=[False, True]
        )
        .group_by("entity_id", maintain_order=True)
        .agg(
            [pl.first(c) for c in joined.columns if c != "entity_id"]
        )
    )
    return collapsed.drop(["_setup_start", "_setup_end"]).sort(
        ["round_num", "start_tick", "entity_id"]
    )


# ---------------------------------------------------------------------------
# grenade_impact_events
# ---------------------------------------------------------------------------


_IMPACT_COLUMNS: tuple[str, ...] = (
    "entity_id",
    "map_name",
    "round_num",
    "grenade_type",
    "thrower_steamid",
    "thrower_name",
    "thrower_side",
    "thrower_place",
    "landing_place",
    "phase",
    "start_tick",
    "end_tick",
    "setup_signature",
    "round_winner",
    "thrower_side_won_round",
    "planted",
    "bomb_site",
    "thrower_side_planted",
    "opening_tick",
    "opening_attacker_side",
    "opening_attacker_steamid",
    "thrower_side_won_opening",
    "before_opening",
    "after_opening",
    "active_at_opening",
    "plant_tick",
    "before_plant",
    "after_plant",
    "active_at_plant",
    "he_damage_dealt",
)


def grenade_impact_events(
    demo: awpy.demo.Demo,
    *,
    enriched: pl.DataFrame | None = None,
    round_ctx: pl.DataFrame | None = None,
    opening: pl.DataFrame | None = None,
    bomb: pl.DataFrame | None = None,
    setups: pl.DataFrame | None = None,
    phases_df: pl.DataFrame | None = None,
    presence: pl.DataFrame | None = None,
    config: UtilityImpactConfig = DEFAULT_UTILITY_IMPACT_CONFIG,
) -> pl.DataFrame:
    """One row per thrown grenade with outcome-linked and temporal context.

    This is the foundation table of the impact layer. Every other
    summary in :mod:`awpy.analytics.utility` is an aggregation of this
    frame.

    Columns
    -------
    Direct observations:
        ``entity_id``, ``map_name``, ``round_num``, ``grenade_type``,
        ``thrower_steamid``, ``thrower_name``, ``thrower_side``,
        ``thrower_place``, ``landing_place``, ``phase``,
        ``start_tick``, ``end_tick``, ``setup_signature``,
        ``plant_tick``, ``bomb_site``, ``planted``,
        ``opening_tick``, ``opening_attacker_side``,
        ``opening_attacker_steamid``, ``round_winner``,
        ``he_damage_dealt``.

    Outcome-linked proxies:
        ``thrower_side_won_round`` — thrower's side was the round winner.
        ``thrower_side_planted`` — thrower was T and T planted.
        ``thrower_side_won_opening`` — thrower's side drew first blood.

    Temporal proxies:
        ``before_opening`` — ``end_tick`` is between
            ``opening_tick - pre_opening_window`` and ``opening_tick``.
        ``after_opening`` — ``end_tick`` strictly after ``opening_tick``.
        ``active_at_opening`` — smoke / molotov cloud active at
            ``opening_tick`` (uses ``smoke_active_seconds`` /
            ``molotov_active_seconds`` from ``config``). For
            flashbangs / HE this is always False (instantaneous).
        ``before_plant`` — ``end_tick`` within
            ``pre_plant_window_seconds`` before the round's plant tick.
        ``after_plant`` — ``end_tick`` strictly after the plant tick.
        ``active_at_plant`` — same cloud logic as ``active_at_opening``.

    Args:
        demo: A parsed :class:`awpy.demo.Demo`.
        enriched: Optional pre-computed
            :func:`awpy.analytics.grenade_events_enriched`.
        round_ctx: Optional pre-computed
            :func:`awpy.analytics.round_context`.
        opening: Optional pre-computed
            :func:`awpy.analytics.opening_duels`.
        bomb: Optional pre-computed
            :func:`awpy.analytics.bomb_timeline`.
        setups: Optional pre-computed
            :func:`awpy.analytics.smoke_setups`.
        phases_df: Optional
            :func:`awpy.phases.label_round_phases` output, used only when
            ``enriched`` / ``opening`` / ``bomb`` need to be computed.
        presence: Optional pre-computed
            :func:`awpy.analytics.player_presence`, forwarded to
            :func:`awpy.analytics.grenade_events_enriched`.
        config: :class:`UtilityImpactConfig` — windows for the temporal
            proxies.

    Returns:
        pl.DataFrame with :data:`_IMPACT_COLUMNS` columns, sorted by
        ``(round_num, start_tick, entity_id)``. Empty frames retain
        the declared schema.
    """
    enriched = _ensure_enriched(demo, enriched, phases_df, presence)
    if enriched.is_empty():
        return _empty_impact_events()

    round_ctx = _ensure_round_ctx(demo, round_ctx)
    opening = _ensure_opening(demo, opening, phases_df)
    setups = _ensure_setups(demo, setups, enriched, phases_df, presence)
    # ``bomb`` is only needed when ``round_ctx`` lacks the plant tick.
    _ = _ensure_bomb(demo, bomb, phases_df)

    tickrate = _tickrate(demo)

    # --- attach setup signature for smokes -----------------------------
    base = _attach_setup_signature(enriched, setups)

    # --- attach round outcome -----------------------------------------
    if round_ctx.is_empty() or "winner" not in round_ctx.columns:
        base = base.with_columns(
            pl.lit(None, dtype=pl.Utf8).alias("round_winner"),
            pl.lit(None, dtype=pl.Int64).alias("plant_tick"),
            pl.lit(None, dtype=pl.Utf8).alias("bomb_site"),
            pl.lit(False, dtype=pl.Boolean).alias("planted"),
        )
    else:
        ctx_narrow = round_ctx.select(
            pl.col("round_num").cast(base.schema["round_num"]),
            pl.col("winner").alias("round_winner"),
            pl.col("bomb_plant").alias("plant_tick"),
            pl.col("bomb_site"),
            pl.col("planted"),
        )
        base = base.join(ctx_narrow, on="round_num", how="left")

    # --- attach opening context ---------------------------------------
    if opening.is_empty():
        base = base.with_columns(
            pl.lit(None, dtype=pl.Int64).alias("opening_tick"),
            pl.lit(None, dtype=pl.Utf8).alias("opening_attacker_side"),
            pl.lit(None, dtype=pl.UInt64).alias("opening_attacker_steamid"),
        )
    else:
        op_narrow = opening.select(
            pl.col("round_num").cast(base.schema["round_num"]),
            pl.col("tick").alias("opening_tick"),
            pl.col("attacker_side").alias("opening_attacker_side"),
            pl.col("attacker_steamid").alias("opening_attacker_steamid"),
        )
        base = base.join(op_narrow, on="round_num", how="left")

    # --- derived booleans ---------------------------------------------
    pre_open_ticks = int(config.pre_opening_window_seconds * tickrate)
    pre_plant_ticks = int(config.pre_plant_window_seconds * tickrate)
    smoke_active_ticks = int(config.smoke_active_seconds * tickrate)
    moly_active_ticks = int(config.molotov_active_seconds * tickrate)

    base = base.with_columns(
        (pl.col("thrower_side") == pl.col("round_winner")).alias(
            "thrower_side_won_round"
        ),
        (
            (pl.col("thrower_side") == "t")
            & pl.col("planted").fill_null(False)
        ).alias("thrower_side_planted"),
        (pl.col("thrower_side") == pl.col("opening_attacker_side")).alias(
            "thrower_side_won_opening"
        ),
    )

    # Temporal proxies. For the cloud-active flags we need a grenade-type
    # dependent window: smokes / molotovs have real durations, flashes
    # and HE do not.
    active_window_expr = (
        pl.when(_is_smoke_grenade_expr())
        .then(pl.lit(smoke_active_ticks))
        .when(_is_molotov_or_inc_expr())
        .then(pl.lit(moly_active_ticks))
        .otherwise(pl.lit(0))
    )

    base = base.with_columns(
        # before_opening: end_tick just before opening_tick
        (
            pl.col("opening_tick").is_not_null()
            & (pl.col("end_tick") <= pl.col("opening_tick"))
            & ((pl.col("opening_tick") - pl.col("end_tick")) <= pre_open_ticks)
        ).alias("before_opening"),
        (
            pl.col("opening_tick").is_not_null()
            & (pl.col("end_tick") > pl.col("opening_tick"))
        ).alias("after_opening"),
        (
            pl.col("opening_tick").is_not_null()
            & (pl.col("start_tick") <= pl.col("opening_tick"))
            & (pl.col("opening_tick") <= pl.col("end_tick") + active_window_expr)
        ).alias("active_at_opening"),
        (
            pl.col("plant_tick").is_not_null()
            & (pl.col("end_tick") <= pl.col("plant_tick"))
            & ((pl.col("plant_tick") - pl.col("end_tick")) <= pre_plant_ticks)
        ).alias("before_plant"),
        (
            pl.col("plant_tick").is_not_null()
            & (pl.col("end_tick") > pl.col("plant_tick"))
        ).alias("after_plant"),
        (
            pl.col("plant_tick").is_not_null()
            & (pl.col("start_tick") <= pl.col("plant_tick"))
            & (pl.col("plant_tick") <= pl.col("end_tick") + active_window_expr)
        ).alias("active_at_plant"),
    )

    # --- HE damage attribution ----------------------------------------
    he_mask = _is_he_grenade_expr()
    he_rows = base.filter(he_mask)
    if he_rows.is_empty():
        base = base.with_columns(pl.lit(None, dtype=pl.Float64).alias("he_damage_dealt"))
    else:
        damages = getattr(demo, "damages", None)
        if damages is None:
            damages = pl.DataFrame()
        he_rows = _attach_he_damage(
            he_rows,
            damages,
            tickrate=tickrate,
            window_seconds=config.he_damage_window_seconds,
        )
        non_he = base.filter(~he_mask).with_columns(
            pl.lit(None, dtype=pl.Float64).alias("he_damage_dealt")
        )
        base = pl.concat([non_he, he_rows], how="diagonal_relaxed")

    # Final projection ------------------------------------------------
    missing = [c for c in _IMPACT_COLUMNS if c not in base.columns]
    for col in missing:
        base = base.with_columns(pl.lit(None).alias(col))
    return base.select(list(_IMPACT_COLUMNS)).sort(
        ["round_num", "start_tick", "entity_id"]
    )


def _empty_impact_events() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "entity_id": pl.Int64,
            "map_name": pl.Utf8,
            "round_num": pl.UInt32,
            "grenade_type": pl.Utf8,
            "thrower_steamid": pl.UInt64,
            "thrower_name": pl.Utf8,
            "thrower_side": pl.Utf8,
            "thrower_place": pl.Utf8,
            "landing_place": pl.Utf8,
            "phase": pl.Utf8,
            "start_tick": pl.Int64,
            "end_tick": pl.Int64,
            "setup_signature": pl.Utf8,
            "round_winner": pl.Utf8,
            "thrower_side_won_round": pl.Boolean,
            "planted": pl.Boolean,
            "bomb_site": pl.Utf8,
            "thrower_side_planted": pl.Boolean,
            "opening_tick": pl.Int64,
            "opening_attacker_side": pl.Utf8,
            "opening_attacker_steamid": pl.UInt64,
            "thrower_side_won_opening": pl.Boolean,
            "before_opening": pl.Boolean,
            "after_opening": pl.Boolean,
            "active_at_opening": pl.Boolean,
            "plant_tick": pl.Int64,
            "before_plant": pl.Boolean,
            "after_plant": pl.Boolean,
            "active_at_plant": pl.Boolean,
            "he_damage_dealt": pl.Float64,
        }
    )


# ---------------------------------------------------------------------------
# smoke_setup_effectiveness
# ---------------------------------------------------------------------------


def smoke_setup_effectiveness(
    demo: awpy.demo.Demo,
    *,
    setups: pl.DataFrame | None = None,
    round_ctx: pl.DataFrame | None = None,
    opening: pl.DataFrame | None = None,
    impact_events: pl.DataFrame | None = None,
    phases_df: pl.DataFrame | None = None,
    presence: pl.DataFrame | None = None,
    config: UtilityImpactConfig = DEFAULT_UTILITY_IMPACT_CONFIG,
) -> pl.DataFrame:
    """Per-signature smoke setup summary with outcome-linked proxies.

    Extends :func:`awpy.analytics.smoke_setup_summary` with several
    **outcome-linked proxy** columns:

    * ``rounds_won`` — number of (side-using-this-setup) rounds that the
      side won.
    * ``win_rate`` — ``rounds_won / usage_count``.
    * ``plants`` — number of usage rounds where the thrower side planted.
      For CT-side setups this stays 0 by design.
    * ``plant_rate`` — ``plants / usage_count``.
    * ``opening_wins`` — number of usage rounds where the thrower side
      won the opening duel.
    * ``opening_win_rate`` — ``opening_wins / usage_count``.
    * ``post_plant_usage`` — number of usage rounds where the setup's
      ``start_tick`` is strictly after the round's plant tick. Useful
      for identifying retake-support patterns (CT) or post-plant
      reinforcement (T).

    These metrics are **correlation signals, not causal effectiveness
    scores** — a setup's high ``win_rate`` can reflect an economy or
    map-veto effect that has nothing to do with the utility itself.

    Args:
        demo: A parsed :class:`awpy.demo.Demo`.
        setups: Optional pre-computed
            :func:`awpy.analytics.smoke_setups`.
        round_ctx: Optional pre-computed
            :func:`awpy.analytics.round_context`.
        opening: Optional pre-computed
            :func:`awpy.analytics.opening_duels`.
        impact_events: Optional pre-computed
            :func:`grenade_impact_events` for reuse.
        phases_df: Optional
            :func:`awpy.phases.label_round_phases` output.
        presence: Optional pre-computed
            :func:`awpy.analytics.player_presence`.
        config: :class:`UtilityImpactConfig`.

    Returns:
        pl.DataFrame with one row per ``(map_name, side, phase,
        setup_signature)``. Sorted by ``usage_count`` descending.
    """
    setups = _ensure_setups(demo, setups, None, phases_df, presence)
    if setups.is_empty():
        return _empty_setup_effectiveness()

    round_ctx = _ensure_round_ctx(demo, round_ctx)
    opening = _ensure_opening(demo, opening, phases_df)

    # Per-usage (one row per (round, side, setup_signature)) --------------
    usage = setups.select(
        ["round_num", "side", "phase", "map_name", "setup_signature",
         "start_tick", "end_tick", "source_places", "landing_places",
         "smoke_count"],
    )

    # Join round outcome
    if not round_ctx.is_empty() and "winner" in round_ctx.columns:
        ctx_narrow = round_ctx.select(
            pl.col("round_num").cast(usage.schema["round_num"]),
            pl.col("winner").alias("_winner"),
            pl.col("bomb_plant").alias("_plant_tick"),
            pl.col("planted").alias("_planted"),
        )
        usage = usage.join(ctx_narrow, on="round_num", how="left")
    else:
        usage = usage.with_columns(
            pl.lit(None, dtype=pl.Utf8).alias("_winner"),
            pl.lit(None, dtype=pl.Int64).alias("_plant_tick"),
            pl.lit(False, dtype=pl.Boolean).alias("_planted"),
        )

    # Join opening duel
    if not opening.is_empty():
        op_narrow = opening.select(
            pl.col("round_num").cast(usage.schema["round_num"]),
            pl.col("attacker_side").alias("_opening_side"),
        )
        usage = usage.join(op_narrow, on="round_num", how="left")
    else:
        usage = usage.with_columns(pl.lit(None, dtype=pl.Utf8).alias("_opening_side"))

    usage = usage.with_columns(
        (pl.col("side") == pl.col("_winner")).cast(pl.Int64).alias("_won"),
        (
            (pl.col("side") == "t") & pl.col("_planted").fill_null(False)
        ).cast(pl.Int64).alias("_planted_by_side"),
        (pl.col("side") == pl.col("_opening_side")).cast(pl.Int64).alias("_opening_win"),
        (
            pl.col("_plant_tick").is_not_null()
            & (pl.col("start_tick") > pl.col("_plant_tick"))
        ).cast(pl.Int64).alias("_post_plant"),
    )

    aggregated = (
        usage.group_by(
            ["map_name", "side", "phase", "setup_signature"], maintain_order=False
        )
        .agg(
            pl.len().cast(pl.UInt32).alias("usage_count"),
            pl.col("smoke_count").first().alias("smoke_count"),
            pl.col("source_places").first().alias("source_places"),
            pl.col("landing_places").first().alias("landing_places"),
            pl.col("_won").sum().cast(pl.Int64).alias("rounds_won"),
            pl.col("_planted_by_side").sum().cast(pl.Int64).alias("plants"),
            pl.col("_opening_win").sum().cast(pl.Int64).alias("opening_wins"),
            pl.col("_post_plant").sum().cast(pl.Int64).alias("post_plant_usage"),
        )
    )

    aggregated = aggregated.with_columns(
        (pl.col("rounds_won") / pl.col("usage_count")).alias("win_rate"),
        (pl.col("plants") / pl.col("usage_count")).alias("plant_rate"),
        (pl.col("opening_wins") / pl.col("usage_count")).alias("opening_win_rate"),
    )

    # If round_ctx was empty, flag the outcome-linked columns as null so
    # callers don't mistake "no data" for "zero wins".
    if round_ctx.is_empty() or "winner" not in round_ctx.columns:
        aggregated = aggregated.with_columns(
            pl.lit(None, dtype=pl.Int64).alias("rounds_won"),
            pl.lit(None, dtype=pl.Int64).alias("plants"),
            pl.lit(None, dtype=pl.Int64).alias("post_plant_usage"),
            pl.lit(None, dtype=pl.Float64).alias("win_rate"),
            pl.lit(None, dtype=pl.Float64).alias("plant_rate"),
        )
    if opening.is_empty():
        aggregated = aggregated.with_columns(
            pl.lit(None, dtype=pl.Int64).alias("opening_wins"),
            pl.lit(None, dtype=pl.Float64).alias("opening_win_rate"),
        )

    _ = impact_events  # unused placeholder for API symmetry with other fns
    _ = config

    return aggregated.select(
        [
            "map_name",
            "side",
            "phase",
            "setup_signature",
            "usage_count",
            "smoke_count",
            "source_places",
            "landing_places",
            "rounds_won",
            "win_rate",
            "plants",
            "plant_rate",
            "opening_wins",
            "opening_win_rate",
            "post_plant_usage",
        ]
    ).sort(["usage_count", "setup_signature"], descending=[True, False])


def _empty_setup_effectiveness() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "map_name": pl.Utf8,
            "side": pl.Utf8,
            "phase": pl.Utf8,
            "setup_signature": pl.Utf8,
            "usage_count": pl.UInt32,
            "smoke_count": pl.UInt32,
            "source_places": pl.List(pl.Utf8),
            "landing_places": pl.List(pl.Utf8),
            "rounds_won": pl.Int64,
            "win_rate": pl.Float64,
            "plants": pl.Int64,
            "plant_rate": pl.Float64,
            "opening_wins": pl.Int64,
            "opening_win_rate": pl.Float64,
            "post_plant_usage": pl.Int64,
        }
    )


# ---------------------------------------------------------------------------
# Per-type player summaries
# ---------------------------------------------------------------------------


def _player_impact_summary(
    impact_events: pl.DataFrame,
    *,
    grenade_mask: pl.Expr,
    kind: str,
    extra_agg: list[pl.Expr] | None = None,
) -> pl.DataFrame:
    """Shared backbone for :func:`smoke_player_impact` et al."""
    extra_agg = extra_agg or []
    if impact_events.is_empty():
        return _empty_player_impact(kind, extra_cols=[e.meta.output_name() for e in extra_agg])

    filtered = impact_events.filter(grenade_mask)
    if filtered.is_empty():
        return _empty_player_impact(kind, extra_cols=[e.meta.output_name() for e in extra_agg])

    grouped = filtered.group_by(
        ["thrower_steamid", "thrower_name", "thrower_side"], maintain_order=False
    ).agg(
        pl.len().cast(pl.UInt32).alias(f"{kind}_count"),
        pl.col("thrower_side_won_round").cast(pl.Int64).sum().alias(
            f"{kind}_rounds_won"
        ),
        pl.col("thrower_side_won_opening").cast(pl.Int64).sum().alias(
            f"{kind}_opening_wins"
        ),
        pl.col("before_opening").cast(pl.Int64).sum().alias(
            f"{kind}_before_opening"
        ),
        pl.col("before_plant").cast(pl.Int64).sum().alias(f"{kind}_before_plant"),
        pl.col("after_plant").cast(pl.Int64).sum().alias(f"{kind}_after_plant"),
        *extra_agg,
    )

    grouped = grouped.with_columns(
        (pl.col(f"{kind}_rounds_won") / pl.col(f"{kind}_count")).alias(
            f"{kind}_win_rate"
        ),
        (pl.col(f"{kind}_opening_wins") / pl.col(f"{kind}_count")).alias(
            f"{kind}_opening_win_rate"
        ),
    )

    return grouped.rename(
        {
            "thrower_steamid": "steamid",
            "thrower_name": "name",
            "thrower_side": "side",
        }
    ).sort([f"{kind}_count", "steamid"], descending=[True, False])


def _empty_player_impact(kind: str, *, extra_cols: list[str] | None = None) -> pl.DataFrame:
    base = {
        "steamid": pl.UInt64,
        "name": pl.Utf8,
        "side": pl.Utf8,
        f"{kind}_count": pl.UInt32,
        f"{kind}_rounds_won": pl.Int64,
        f"{kind}_opening_wins": pl.Int64,
        f"{kind}_before_opening": pl.Int64,
        f"{kind}_before_plant": pl.Int64,
        f"{kind}_after_plant": pl.Int64,
        f"{kind}_win_rate": pl.Float64,
        f"{kind}_opening_win_rate": pl.Float64,
    }
    for col in extra_cols or []:
        base[col] = pl.Float64
    return pl.DataFrame(schema=base)


def smoke_player_impact(
    demo: awpy.demo.Demo,
    *,
    impact_events: pl.DataFrame | None = None,
    **kwargs: object,
) -> pl.DataFrame:
    """Per-(player, side) smoke impact summary.

    Columns: ``steamid``, ``name``, ``side``, ``smoke_count``,
    ``smoke_rounds_won``, ``smoke_opening_wins``,
    ``smoke_before_opening``, ``smoke_before_plant``,
    ``smoke_after_plant``, ``smoke_win_rate``,
    ``smoke_opening_win_rate``, ``smoke_active_at_opening``.

    Every rate column is an **outcome-linked proxy**, not a measured
    effectiveness score.
    """
    events = impact_events if impact_events is not None else grenade_impact_events(
        demo, **kwargs
    )
    return _player_impact_summary(
        events,
        grenade_mask=_is_smoke_grenade_expr(),
        kind="smoke",
        extra_agg=[
            pl.col("active_at_opening").cast(pl.Int64).sum().alias(
                "smoke_active_at_opening"
            ),
        ],
    )


def flash_player_impact(
    demo: awpy.demo.Demo,
    *,
    impact_events: pl.DataFrame | None = None,
    **kwargs: object,
) -> pl.DataFrame:
    """Per-(player, side) flash impact summary.

    Flash-assist attribution is intentionally *not* included in this
    first version — awpy does not expose a clean per-event "enemy
    blinded" signal without deeper parser work. Instead we report a
    **temporal proxy**: ``flash_before_opening`` (flashes whose
    detonation falls in the ``pre_opening_window``) and
    ``flash_before_plant``.
    """
    events = impact_events if impact_events is not None else grenade_impact_events(
        demo, **kwargs
    )
    return _player_impact_summary(
        events,
        grenade_mask=_is_flash_expr(),
        kind="flash",
    )


def molotov_player_impact(
    demo: awpy.demo.Demo,
    *,
    impact_events: pl.DataFrame | None = None,
    **kwargs: object,
) -> pl.DataFrame:
    """Per-(player, side) molotov / incendiary impact summary.

    Adds ``molotov_active_at_plant`` for retake-side displacement
    patterns on top of the shared temporal proxies.
    """
    events = impact_events if impact_events is not None else grenade_impact_events(
        demo, **kwargs
    )
    return _player_impact_summary(
        events,
        grenade_mask=_is_molotov_or_inc_expr(),
        kind="molotov",
        extra_agg=[
            pl.col("active_at_plant").cast(pl.Int64).sum().alias(
                "molotov_active_at_plant"
            ),
        ],
    )


def he_player_impact(
    demo: awpy.demo.Demo,
    *,
    impact_events: pl.DataFrame | None = None,
    **kwargs: object,
) -> pl.DataFrame:
    """Per-(player, side) HE-grenade impact summary.

    Adds ``he_total_damage`` — the sum of ``he_damage_dealt`` across
    the player's HEs. HE damage attribution is a temporal proxy
    (weapon-name + attacker match + ±2 s window); see
    :func:`grenade_impact_events`.
    """
    events = impact_events if impact_events is not None else grenade_impact_events(
        demo, **kwargs
    )
    return _player_impact_summary(
        events,
        grenade_mask=_is_he_grenade_expr(),
        kind="he",
        extra_agg=[
            pl.col("he_damage_dealt").sum().alias("he_total_damage"),
        ],
    )


# ---------------------------------------------------------------------------
# Combined player summary
# ---------------------------------------------------------------------------


def utility_player_summary(
    demo: awpy.demo.Demo,
    *,
    impact_events: pl.DataFrame | None = None,
    **kwargs: object,
) -> pl.DataFrame:
    """Combined per-(player, side) utility summary across all grenade types.

    Builds :func:`smoke_player_impact`, :func:`flash_player_impact`,
    :func:`molotov_player_impact` and :func:`he_player_impact` and
    outer-joins them on ``(steamid, name, side)``. Null count columns
    are filled with 0 so downstream comparison is safe.

    Intended for:
    * finding high-volume utility throwers,
    * flagging players with high volume but low win-correlation,
    * side-by-side smoke / flash / molotov / HE breakdowns.

    All rates stay **outcome-linked proxies**.
    """
    events = impact_events if impact_events is not None else grenade_impact_events(
        demo, **kwargs
    )
    smoke = smoke_player_impact(demo, impact_events=events)
    flash = flash_player_impact(demo, impact_events=events)
    moly = molotov_player_impact(demo, impact_events=events)
    he = he_player_impact(demo, impact_events=events)

    join_keys = ["steamid", "name", "side"]
    merged = smoke
    for other in (flash, moly, he):
        merged = merged.join(other, on=join_keys, how="full", coalesce=True)

    # Fill null count-style columns with 0 for comparability.
    _count_suffixes = (
        "_count",
        "_rounds_won",
        "_opening_wins",
        "_before_opening",
        "_before_plant",
        "_after_plant",
    )
    _count_exact = {"smoke_active_at_opening", "molotov_active_at_plant"}
    count_cols = [
        c
        for c in merged.columns
        if c.endswith(_count_suffixes) or c in _count_exact
    ]
    if count_cols:
        merged = merged.with_columns(
            [pl.col(c).fill_null(0) for c in count_cols]
        )

    if "he_total_damage" in merged.columns:
        merged = merged.with_columns(pl.col("he_total_damage").fill_null(0.0))

    merged = merged.with_columns(
        (
            pl.col("smoke_count").fill_null(0)
            + pl.col("flash_count").fill_null(0)
            + pl.col("molotov_count").fill_null(0)
            + pl.col("he_count").fill_null(0)
        ).alias("utility_count"),
    )

    return merged.sort(["utility_count", "steamid"], descending=[True, False])


# ---------------------------------------------------------------------------
# Phase / callout breakdown
# ---------------------------------------------------------------------------


def utility_phase_breakdown(
    demo: awpy.demo.Demo,
    *,
    impact_events: pl.DataFrame | None = None,
    **kwargs: object,
) -> pl.DataFrame:
    """Grenade-type x phase x callout roll-up with outcome link.

    Columns: ``grenade_type_kind`` (``smoke`` / ``flash`` / ``molotov``
    / ``he`` / ``other``), ``side``, ``phase``, ``thrower_place``,
    ``landing_place``, ``usage_count``, ``rounds_won``, ``win_rate``.

    Useful for coaching questions like "which phase does CT smoke
    Ramp the most, and how often do they win that round" without
    needing any setup-signature logic.
    """
    events = impact_events if impact_events is not None else grenade_impact_events(
        demo, **kwargs
    )
    if events.is_empty():
        return _empty_phase_breakdown()

    kind_expr = (
        pl.when(_is_smoke_grenade_expr())
        .then(pl.lit("smoke"))
        .when(_is_flash_expr())
        .then(pl.lit("flash"))
        .when(_is_molotov_or_inc_expr())
        .then(pl.lit("molotov"))
        .when(_is_he_grenade_expr())
        .then(pl.lit("he"))
        .otherwise(pl.lit("other"))
        .alias("grenade_type_kind")
    )

    annotated = events.with_columns(kind_expr)
    grouped = (
        annotated.group_by(
            [
                "grenade_type_kind",
                "thrower_side",
                "phase",
                "thrower_place",
                "landing_place",
            ],
            maintain_order=False,
        )
        .agg(
            pl.len().cast(pl.UInt32).alias("usage_count"),
            pl.col("thrower_side_won_round").cast(pl.Int64).sum().alias(
                "rounds_won"
            ),
        )
        .rename({"thrower_side": "side"})
    )

    grouped = grouped.with_columns(
        (pl.col("rounds_won") / pl.col("usage_count")).alias("win_rate"),
    )

    return grouped.sort(
        ["usage_count", "grenade_type_kind", "thrower_place", "landing_place"],
        descending=[True, False, False, False],
        nulls_last=True,
    )


def _empty_phase_breakdown() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "grenade_type_kind": pl.Utf8,
            "side": pl.Utf8,
            "phase": pl.Utf8,
            "thrower_place": pl.Utf8,
            "landing_place": pl.Utf8,
            "usage_count": pl.UInt32,
            "rounds_won": pl.Int64,
            "win_rate": pl.Float64,
        }
    )


# ---------------------------------------------------------------------------
# Outcome-linked breakdown (report-filter friendly)
# ---------------------------------------------------------------------------


_VALID_BREAKDOWN_KEYS: frozenset[str] = frozenset(
    {
        "map_name",
        "thrower_side",
        "phase",
        "thrower_place",
        "landing_place",
        "grenade_type",
        "grenade_type_kind",
        "thrower_steamid",
        "thrower_name",
        "setup_signature",
    }
)


def utility_outcome_breakdown(
    demo: awpy.demo.Demo,
    *,
    group_by: tuple[str, ...] = ("map_name", "thrower_side", "phase"),
    impact_events: pl.DataFrame | None = None,
    **kwargs: object,
) -> pl.DataFrame:
    """Configurable outcome-linked breakdown for report filters.

    Aggregates :func:`grenade_impact_events` by any subset of the keys
    in :data:`_VALID_BREAKDOWN_KEYS`. Produces:

    * ``usage_count``
    * ``rounds_won`` / ``win_rate``
    * ``opening_wins`` / ``opening_win_rate``
    * ``planted_rounds`` / ``plant_rate``
    * ``he_damage_total`` (null for non-HE subsets)

    All rates are **outcome-linked proxies**. Use them for filter-driven
    UI work ("show me T flashes on Mirage landed at APS in contact phase,
    ordered by win-rate") and *not* for causal attribution.

    Args:
        demo: A parsed :class:`awpy.demo.Demo`.
        group_by: Tuple of grouping keys. Must be a subset of
            :data:`_VALID_BREAKDOWN_KEYS`. Order is preserved in output.
        impact_events: Optional pre-computed
            :func:`grenade_impact_events`.
        **kwargs: Forwarded to :func:`grenade_impact_events` when the
            caller did not pre-compute it.

    Returns:
        pl.DataFrame with the requested group keys plus metric columns.

    Raises:
        KeyError: if any ``group_by`` entry is not supported.
    """
    invalid = [key for key in group_by if key not in _VALID_BREAKDOWN_KEYS]
    if invalid:
        msg = (
            f"Unsupported group_by keys: {invalid}. "
            f"Allowed: {sorted(_VALID_BREAKDOWN_KEYS)}"
        )
        raise KeyError(msg)

    events = impact_events if impact_events is not None else grenade_impact_events(
        demo, **kwargs
    )
    if events.is_empty() or not group_by:
        return _empty_outcome_breakdown(group_by)

    if "grenade_type_kind" in group_by:
        events = events.with_columns(
            pl.when(_is_smoke_grenade_expr())
            .then(pl.lit("smoke"))
            .when(_is_flash_expr())
            .then(pl.lit("flash"))
            .when(_is_molotov_or_inc_expr())
            .then(pl.lit("molotov"))
            .when(_is_he_grenade_expr())
            .then(pl.lit("he"))
            .otherwise(pl.lit("other"))
            .alias("grenade_type_kind")
        )

    grouped = events.group_by(list(group_by), maintain_order=False).agg(
        pl.len().cast(pl.UInt32).alias("usage_count"),
        pl.col("thrower_side_won_round").cast(pl.Int64).sum().alias("rounds_won"),
        pl.col("thrower_side_won_opening").cast(pl.Int64).sum().alias("opening_wins"),
        pl.col("thrower_side_planted").cast(pl.Int64).sum().alias("planted_rounds"),
        pl.col("he_damage_dealt").sum().alias("he_damage_total"),
    )

    grouped = grouped.with_columns(
        (pl.col("rounds_won") / pl.col("usage_count")).alias("win_rate"),
        (pl.col("opening_wins") / pl.col("usage_count")).alias("opening_win_rate"),
        (pl.col("planted_rounds") / pl.col("usage_count")).alias("plant_rate"),
    )

    return grouped.select(
        [
            *group_by,
            "usage_count",
            "rounds_won",
            "win_rate",
            "opening_wins",
            "opening_win_rate",
            "planted_rounds",
            "plant_rate",
            "he_damage_total",
        ]
    ).sort(["usage_count", *group_by], descending=[True, *[False] * len(group_by)])


def _empty_outcome_breakdown(group_by: tuple[str, ...]) -> pl.DataFrame:
    schema: dict[str, pl.DataType] = dict.fromkeys(group_by, pl.Utf8)
    if "thrower_steamid" in schema:
        schema["thrower_steamid"] = pl.UInt64
    schema.update(
        {
            "usage_count": pl.UInt32,
            "rounds_won": pl.Int64,
            "win_rate": pl.Float64,
            "opening_wins": pl.Int64,
            "opening_win_rate": pl.Float64,
            "planted_rounds": pl.Int64,
            "plant_rate": pl.Float64,
            "he_damage_total": pl.Float64,
        }
    )
    return pl.DataFrame(schema=schema)
