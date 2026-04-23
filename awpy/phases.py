"""Rule-based round phase labelling — a first, transparent timeline layer.

This is intentionally a simple, deterministic heuristic pass. It turns each
round into a small ordered sequence of phase segments so that downstream
analytics (first-contact stats, util effectiveness, post-plant shape,
retake timing, ...) have a shared, stable timeline to align against.

Phases
------

The emitted phases come from :data:`PHASES`:

* ``default`` — starts at the round's ``freeze_end`` tick. Runs until
  something more specific is triggered.
* ``contact`` — starts at the first **cross-team damage or kill** of the
  round. This is the earliest moment a bullet actually crosses team lines.
* ``exec`` — starts at the first tick of a sliding window where at least
  :attr:`PhaseDetectionConfig.exec_min_utility_count` utility detonations
  (smoke, flash, HE, molotov/incendiary) from **one single side** fall
  within :attr:`PhaseDetectionConfig.exec_window_seconds`. This is our
  "committed-util exec" proxy.
* ``post_plant`` — starts at ``bomb_plant``. Only emitted when the round
  had a plant.
* ``retake_or_save`` — starts at the first post-plant kill whose attacker
  is on the CT side (a minimal retake proxy). Emitted only after
  ``post_plant`` and only when such a kill exists.

All phases stay within ``[freeze_end, end)`` of their round. A round for
which no transition trigger is detected ends up with a single ``default``
segment spanning the whole play window — that is the conservative fallback.

Determinism and transparency
----------------------------

Every transition is derived from a single observable anchor
(``bomb_plant``, first cross-team damage tick, sliding-window util count,
first post-plant CT-attacker kill). No ML, no scoring, no thresholds hidden
inside code flow. Every knob lives on :class:`PhaseDetectionConfig`.

Output
------

* :func:`label_round_phases` returns a segment table with one row per phase
  per round: ``round_num``, ``phase``, ``start_tick``, ``end_tick``.
  Intervals are **half-open** — ``start_tick`` is inclusive and
  ``end_tick`` is exclusive — so contiguous segments share a boundary tick
  without overlapping.
* :func:`attach_phase_to_ticks` returns a non-destructive copy of any
  tick-like frame with an added ``phase`` column, using the segment table
  as a lookup.

Known limits (first version — intentionally kept small)
-------------------------------------------------------

* ``exec`` detection is util-count based. Silent execs without heavy util
  usage will not trigger it — those rounds simply get no ``exec`` segment.
* ``retake_or_save`` is triggered by the first CT-attacker kill after
  ``bomb_plant``. If the Ts get killed without any CT-attacker kill (e.g.
  by self-damage), no ``retake_or_save`` is emitted. Saves without a
  retake attempt are not detected at all in v1.
* No positional / space-control / visibility logic. Those layers belong to
  a later phase.
* No rounds.bomb_plant column means no ``post_plant`` / ``retake_or_save``
  on that round, by design.
"""

from dataclasses import dataclass

import polars as pl

import awpy.constants
import awpy.demo
import awpy.parsers.rounds

PHASES: tuple[str, ...] = (
    "default",
    "contact",
    "exec",
    "post_plant",
    "retake_or_save",
)


@dataclass(frozen=True)
class PhaseDetectionConfig:
    """Tunable knobs for :func:`label_round_phases`.

    Exposed as an explicit dataclass so downstream users can tweak the
    heuristics without having to patch the module.
    """

    # --- exec detection ---------------------------------------------------
    # How many same-side utility detonations must fall inside
    # ``exec_window_seconds`` to trigger the ``exec`` phase.
    exec_min_utility_count: int = 3
    exec_window_seconds: float = 5.0
    # demoparser2 event names that count as utility detonations. Molotov
    # and incendiary are exposed as "inferno_startburn"; a smoke pop is
    # "smokegrenade_detonate"; etc. The listed names must match keys in
    # ``demo.events``.
    exec_utility_events: tuple[str, ...] = (
        "smokegrenade_detonate",
        "flashbang_detonate",
        "hegrenade_detonate",
        "inferno_startburn",
    )


DEFAULT_PHASE_CONFIG = PhaseDetectionConfig()


# ---------------------------------------------------------------------------
# Anchor detectors
# ---------------------------------------------------------------------------


def _first_contact_tick(demo: awpy.demo.Demo) -> pl.DataFrame:
    """Per-round: earliest cross-team damage tick (or null if none)."""
    damages = demo.damages
    required_cols = {"tick", "round_num", "attacker_side", "victim_side"}
    if not required_cols.issubset(damages.columns):
        return pl.DataFrame(schema={"round_num": pl.Int64, "contact_tick": pl.Int64})

    cross_team = damages.filter(
        pl.col("attacker_side").is_not_null()
        & pl.col("victim_side").is_not_null()
        & (pl.col("attacker_side") != pl.col("victim_side"))
    )
    if cross_team.is_empty():
        return pl.DataFrame(schema={"round_num": pl.Int64, "contact_tick": pl.Int64})

    return cross_team.group_by("round_num").agg(pl.col("tick").min().alias("contact_tick"))


def _collect_utility_detonations(
    demo: awpy.demo.Demo,
    config: PhaseDetectionConfig,
) -> pl.DataFrame:
    """Return one row per utility detonation with ``round_num``, ``tick``, ``side``.

    Rounds are assigned by :func:`awpy.parsers.rounds.apply_round_num`.
    Events missing a ``user_side`` / ``side`` column are skipped (we can't
    attribute them to a side).
    """
    empty_schema = {"round_num": pl.Int64, "tick": pl.Int64, "side": pl.Utf8}
    events = getattr(demo, "events", None)
    if not events:
        return pl.DataFrame(schema=empty_schema)

    frames: list[pl.DataFrame] = []
    for event_name in config.exec_utility_events:
        df = events.get(event_name)
        if df is None or df.is_empty():
            continue
        side_col: str | None
        if "user_side" in df.columns:
            side_col = "user_side"
        elif "side" in df.columns:
            side_col = "side"
        else:
            continue
        if "tick" not in df.columns:
            continue
        narrowed = df.select(
            pl.col("tick"),
            pl.col(side_col).alias("side"),
        )
        with_round = awpy.parsers.rounds.apply_round_num(
            narrowed, rounds_df=demo.rounds, tick_col="tick"
        ).filter(pl.col("round_num").is_not_null() & pl.col("side").is_not_null())
        frames.append(with_round.select(["round_num", "tick", "side"]))

    if not frames:
        return pl.DataFrame(schema=empty_schema)
    return pl.concat(frames).sort(["round_num", "side", "tick"])


def _exec_tick(demo: awpy.demo.Demo, config: PhaseDetectionConfig) -> pl.DataFrame:
    """Per-round: earliest tick that starts a same-side util cluster."""
    detonations = _collect_utility_detonations(demo, config)
    schema = {"round_num": pl.Int64, "exec_tick": pl.Int64}
    if detonations.is_empty():
        return pl.DataFrame(schema=schema)

    window_ticks = demo.tickrate * config.exec_window_seconds
    shift_n = config.exec_min_utility_count - 1

    # For each (round_num, side), look ahead to the N-1-th detonation; if
    # that one's tick is within ``window_ticks`` of the current, the
    # current tick is the start of a valid exec cluster.
    with_lookahead = detonations.with_columns(
        pl.col("tick").shift(-shift_n).over(["round_num", "side"]).alias("_cluster_end"),
    )
    candidates = with_lookahead.filter(
        pl.col("_cluster_end").is_not_null()
        & ((pl.col("_cluster_end") - pl.col("tick")) <= window_ticks)
    )
    if candidates.is_empty():
        return pl.DataFrame(schema=schema)
    return candidates.group_by("round_num").agg(pl.col("tick").min().alias("exec_tick"))


def _retake_tick(demo: awpy.demo.Demo) -> pl.DataFrame:
    """Per-round: first post-plant tick where a CT attacker kills anyone."""
    schema = {"round_num": pl.Int64, "retake_tick": pl.Int64}
    rounds_df = demo.rounds
    if "bomb_plant" not in rounds_df.columns:
        return pl.DataFrame(schema=schema)
    planted = rounds_df.filter(pl.col("bomb_plant").is_not_null()).select(
        "round_num", pl.col("bomb_plant").alias("plant_tick")
    )
    if planted.is_empty():
        return pl.DataFrame(schema=schema)

    kills = demo.kills
    if "attacker_side" not in kills.columns:
        return pl.DataFrame(schema=schema)

    return (
        kills.join(planted, on="round_num", how="inner")
        .filter(
            (pl.col("tick") > pl.col("plant_tick"))
            & (pl.col("attacker_side") == awpy.constants.CT_SIDE)
        )
        .group_by("round_num")
        .agg(pl.col("tick").min().alias("retake_tick"))
    )


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------


def _segment_one_round(record: dict) -> list[dict]:
    """Turn a single round's anchor ticks into an ordered phase segment list.

    The function is pure — no demo, no config. That keeps the segmentation
    rule unit-testable without any Polars or demo plumbing. The input
    ``record`` must carry: ``round_num``, ``freeze_end``, ``end``,
    ``plant_tick``, ``contact_tick``, ``exec_tick``, ``retake_tick``
    (nullable except ``round_num``, ``freeze_end``, ``end``).

    The output is a list of ``{round_num, phase, start_tick, end_tick}``
    dicts with contiguous, non-overlapping half-open intervals. If the
    phase math collapses to zero length (e.g. ``end == freeze_end``), an
    empty list is returned instead of emitting degenerate segments.
    """
    round_num = record["round_num"]
    freeze_end = record["freeze_end"]
    end = record["end"]
    plant = record.get("plant_tick")
    contact = record.get("contact_tick")
    exec_t = record.get("exec_tick")
    retake = record.get("retake_tick")

    if freeze_end is None or end is None or end <= freeze_end:
        return []

    # Collect transitions as (tick, new_phase). Later conflicts resolved by
    # sorting on tick and keeping all of them in order.
    transitions: list[tuple[int, str]] = []

    if contact is not None and freeze_end < contact < end:
        transitions.append((contact, "contact"))

    # ``exec`` is only recorded before the bomb goes down — once the plant
    # happens the attacker execution phase is effectively over.
    if (
        exec_t is not None
        and freeze_end < exec_t < end
        and (plant is None or exec_t < plant)
    ):
        transitions.append((exec_t, "exec"))

    if plant is not None and freeze_end < plant < end:
        transitions.append((plant, "post_plant"))

    if (
        retake is not None
        and plant is not None
        and freeze_end < retake < end
        and retake > plant
    ):
        transitions.append((retake, "retake_or_save"))

    transitions.sort(key=lambda item: item[0])

    segments: list[dict] = []
    current_phase = "default"
    current_start = freeze_end
    for tick, new_phase in transitions:
        if tick > current_start:
            segments.append(
                {
                    "round_num": round_num,
                    "phase": current_phase,
                    "start_tick": current_start,
                    "end_tick": tick,
                }
            )
        current_phase = new_phase
        current_start = tick
    if end > current_start:
        segments.append(
            {
                "round_num": round_num,
                "phase": current_phase,
                "start_tick": current_start,
                "end_tick": end,
            }
        )
    return segments


def label_round_phases(
    demo: awpy.demo.Demo,
    config: PhaseDetectionConfig | None = None,
) -> pl.DataFrame:
    """Label each round with a deterministic, rule-based phase timeline.

    See the module docstring for a full description of the phases and the
    heuristics behind them.

    Args:
        demo: A parsed :class:`awpy.demo.Demo`. Must have ``rounds``,
            ``kills``, ``damages``, and ``events`` populated.
        config: Optional :class:`PhaseDetectionConfig`. Defaults to
            :data:`DEFAULT_PHASE_CONFIG`.

    Returns:
        pl.DataFrame with columns ``round_num``, ``phase``, ``start_tick``,
        ``end_tick``. Rows are sorted by ``(round_num, start_tick)`` and
        intervals are half-open: ``[start_tick, end_tick)``.

    Notes:
        * Rounds whose ``freeze_end`` or ``end`` is missing are skipped.
        * Segments from different rounds are independent.
    """
    if config is None:
        config = DEFAULT_PHASE_CONFIG

    rounds_df = demo.rounds
    contact = _first_contact_tick(demo)
    exec_df = _exec_tick(demo, config)
    retake = _retake_tick(demo)

    # Per-round anchor table. ``bomb_plant`` is the optional plant tick;
    # may be named differently across versions — stay on the documented name.
    plant_col = pl.col("bomb_plant") if "bomb_plant" in rounds_df.columns else pl.lit(None)
    anchors = (
        rounds_df.select(
            pl.col("round_num"),
            pl.col("freeze_end"),
            pl.col("end"),
            plant_col.alias("plant_tick"),
        )
        .join(contact, on="round_num", how="left")
        .join(exec_df, on="round_num", how="left")
        .join(retake, on="round_num", how="left")
        .sort("round_num")
    )

    # Segmentation is a tiny state machine — cleanest in Python. There
    # are O(20-30) rounds per demo so the cost is negligible.
    all_segments: list[dict] = []
    for record in anchors.iter_rows(named=True):
        all_segments.extend(_segment_one_round(record))

    if not all_segments:
        return pl.DataFrame(
            schema={
                "round_num": pl.Int64,
                "phase": pl.Utf8,
                "start_tick": pl.Int64,
                "end_tick": pl.Int64,
            }
        )
    return pl.DataFrame(all_segments).sort(["round_num", "start_tick"])


def attach_phase_to_ticks(
    ticks_df: pl.DataFrame,
    phases_df: pl.DataFrame,
) -> pl.DataFrame:
    """Return a copy of ``ticks_df`` with an added ``phase`` column.

    The operation is non-destructive — ``ticks_df`` is not modified in
    place, and ``demo.ticks`` is only touched if the caller passes it in.
    Ticks that fall outside any phase segment for their round get a
    ``null`` phase.

    Args:
        ticks_df: Any frame with at least ``round_num`` and ``tick``
            columns (e.g. ``demo.ticks``).
        phases_df: Output of :func:`label_round_phases`.

    Returns:
        pl.DataFrame: ``ticks_df`` plus a ``phase`` column.
    """
    if ticks_df.is_empty():
        return ticks_df.with_columns(pl.lit(None, dtype=pl.Utf8).alias("phase"))

    sorted_ticks = ticks_df.sort(["round_num", "tick"]).set_sorted("tick")
    sorted_phases = phases_df.sort(["round_num", "start_tick"]).set_sorted("start_tick")
    joined = sorted_ticks.join_asof(
        sorted_phases.select(["round_num", "start_tick", "end_tick", "phase"]),
        left_on="tick",
        right_on="start_tick",
        by="round_num",
        strategy="backward",
    )
    # If the joined segment actually ends before this tick (the asof match
    # was from a prior segment in the same round — which shouldn't happen
    # for contiguous segments but does happen when a tick sits before the
    # round's first segment), null the phase so we don't lie about it.
    return joined.with_columns(
        pl.when(pl.col("end_tick").is_not_null() & (pl.col("tick") < pl.col("end_tick")))
        .then(pl.col("phase"))
        .otherwise(None)
        .alias("phase"),
    ).drop(["start_tick", "end_tick"])
