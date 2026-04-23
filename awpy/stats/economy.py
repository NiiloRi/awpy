"""Economy analysis: freeze-end snapshots and a first buy classifier.

This module provides a lightweight economy layer on top of the parsed demo:

1. :func:`freeze_end_snapshot` returns one row per player per round captured
   at (or just after) the round's ``freeze_end`` tick. This is the canonical
   "what did each player have at round start" view.
2. :func:`round_economy` aggregates that snapshot to a per-round per-side
   summary and assigns a simple :data:`BUY_CLASSES` label to each team.

The classifier is deliberately rule-based in this first iteration. More
accurate buy detection requires tracking a team's savings across rounds,
which is left for a follow-up phase — see :data:`BUY_CLASS_THRESHOLDS` for
the current cut-offs and :data:`BUY_CLASSES` for the labels we emit.
"""

import polars as pl

import awpy.demo

# Player properties the economy helpers read from ``demo.ticks``. These are
# not part of the default :func:`Demo.parse` fetch because most pipelines do
# not need them, so the caller must opt in explicitly by passing this list
# to ``demo.parse(player_props=...)``. When any of the listed columns is
# missing, :func:`freeze_end_snapshot` raises a ``KeyError`` that points at
# this constant.
ECONOMY_PLAYER_PROPS: list[str] = [
    "inventory",
    "current_equip_value",
    "armor_value",
    "has_defuser",
    "has_helmet",
]

# Team-total ``current_equip_value`` cut-offs for the first pass of the buy
# classifier. These are conservative rule-of-thumb bands — genuine force-buy
# vs semi-buy detection needs round-over-round savings history, which is not
# yet modelled.
BUY_CLASS_THRESHOLDS: dict[str, int] = {
    "full_buy": 20000,
    "semi_buy": 10000,
    "force_buy": 5000,
}

# Labels this version can emit. ``bonus`` is *intentionally* absent: a
# genuine bonus round requires tracking the losing team's loss bonus across
# rounds, which is left to a follow-up phase.
BUY_CLASSES: tuple[str, ...] = ("full_buy", "semi_buy", "force_buy", "eco")


def _missing_columns(ticks: pl.DataFrame, required: list[str]) -> list[str]:
    """Return the subset of ``required`` that is not present on ``ticks``."""
    return [column for column in required if column not in ticks.columns]


def _classify_team_equip(team_equip_value: float) -> str:
    """Map a team's total equip value to a :data:`BUY_CLASSES` label.

    Thresholds come from :data:`BUY_CLASS_THRESHOLDS`. Anything below the
    ``force_buy`` cut-off falls into ``eco``.
    """
    if team_equip_value >= BUY_CLASS_THRESHOLDS["full_buy"]:
        return "full_buy"
    if team_equip_value >= BUY_CLASS_THRESHOLDS["semi_buy"]:
        return "semi_buy"
    if team_equip_value >= BUY_CLASS_THRESHOLDS["force_buy"]:
        return "force_buy"
    return "eco"


def freeze_end_snapshot(demo: awpy.demo.Demo) -> pl.DataFrame:
    """Build a per-player snapshot of state at each round's freeze-end.

    For every round in ``demo.rounds``, this function selects the earliest
    tick in ``demo.ticks`` whose value is at or after ``freeze_end`` and
    keeps one row per (round_num, steamid). This "first tick at or after
    freeze_end" rule is a conservative fallback that still gives a
    deterministic anchor when ``freeze_end`` itself is not exactly sampled
    in the tick stream.

    The function is opt-in: ``demo.ticks`` must include the economy columns
    listed in :data:`ECONOMY_PLAYER_PROPS`. Parse the demo with, e.g.::

        demo.parse(player_props=awpy.stats.economy.ECONOMY_PLAYER_PROPS)

    before calling this function. A clear ``KeyError`` is raised if those
    columns are missing.

    Args:
        demo: A parsed :class:`awpy.demo.Demo` with the economy player props
            present on ``demo.ticks``.

    Returns:
        pl.DataFrame: One row per (``round_num``, ``steamid``). Always
        contains ``round_num``, ``tick``, ``name``, ``steamid``, ``side``,
        ``inventory``, ``current_equip_value``, ``armor_value``,
        ``has_helmet``, ``has_defuser``. ``health`` and ``place`` are also
        included when they are present on ``demo.ticks``.

    Raises:
        KeyError: If ``demo.ticks`` is missing any economy column.
    """
    missing = _missing_columns(demo.ticks, ECONOMY_PLAYER_PROPS)
    if missing:
        err_msg = (
            f"demo.ticks is missing economy columns: {missing}. "
            "Re-parse with: demo.parse(player_props=awpy.stats.economy.ECONOMY_PLAYER_PROPS)."
        )
        raise KeyError(err_msg)

    freeze_ends = demo.rounds.select(
        pl.col("round_num"),
        pl.col("freeze_end").alias("freeze_end_tick"),
    )

    # Keep only tick rows at or after each round's freeze_end. The inner join
    # on ``round_num`` means a tick can only be matched to its own round, so
    # the "nearest tick >= freeze_end" lookup cannot leak across rounds.
    after_freeze = demo.ticks.join(freeze_ends, on="round_num", how="inner").filter(
        pl.col("tick") >= pl.col("freeze_end_tick")
    )

    # Per (round_num, steamid) keep the earliest qualifying tick — i.e. the
    # tick closest to freeze_end but not before it. ``maintain_order=True``
    # together with the pre-sort makes ``first()`` deterministic.
    snapshot = (
        after_freeze.sort(["round_num", "steamid", "tick"])
        .group_by(["round_num", "steamid"], maintain_order=True)
        .first()
    )

    candidate_cols = [
        "round_num",
        "tick",
        "name",
        "steamid",
        "side",
        "inventory",
        "current_equip_value",
        "armor_value",
        "has_helmet",
        "has_defuser",
        "health",
        "place",
    ]
    output_cols = [column for column in candidate_cols if column in snapshot.columns]
    return snapshot.select(output_cols).sort(["round_num", "steamid"])


def round_economy(
    demo: awpy.demo.Demo,
    snapshot: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Aggregate a freeze-end snapshot to per-round per-side economy with a buy class.

    The buy class is assigned from the team's total ``current_equip_value`` at
    freeze-end using :data:`BUY_CLASS_THRESHOLDS`. Classes:

    * ``full_buy`` — team equip value ``>= 20000``.
    * ``semi_buy`` — ``10000 <= team equip value < 20000``.
    * ``force_buy`` — ``5000 <= team equip value < 10000``. This band cannot
      be reliably separated from semi-buy without savings history; we emit
      the label as a pragmatic first approximation.
    * ``eco`` — ``< 5000``.

    The ``bonus`` class is **not** emitted in this version because detecting
    a true bonus round requires cross-round money tracking.

    Args:
        demo: A parsed :class:`awpy.demo.Demo`.
        snapshot: Optional pre-computed :func:`freeze_end_snapshot` output. If
            ``None``, it is computed on the fly.

    Returns:
        pl.DataFrame: One row per (``round_num``, ``side``) with columns
        ``round_num``, ``side``, ``n_players``, ``team_equip_value``,
        ``avg_equip_value``, ``armor_count``, ``helmet_count``,
        ``defuser_count``, ``buy_class``.

    Notes:
        * Sides without a snapshot row in a given round (e.g. round data
          missing for a side) are simply absent from the output.
        * The ``defuser_count`` is always zero on the T side because only CTs
          carry defusers; downstream code can safely ignore that column for
          the T side.
    """
    if snapshot is None:
        snapshot = freeze_end_snapshot(demo)

    agg = snapshot.group_by(["round_num", "side"], maintain_order=True).agg(
        pl.len().alias("n_players"),
        pl.col("current_equip_value").sum().alias("team_equip_value"),
        pl.col("current_equip_value").mean().alias("avg_equip_value"),
        (pl.col("armor_value") > 0).sum().alias("armor_count"),
        pl.col("has_helmet").sum().alias("helmet_count"),
        pl.col("has_defuser").sum().alias("defuser_count"),
    )

    return agg.with_columns(
        pl.col("team_equip_value")
        .map_elements(_classify_team_equip, return_dtype=pl.String)
        .alias("buy_class")
    ).sort(["round_num", "side"])
