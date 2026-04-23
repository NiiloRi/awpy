# ruff: noqa: FBT003
# Polars expressions use positional booleans heavily (``pl.lit(True)`` etc.);
# disabling ``FBT003`` at the file level keeps the expressions readable.
"""Semantic analysis layer — canonical tables for coaching-level analytics.

This module is the **foundation** layer that sits on top of the parser
(`awpy.demo`), the optional phase layer (`awpy.phases`), and the optional
economy / AWP / visibility analytics. It **does not** compute tendencies,
produce reports, or draw charts. Instead, it produces seven standardised
tables that every downstream report, dashboard, and scouting tool can
rely on.

Why a dedicated layer?

Coaching-grade analytics repeatedly needs the same intermediate shapes:
"what happened in this round", "where were my players at tick T", "who
drew first blood where, and was it traded", "how did the bomb timeline
unfold", "where do grenades land", "give me one row per position for
the heatmap". Computing those shapes ad-hoc in every tool creates subtle
inconsistencies. This module canonicalises them.

The seven tables
----------------

* :func:`round_context` — one row per round (start / end / winner /
  reason / bomb plant status / opening-kill context). Optional opt-in
  integrations: per-side buy class from
  :mod:`awpy.stats.economy`.
* :func:`player_presence` — per-tick per-player frame with the canonical
  position / place / alive / optional weapon / optional phase columns.
  Analysis-friendly, not a raw copy of ``demo.ticks``.
* :func:`team_presence` — per-(round, tick, side, place) team occupancy
  roll-up. Foundation for default / stack / control patterns.
* :func:`opening_duels` — per-round opening kill with enriched duel
  context (positions, place, weapon, trade flag, phase).
* :func:`grenade_events_enriched` — one row per thrown grenade with
  throw/land ticks, positions, thrower side, and optional phase. Extends
  naturally into grenade lineup and effectiveness analytics later.
* :func:`bomb_timeline` — one row per bomb-related event in canonical
  order (drop / pickup / plant / defuse / detonate).
* :func:`heatmap_points` — per-tick per-player position points tagged
  with ``map_name``, ready for cross-demo aggregation.

Design principles
-----------------

* **Opt-in enrichment.** ``phases_df`` and economy summaries are
  parameters. The functions work without them and the shape of the
  output is stable.
* **Additive API.** No existing awpy API is changed. Imports in the
  module body are only from the parser layer. The phase /
  economy / visibility layers are not imported — callers pass pre-computed
  frames if they want that enrichment.
* **Deterministic output.** Every table is explicitly sorted. Same demo,
  same output.
* **Coaching-first columns, technology second.** Column names match how
  a coach would describe the data (``winner``, ``bomb_site``,
  ``opening_attacker_side``, ``player_count``) rather than raw parser
  names.

This module is intentionally *not* a reporting layer. Later phases can
build tendency reports, scouting summaries, strat-cluster analysis, and
visualisations on top of these frames without re-deriving the same
intermediate shapes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

if TYPE_CHECKING:
    import awpy.demo


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _attach_phase_by_tick(
    df: pl.DataFrame,
    phases_df: pl.DataFrame | None,
    *,
    tick_col: str = "tick",
) -> pl.DataFrame:
    """Return ``df`` with a ``phase`` column attached via (round_num, tick).

    The phase is looked up via ``join_asof`` on the phase's ``start_tick``
    within each ``round_num``. Rows whose tick does not fall into any
    phase segment (or where ``phases_df`` is ``None``/empty) get a null
    ``phase``. This mirrors :func:`awpy.phases.attach_phase_to_ticks` but
    lives inside :mod:`awpy.analytics` so the module does not import
    :mod:`awpy.phases` (keeps the dependency directions clean).
    """
    if phases_df is None or phases_df.is_empty():
        return df.with_columns(pl.lit(None, dtype=pl.Utf8).alias("phase"))
    if df.is_empty():
        return df.with_columns(pl.lit(None, dtype=pl.Utf8).alias("phase"))

    df_sorted = df.sort(["round_num", tick_col])
    phases_sorted = phases_df.sort(["round_num", "start_tick"]).select(
        pl.col("round_num").cast(df_sorted.schema["round_num"]),
        pl.col("start_tick").alias("_phase_start_tick"),
        pl.col("end_tick").alias("_phase_end_tick"),
        pl.col("phase"),
    )
    joined = df_sorted.join_asof(
        phases_sorted,
        left_on=tick_col,
        right_on="_phase_start_tick",
        by="round_num",
        strategy="backward",
    )
    return joined.with_columns(
        pl.when(
            pl.col("_phase_end_tick").is_not_null()
            & (pl.col(tick_col) < pl.col("_phase_end_tick"))
        )
        .then(pl.col("phase"))
        .otherwise(None)
        .alias("phase"),
    ).drop(["_phase_start_tick", "_phase_end_tick"])


# ---------------------------------------------------------------------------
# Round context
# ---------------------------------------------------------------------------


def round_context(
    demo: awpy.demo.Demo,
    *,
    round_economy: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Canonical per-round frame for downstream analytics.

    One row per round. The goal is to give every downstream analysis a
    consistent round-level "frame" (start / end ticks, winner, reason,
    bomb plant status, opening-kill context).

    Optional enrichment:

    * ``round_economy`` — pass the output of
      :func:`awpy.stats.economy.round_economy` to add per-side
      ``ct_buy_class`` / ``t_buy_class`` plus team equip values.

    Args:
        demo: A parsed :class:`awpy.demo.Demo`.
        round_economy: Optional pre-computed round economy frame.

    Returns:
        pl.DataFrame with at least: ``round_num``, ``start``,
        ``freeze_end``, ``end``, ``official_end``, ``duration_ticks``,
        ``winner``, ``reason``, ``bomb_plant``, ``bomb_site``,
        ``planted`` (bool), opening-kill context (``opening_tick``,
        ``opening_attacker_steamid``, ``opening_attacker_name``,
        ``opening_attacker_side``, ``opening_victim_steamid``,
        ``opening_victim_name``, ``opening_victim_side``,
        ``opening_weapon``). When ``round_economy`` is provided, also
        ``ct_buy_class``, ``t_buy_class``, ``ct_team_equip_value``,
        ``t_team_equip_value``. Sorted by ``round_num``.
    """
    rounds = demo.rounds
    if rounds.is_empty():
        return _empty_round_context()

    base = rounds.with_columns(
        (pl.col("end") - pl.col("start")).alias("duration_ticks"),
        pl.col("bomb_plant").is_not_null().alias("planted"),
    )

    kills = demo.kills
    if kills.is_empty():
        opener_cols = pl.DataFrame(
            schema={
                "round_num": rounds.schema["round_num"],
                "opening_tick": pl.Int64,
                "opening_attacker_steamid": pl.UInt64,
                "opening_attacker_name": pl.Utf8,
                "opening_attacker_side": pl.Utf8,
                "opening_victim_steamid": pl.UInt64,
                "opening_victim_name": pl.Utf8,
                "opening_victim_side": pl.Utf8,
                "opening_weapon": pl.Utf8,
            }
        )
    else:
        opener_cols = (
            kills.sort(["round_num", "tick", "event_id"])
            .group_by("round_num", maintain_order=True)
            .first()
            .select(
                pl.col("round_num").cast(rounds.schema["round_num"]),
                pl.col("tick").alias("opening_tick"),
                pl.col("attacker_steamid").alias("opening_attacker_steamid"),
                pl.col("attacker_name").alias("opening_attacker_name"),
                pl.col("attacker_side").alias("opening_attacker_side"),
                pl.col("victim_steamid").alias("opening_victim_steamid"),
                pl.col("victim_name").alias("opening_victim_name"),
                pl.col("victim_side").alias("opening_victim_side"),
                pl.col("weapon").alias("opening_weapon"),
            )
        )

    result = base.join(opener_cols, on="round_num", how="left")

    if round_economy is not None and not round_economy.is_empty():
        result = _attach_round_economy(result, round_economy)

    return result.sort("round_num")


def _attach_round_economy(
    rounds_df: pl.DataFrame, round_economy: pl.DataFrame
) -> pl.DataFrame:
    """Pivot per-(round, side) economy to per-round CT / T columns."""
    ct = round_economy.filter(pl.col("side") == "ct").select(
        pl.col("round_num"),
        pl.col("buy_class").alias("ct_buy_class"),
        pl.col("team_equip_value").alias("ct_team_equip_value"),
    )
    t = round_economy.filter(pl.col("side") == "t").select(
        pl.col("round_num"),
        pl.col("buy_class").alias("t_buy_class"),
        pl.col("team_equip_value").alias("t_team_equip_value"),
    )
    return (
        rounds_df.join(ct, on="round_num", how="left")
        .join(t, on="round_num", how="left")
    )


def _empty_round_context() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "round_num": pl.UInt32,
            "start": pl.Int64,
            "freeze_end": pl.Int64,
            "end": pl.Int64,
            "official_end": pl.Int64,
            "duration_ticks": pl.Int64,
            "winner": pl.Utf8,
            "reason": pl.Utf8,
            "bomb_plant": pl.Int64,
            "bomb_site": pl.Utf8,
            "planted": pl.Boolean,
            "opening_tick": pl.Int64,
            "opening_attacker_steamid": pl.UInt64,
            "opening_attacker_name": pl.Utf8,
            "opening_attacker_side": pl.Utf8,
            "opening_victim_steamid": pl.UInt64,
            "opening_victim_name": pl.Utf8,
            "opening_victim_side": pl.Utf8,
            "opening_weapon": pl.Utf8,
        }
    )


# ---------------------------------------------------------------------------
# Presence
# ---------------------------------------------------------------------------


_PRESENCE_ALWAYS_COLS: tuple[str, ...] = (
    "round_num",
    "tick",
    "steamid",
    "name",
    "side",
    "X",
    "Y",
    "Z",
    "place",
    "health",
)

_PRESENCE_OPTIONAL_COLS: tuple[str, ...] = (
    "active_weapon_name",
    "zoom_lvl",
    "pitch",
    "yaw",
)


def player_presence(
    demo: awpy.demo.Demo,
    *,
    phases_df: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Canonical per-(tick, player) presence frame.

    This is an *analytics-friendly* projection of ``demo.ticks``: a
    stable column set, an ``is_alive`` boolean derived from ``health``,
    and an optional ``phase`` column when ``phases_df`` is supplied.

    Args:
        demo: A parsed :class:`awpy.demo.Demo`.
        phases_df: Optional :func:`awpy.phases.label_round_phases` output.

    Returns:
        pl.DataFrame with: ``round_num``, ``tick``, ``steamid``, ``name``,
        ``side``, ``X``, ``Y``, ``Z``, ``place``, ``health``,
        ``is_alive``, ``phase``, plus any of ``active_weapon_name``,
        ``zoom_lvl``, ``pitch``, ``yaw`` that the parse included. Sorted
        by ``(round_num, tick, steamid)``.
    """
    ticks = demo.ticks
    if ticks.is_empty():
        return _empty_player_presence()

    available = [c for c in _PRESENCE_ALWAYS_COLS if c in ticks.columns]
    optional = [c for c in _PRESENCE_OPTIONAL_COLS if c in ticks.columns]
    projected = ticks.select(available + optional)

    # ``is_alive`` derives from health when available; default True when
    # health wasn't requested.
    if "health" in projected.columns:
        projected = projected.with_columns((pl.col("health") > 0).alias("is_alive"))
    else:
        projected = projected.with_columns(pl.lit(True, dtype=pl.Boolean).alias("is_alive"))

    projected = _attach_phase_by_tick(projected, phases_df)

    # Canonical column order with optional props at the tail.
    ordered = [*available, "is_alive", *optional, "phase"]
    ordered = [c for c in ordered if c in projected.columns]
    return projected.select(ordered).sort(["round_num", "tick", "steamid"])


def _empty_player_presence() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "round_num": pl.UInt32,
            "tick": pl.Int64,
            "steamid": pl.UInt64,
            "name": pl.Utf8,
            "side": pl.Utf8,
            "X": pl.Float64,
            "Y": pl.Float64,
            "Z": pl.Float64,
            "place": pl.Utf8,
            "health": pl.Int64,
            "is_alive": pl.Boolean,
            "phase": pl.Utf8,
        }
    )


def team_presence(
    demo: awpy.demo.Demo,
    *,
    presence: pl.DataFrame | None = None,
    phases_df: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Per-(round, tick, side, place) team occupancy roll-up.

    Counts distinct alive players on each side at each (place, tick) in
    every round. This is the seed frame for later defaults / stacks /
    site-control analytics.

    Args:
        demo: A parsed :class:`awpy.demo.Demo`.
        presence: Optional pre-computed :func:`player_presence`. When
            omitted, it's computed on the fly.
        phases_df: Optional :func:`awpy.phases.label_round_phases` output.
            Only used when ``presence`` is ``None`` (otherwise the
            passed-in presence already carries the phase it wants).

    Returns:
        pl.DataFrame with: ``round_num``, ``tick``, ``side``, ``place``,
        ``player_count``, ``phase`` (null if phase layer is absent).
        Sorted by ``(round_num, tick, side, place)``. Rows with
        ``place == null`` are dropped (no meaningful callout).
    """
    if presence is None:
        presence = player_presence(demo, phases_df=phases_df)
    if presence.is_empty():
        return pl.DataFrame(
            schema={
                "round_num": pl.UInt32,
                "tick": pl.Int64,
                "side": pl.Utf8,
                "place": pl.Utf8,
                "player_count": pl.UInt32,
                "phase": pl.Utf8,
            }
        )

    alive_present = presence.filter(
        pl.col("is_alive") & pl.col("place").is_not_null() & pl.col("side").is_not_null()
    )

    phase_agg = (
        [pl.col("phase").first().alias("phase")]
        if "phase" in alive_present.columns
        else []
    )
    aggregated = (
        alive_present.group_by(["round_num", "tick", "side", "place"])
        .agg(
            pl.col("steamid").n_unique().cast(pl.UInt32).alias("player_count"),
            *phase_agg,
        )
    )
    if "phase" not in aggregated.columns:
        aggregated = aggregated.with_columns(pl.lit(None, dtype=pl.Utf8).alias("phase"))

    return aggregated.select(
        ["round_num", "tick", "side", "place", "player_count", "phase"]
    ).sort(["round_num", "tick", "side", "place"])


# ---------------------------------------------------------------------------
# Opening duels
# ---------------------------------------------------------------------------


def opening_duels(
    demo: awpy.demo.Demo,
    *,
    phases_df: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """One row per round describing the opening duel.

    The opening duel is the first kill of the round, sorted by
    ``(tick, event_id)``.

    Args:
        demo: A parsed :class:`awpy.demo.Demo`.
        phases_df: Optional :func:`awpy.phases.label_round_phases` output.

    Returns:
        pl.DataFrame with: ``round_num``, ``tick``, ``event_id``,
        ``attacker_steamid``, ``attacker_name``, ``attacker_side``,
        ``attacker_X``, ``attacker_Y``, ``attacker_Z``, ``attacker_place``,
        ``victim_steamid``, ``victim_name``, ``victim_side``,
        ``victim_X``, ``victim_Y``, ``victim_Z``, ``victim_place``,
        ``weapon``, ``was_traded``, ``phase``. Columns that are not on
        ``demo.kills`` (e.g. if the parse omitted health) default to null.
        Sorted by ``round_num``.
    """
    kills = demo.kills
    if kills.is_empty():
        return _empty_opening_duels()

    openers = (
        kills.sort(["round_num", "tick", "event_id"])
        .group_by("round_num", maintain_order=True)
        .first()
    )

    wanted = [
        "round_num", "tick", "event_id",
        "attacker_steamid", "attacker_name", "attacker_side",
        "attacker_X", "attacker_Y", "attacker_Z", "attacker_place",
        "victim_steamid", "victim_name", "victim_side",
        "victim_X", "victim_Y", "victim_Z", "victim_place",
        "weapon", "was_traded",
    ]
    projection = []
    for col in wanted:
        if col in openers.columns:
            projection.append(pl.col(col))
        else:
            # Keep the schema stable even when an optional column is absent.
            projection.append(pl.lit(None).alias(col))
    projected = openers.select(projection)

    projected = _attach_phase_by_tick(projected, phases_df)
    return projected.select([*wanted, "phase"]).sort("round_num")


def _empty_opening_duels() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "round_num": pl.UInt32,
            "tick": pl.Int64,
            "event_id": pl.UInt32,
            "attacker_steamid": pl.UInt64,
            "attacker_name": pl.Utf8,
            "attacker_side": pl.Utf8,
            "attacker_X": pl.Float64,
            "attacker_Y": pl.Float64,
            "attacker_Z": pl.Float64,
            "attacker_place": pl.Utf8,
            "victim_steamid": pl.UInt64,
            "victim_name": pl.Utf8,
            "victim_side": pl.Utf8,
            "victim_X": pl.Float64,
            "victim_Y": pl.Float64,
            "victim_Z": pl.Float64,
            "victim_place": pl.Utf8,
            "weapon": pl.Utf8,
            "was_traded": pl.Boolean,
            "phase": pl.Utf8,
        }
    )


# ---------------------------------------------------------------------------
# Grenades
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Grenade-type helpers (shared with the smoke-setup layer below)
# ---------------------------------------------------------------------------


# Maximum distance in Source 2 units (≈ inches) between a grenade's landing
# position and the nearest player used to attribute a ``landing_place``
# callout. Beyond this threshold we'd be guessing from a player on the
# other side of the map, so we return null instead.
DEFAULT_LANDING_PLACE_MAX_DISTANCE: float = 500.0


def _grenade_type_lower_expr(col: str = "grenade_type") -> pl.Expr:
    """Null-safe lower-cased view of ``grenade_type``."""
    return pl.col(col).fill_null("").str.to_lowercase()


def _is_smoke_grenade_expr(col: str = "grenade_type") -> pl.Expr:
    """True for smoke entities in their detonated / popped state.

    demoparser2 emits two entity flavours for each thrown smoke:
    ``CSmokeGrenadeProjectile`` (the flying projectile) and
    ``CSmokeGrenade`` (the settled smoke cloud). The setup analytics
    only care about the settled state, so projectile variants are
    excluded.
    """
    lowered = _grenade_type_lower_expr(col)
    return lowered.str.contains("smoke") & ~lowered.str.contains("projectile")


def _is_molotov_or_inc_expr(col: str = "grenade_type") -> pl.Expr:
    """True for molotov / incendiary entities in the burn-start state."""
    lowered = _grenade_type_lower_expr(col)
    return (lowered.str.contains("molotov") | lowered.str.contains("incendiary")) & ~lowered.str.contains(
        "projectile"
    )


def _is_flash_expr(col: str = "grenade_type") -> pl.Expr:
    """True for flashbang entities in the detonated state."""
    lowered = _grenade_type_lower_expr(col)
    return lowered.str.contains("flash") & ~lowered.str.contains("projectile")


def _is_he_grenade_expr(col: str = "grenade_type") -> pl.Expr:
    """True for HE grenade entities in the detonated state."""
    lowered = _grenade_type_lower_expr(col)
    return lowered.str.contains("hegrenade") & ~lowered.str.contains("projectile")


def _attach_landing_place(
    grenades: pl.DataFrame,
    demo: awpy.demo.Demo,
    *,
    max_distance: float,
) -> pl.DataFrame:
    """Attach a ``landing_place`` column via nearest-player-callout lookup.

    The heuristic: at each grenade's ``end_tick`` we join ``demo.ticks``
    for positions, compute the Euclidean distance from each player to
    the grenade's end position, and label the grenade with the
    ``place`` of the closest player whose distance is within
    ``max_distance``. When no player is close enough (or ``demo.ticks``
    lacks ``place``), ``landing_place`` is null.

    This is a **heuristic**, not a nav-mesh geometric lookup. It is
    accurate when at least one player is within the same callout as the
    grenade at the end tick — which is true for most coaching-relevant
    grenades (a smoke is usually thrown into a spot someone is holding
    or approaching). It can be noisy for grenades thrown into empty map
    areas.
    """
    if grenades.is_empty():
        return grenades.with_columns(pl.lit(None, dtype=pl.Utf8).alias("landing_place"))

    ticks = demo.ticks
    if ticks.is_empty() or "place" not in ticks.columns:
        return grenades.with_columns(pl.lit(None, dtype=pl.Utf8).alias("landing_place"))

    source = ticks.select(
        pl.col("tick").alias("_land_tick"),
        pl.col("X").alias("_p_X"),
        pl.col("Y").alias("_p_Y"),
        pl.col("Z").alias("_p_Z"),
        pl.col("place").alias("_p_place"),
    )

    candidates = (
        grenades.select(["entity_id", "end_tick", "end_X", "end_Y", "end_Z"])
        .join(source, left_on="end_tick", right_on="_land_tick", how="left")
        .with_columns(
            (
                (pl.col("end_X") - pl.col("_p_X")).pow(2)
                + (pl.col("end_Y") - pl.col("_p_Y")).pow(2)
                + (pl.col("end_Z") - pl.col("_p_Z")).pow(2)
            )
            .sqrt()
            .alias("_dist")
        )
    )
    nearest = (
        candidates.filter(
            pl.col("_p_place").is_not_null() & (pl.col("_dist") <= max_distance)
        )
        .sort(["entity_id", "_dist"])
        .group_by("entity_id", maintain_order=True)
        .agg(pl.col("_p_place").first().alias("landing_place"))
    )
    return grenades.join(nearest, on="entity_id", how="left")


def grenade_events_enriched(
    demo: awpy.demo.Demo,
    *,
    phases_df: pl.DataFrame | None = None,
    presence: pl.DataFrame | None = None,
    landing_place_max_distance: float = DEFAULT_LANDING_PLACE_MAX_DISTANCE,
) -> pl.DataFrame:
    """One row per thrown grenade with throw / landing context.

    Aggregates the per-tick trajectory rows on ``demo.grenades`` down to
    one row per ``entity_id`` and enriches with:

    * thrower side / place at throw time (joined from
      :func:`player_presence` / ``demo.ticks``)
    * ``landing_place`` — callout at the grenade's final position,
      obtained from the nearest-player-place heuristic
      (see :func:`_attach_landing_place`; null when no player is within
      ``landing_place_max_distance``)
    * ``throw_*`` aliases for the ``start_*`` columns and ``landing_*``
      aliases for the ``end_*`` columns — semantically clearer names
      for coaching-facing reports
    * ``map_name`` tag from the demo header so output rows from
      multiple demos can be concatenated
    * optional ``phase``

    The ``start_*`` columns continue to mean "first trajectory sample"
    and ``end_*`` "last trajectory sample". For timed entities the last
    sample is the detonation / burn-start position; for flash / HE it is
    the detonation position. Actual timed windows live on
    ``demo.smokes`` / ``demo.infernos``.

    Args:
        demo: A parsed :class:`awpy.demo.Demo`.
        phases_df: Optional :func:`awpy.phases.label_round_phases` output.
        presence: Optional pre-computed :func:`player_presence`. If None,
            the thrower's side and place are joined directly from
            ``demo.ticks``.
        landing_place_max_distance: Maximum allowed distance (Source 2
            units) between a grenade's final position and the nearest
            player for that player's callout to be assigned as
            ``landing_place``. Beyond this threshold, ``landing_place``
            is null.

    Returns:
        pl.DataFrame with columns:
            ``entity_id``, ``map_name``, ``round_num``,
            ``thrower_steamid``, ``thrower_name``, ``thrower_side``,
            ``grenade_type``,
            ``start_tick``, ``end_tick``,
            ``start_X``, ``start_Y``, ``start_Z``,
            ``end_X``, ``end_Y``, ``end_Z``,
            ``throw_X``, ``throw_Y``, ``throw_Z``,
            ``landing_X``, ``landing_Y``, ``landing_Z``,
            ``thrower_place``, ``landing_place``, ``phase``.
        Sorted by ``(round_num, start_tick, entity_id)``.
    """
    grenades = demo.grenades
    if grenades.is_empty():
        return _empty_grenade_events_enriched()

    g_sorted = grenades.sort(["entity_id", "tick"])
    aggregated = (
        g_sorted.group_by(
            ["entity_id", "thrower_steamid", "thrower", "grenade_type", "round_num"],
            maintain_order=True,
        )
        .agg(
            pl.col("tick").min().alias("start_tick"),
            pl.col("tick").max().alias("end_tick"),
            pl.col("X").first().alias("start_X"),
            pl.col("Y").first().alias("start_Y"),
            pl.col("Z").first().alias("start_Z"),
            pl.col("X").last().alias("end_X"),
            pl.col("Y").last().alias("end_Y"),
            pl.col("Z").last().alias("end_Z"),
        )
    )

    # Thrower side / place at throw tick.
    if presence is None:
        source = demo.ticks.select(
            pl.col("round_num"),
            pl.col("tick"),
            pl.col("steamid"),
            pl.col("side").alias("_thrower_side"),
            pl.col("place").alias("_thrower_place"),
        )
    else:
        source = presence.select(
            pl.col("round_num"),
            pl.col("tick"),
            pl.col("steamid"),
            pl.col("side").alias("_thrower_side"),
            pl.col("place").alias("_thrower_place"),
        )

    enriched = aggregated.join(
        source.rename({"tick": "start_tick", "steamid": "thrower_steamid"}),
        on=["round_num", "start_tick", "thrower_steamid"],
        how="left",
    ).rename({"thrower": "thrower_name"})

    enriched = enriched.rename(
        {"_thrower_side": "thrower_side", "_thrower_place": "thrower_place"}
    )

    # Landing callout via nearest-player-place heuristic.
    enriched = _attach_landing_place(
        enriched, demo, max_distance=landing_place_max_distance
    )

    # Human-facing aliases — throw_* = start_*, landing_* = end_*.
    enriched = enriched.with_columns(
        pl.col("start_X").alias("throw_X"),
        pl.col("start_Y").alias("throw_Y"),
        pl.col("start_Z").alias("throw_Z"),
        pl.col("end_X").alias("landing_X"),
        pl.col("end_Y").alias("landing_Y"),
        pl.col("end_Z").alias("landing_Z"),
    )

    # Map tag so heatmap / cross-demo aggregation has the map name on
    # every row without a separate join.
    map_name = demo.header.get("map_name") if isinstance(demo.header, dict) else None
    enriched = enriched.with_columns(pl.lit(map_name, dtype=pl.Utf8).alias("map_name"))

    # Attach phase via start_tick.
    enriched = _attach_phase_by_tick(enriched, phases_df, tick_col="start_tick")

    return enriched.select(
        [
            "entity_id",
            "map_name",
            "round_num",
            "thrower_steamid",
            "thrower_name",
            "thrower_side",
            "grenade_type",
            "start_tick",
            "end_tick",
            "start_X",
            "start_Y",
            "start_Z",
            "end_X",
            "end_Y",
            "end_Z",
            "throw_X",
            "throw_Y",
            "throw_Z",
            "landing_X",
            "landing_Y",
            "landing_Z",
            "thrower_place",
            "landing_place",
            "phase",
        ]
    ).sort(["round_num", "start_tick", "entity_id"])


def _empty_grenade_events_enriched() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "entity_id": pl.Int64,
            "map_name": pl.Utf8,
            "round_num": pl.UInt32,
            "thrower_steamid": pl.UInt64,
            "thrower_name": pl.Utf8,
            "thrower_side": pl.Utf8,
            "grenade_type": pl.Utf8,
            "start_tick": pl.Int64,
            "end_tick": pl.Int64,
            "start_X": pl.Float64,
            "start_Y": pl.Float64,
            "start_Z": pl.Float64,
            "end_X": pl.Float64,
            "end_Y": pl.Float64,
            "end_Z": pl.Float64,
            "throw_X": pl.Float64,
            "throw_Y": pl.Float64,
            "throw_Z": pl.Float64,
            "landing_X": pl.Float64,
            "landing_Y": pl.Float64,
            "landing_Z": pl.Float64,
            "thrower_place": pl.Utf8,
            "landing_place": pl.Utf8,
            "phase": pl.Utf8,
        }
    )


# ---------------------------------------------------------------------------
# Bomb timeline
# ---------------------------------------------------------------------------


def bomb_timeline(
    demo: awpy.demo.Demo,
    *,
    phases_df: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Canonical bomb-event timeline for each round.

    Args:
        demo: A parsed :class:`awpy.demo.Demo`.
        phases_df: Optional :func:`awpy.phases.label_round_phases` output.

    Returns:
        pl.DataFrame with: ``event_id``, ``round_num``, ``tick``,
        ``event`` (drop / pickup / plant / defuse / detonate),
        ``steamid``, ``name``, ``bombsite``, ``X``, ``Y``, ``Z``,
        ``phase``. Sorted by ``(round_num, tick, event_id)``.
    """
    bomb = demo.bomb
    if bomb.is_empty():
        return pl.DataFrame(
            schema={
                "event_id": pl.UInt32,
                "round_num": pl.UInt32,
                "tick": pl.Int64,
                "event": pl.Utf8,
                "steamid": pl.UInt64,
                "name": pl.Utf8,
                "bombsite": pl.Utf8,
                "X": pl.Float64,
                "Y": pl.Float64,
                "Z": pl.Float64,
                "phase": pl.Utf8,
            }
        )

    wanted = [
        "event_id", "round_num", "tick", "event",
        "steamid", "name", "bombsite", "X", "Y", "Z",
    ]
    projection = [pl.col(c) if c in bomb.columns else pl.lit(None).alias(c) for c in wanted]
    projected = bomb.select(projection)
    projected = _attach_phase_by_tick(projected, phases_df)
    return projected.select([*wanted, "phase"]).sort(["round_num", "tick", "event_id"])


# ---------------------------------------------------------------------------
# Heatmap points
# ---------------------------------------------------------------------------


def heatmap_points(
    demo: awpy.demo.Demo,
    *,
    presence: pl.DataFrame | None = None,
    phases_df: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Per-tick per-player position points, tagged with ``map_name``.

    Filters to alive players only. The extra ``map_name`` column lets
    callers concatenate heatmap points from multiple demos and still
    know which map each point belongs to.

    Args:
        demo: A parsed :class:`awpy.demo.Demo`.
        presence: Optional pre-computed :func:`player_presence`.
        phases_df: Optional :func:`awpy.phases.label_round_phases` output.
            Only used when ``presence`` is ``None``.

    Returns:
        pl.DataFrame with: ``map_name``, ``round_num``, ``tick``,
        ``steamid``, ``name``, ``side``, ``X``, ``Y``, ``Z``, ``place``,
        ``phase``. Sorted by ``(round_num, tick, steamid)``.
    """
    if presence is None:
        presence = player_presence(demo, phases_df=phases_df)

    map_name = demo.header.get("map_name") if isinstance(demo.header, dict) else None
    empty_schema = {
        "map_name": pl.Utf8,
        "round_num": pl.UInt32,
        "tick": pl.Int64,
        "steamid": pl.UInt64,
        "name": pl.Utf8,
        "side": pl.Utf8,
        "X": pl.Float64,
        "Y": pl.Float64,
        "Z": pl.Float64,
        "place": pl.Utf8,
        "phase": pl.Utf8,
    }
    if presence.is_empty():
        return pl.DataFrame(schema=empty_schema)

    alive = presence.filter(pl.col("is_alive"))

    # Phase may or may not be on presence; fill from phases_df if caller
    # didn't pre-populate and phases are supplied.
    if "phase" not in alive.columns:
        alive = _attach_phase_by_tick(alive, phases_df)

    selected_cols = [
        col for col in (
            "round_num", "tick", "steamid", "name", "side",
            "X", "Y", "Z", "place", "phase",
        )
        if col in alive.columns
    ]
    return (
        alive.select(selected_cols)
        .with_columns(pl.lit(map_name, dtype=pl.Utf8).alias("map_name"))
        .select(["map_name", *selected_cols])
        .sort(["round_num", "tick", "steamid"])
    )


# ---------------------------------------------------------------------------
# Smoke setup analytics
# ---------------------------------------------------------------------------
#
# A "smoke setup" is a cluster of smokes thrown by the same side inside
# the same round within a short temporal window. The canonical definition
# is intentionally rule-based and deterministic so downstream tooling
# (tendency reports, scouting views, heatmap renderers) can rely on
# stable identities. See :func:`smoke_setups` for the grouping rule and
# :func:`smoke_setups` / :func:`smoke_setup_summary` for the
# ``setup_signature`` definition.

DEFAULT_SMOKE_SETUP_WINDOW_SECONDS: float = 5.0


def smoke_setups(
    demo: awpy.demo.Demo,
    *,
    enriched: pl.DataFrame | None = None,
    phases_df: pl.DataFrame | None = None,
    presence: pl.DataFrame | None = None,
    window_seconds: float = DEFAULT_SMOKE_SETUP_WINDOW_SECONDS,
) -> pl.DataFrame:
    """Group smokes in a round into deterministic setups.

    Within a ``(round_num, side)`` group, smokes are sorted by
    ``start_tick`` and a new setup starts whenever the gap to the
    previous smoke exceeds ``window_seconds * demo.tickrate`` ticks.
    This means tight timed executes cluster into one setup and stray
    late smokes get their own setup.

    ``setup_signature`` is the canonical identity string::

        "<map>|<side>|<phase>|landing=<csv-sorted-landings>"

    Two setups with the same map / side / phase and the same set of
    ``landing_place`` values get the exact same signature — which is
    what downstream tendency analysis needs. ``null`` entries in
    landing places are kept as the literal string ``"null"`` so that
    their presence is visible in the signature.

    Args:
        demo: A parsed :class:`awpy.demo.Demo`.
        enriched: Optional pre-computed :func:`grenade_events_enriched`.
        phases_df: Optional phases frame, forwarded to
            :func:`grenade_events_enriched` if ``enriched`` is None.
        presence: Optional pre-computed :func:`player_presence`,
            forwarded similarly.
        window_seconds: Maximum gap (seconds) between consecutive smokes
            in the same round+side to be considered the same setup.

    Returns:
        pl.DataFrame with columns:
            ``round_num``, ``side``, ``phase``, ``map_name``,
            ``smoke_count``, ``start_tick``, ``end_tick``,
            ``thrower_steamids``, ``source_places``, ``landing_places``,
            ``setup_signature``. Sorted by ``(round_num, side, start_tick)``.
    """
    if enriched is None:
        enriched = grenade_events_enriched(demo, phases_df=phases_df, presence=presence)

    if enriched.is_empty():
        return _empty_smoke_setups()

    smokes = enriched.filter(_is_smoke_grenade_expr())
    if smokes.is_empty():
        return _empty_smoke_setups()

    tickrate = getattr(demo, "tickrate", 64) or 64
    window_ticks = window_seconds * tickrate

    smokes_sorted = smokes.sort(["round_num", "thrower_side", "start_tick", "entity_id"])
    prev_tick = pl.col("start_tick").shift(1).over(["round_num", "thrower_side"])
    new_setup = prev_tick.is_null() | ((pl.col("start_tick") - prev_tick) > window_ticks)
    smokes_sorted = smokes_sorted.with_columns(
        new_setup.cast(pl.Int64).cum_sum().over(["round_num", "thrower_side"]).alias("_setup_id")
    )

    setups = (
        smokes_sorted.group_by(["round_num", "thrower_side", "_setup_id"])
        .agg(
            pl.col("start_tick").min().alias("start_tick"),
            pl.col("end_tick").max().alias("end_tick"),
            pl.len().cast(pl.UInt32).alias("smoke_count"),
            pl.col("thrower_steamid").unique().sort().alias("thrower_steamids"),
            pl.col("thrower_place").unique().sort().alias("source_places"),
            pl.col("landing_place").unique().sort().alias("landing_places"),
            pl.col("phase").first().alias("phase"),
            pl.col("map_name").first().alias("map_name"),
        )
        .rename({"thrower_side": "side"})
    )

    # Build a human-readable, deterministic setup_signature. Null entries
    # are rendered as the literal string "null" so their presence is
    # visible (vs. a missing entry that would quietly merge with a
    # narrower setup).
    landing_csv = (
        pl.col("landing_places")
        .list.eval(pl.element().fill_null("null"))
        .list.join(",")
    )
    setups = setups.with_columns(
        pl.format(
            "{}|{}|{}|landing={}",
            pl.col("map_name").fill_null(""),
            pl.col("side").fill_null(""),
            pl.col("phase").fill_null(""),
            landing_csv,
        ).alias("setup_signature")
    )

    return setups.drop("_setup_id").select(
        [
            "round_num",
            "side",
            "phase",
            "map_name",
            "smoke_count",
            "start_tick",
            "end_tick",
            "thrower_steamids",
            "source_places",
            "landing_places",
            "setup_signature",
        ]
    ).sort(["round_num", "side", "start_tick"])


def _empty_smoke_setups() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "round_num": pl.UInt32,
            "side": pl.Utf8,
            "phase": pl.Utf8,
            "map_name": pl.Utf8,
            "smoke_count": pl.UInt32,
            "start_tick": pl.Int64,
            "end_tick": pl.Int64,
            "thrower_steamids": pl.List(pl.UInt64),
            "source_places": pl.List(pl.Utf8),
            "landing_places": pl.List(pl.Utf8),
            "setup_signature": pl.Utf8,
        }
    )


def smoke_setup_summary(
    demo: awpy.demo.Demo,
    *,
    setups: pl.DataFrame | None = None,
    round_ctx: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Aggregate setups across the demo: show most common signatures.

    Groups setups by ``(map_name, side, phase, setup_signature)`` and
    reports usage counts. When a ``round_ctx`` (e.g. the output of
    :func:`round_context`) is supplied, each setup is joined back to
    its round winner so a round-outcome split is available.

    Args:
        demo: A parsed :class:`awpy.demo.Demo`.
        setups: Optional pre-computed :func:`smoke_setups` output.
        round_ctx: Optional :func:`round_context` output. When provided,
            the result gains ``rounds_won`` (number of the side's rounds
            that used this setup and were won) and ``rounds_played``.

    Returns:
        pl.DataFrame with columns ``map_name``, ``side``, ``phase``,
        ``setup_signature``, ``usage_count``, ``smoke_count``
        (representative from the first usage), ``source_places``,
        ``landing_places``, and — when ``round_ctx`` is given —
        ``rounds_won`` and ``rounds_played``. Sorted by
        ``usage_count`` descending.
    """
    if setups is None:
        setups = smoke_setups(demo)

    if setups.is_empty():
        return _empty_setup_summary()

    if round_ctx is not None and not round_ctx.is_empty() and "winner" in round_ctx.columns:
        with_winner = setups.join(
            round_ctx.select(["round_num", "winner"]),
            on="round_num",
            how="left",
        ).with_columns(
            (pl.col("side") == pl.col("winner")).cast(pl.Int64).alias("_side_won")
        )
    else:
        with_winner = setups.with_columns(
            pl.lit(None, dtype=pl.Int64).alias("_side_won")
        )

    grouped = with_winner.group_by(
        ["map_name", "side", "phase", "setup_signature"], maintain_order=False
    ).agg(
        pl.len().cast(pl.UInt32).alias("usage_count"),
        pl.col("smoke_count").first().alias("smoke_count"),
        pl.col("source_places").first().alias("source_places"),
        pl.col("landing_places").first().alias("landing_places"),
        pl.col("_side_won").sum().alias("rounds_won"),
    )

    grouped = grouped.with_columns(
        pl.col("usage_count").alias("rounds_played"),
    )
    if round_ctx is None:
        # Mark outcome columns as null when no round_ctx was provided
        # (``_side_won.sum()`` over nulls yields 0 which would lie about
        # wins).
        grouped = grouped.with_columns(
            pl.lit(None, dtype=pl.Int64).alias("rounds_won"),
            pl.lit(None, dtype=pl.UInt32).alias("rounds_played"),
        )

    return grouped.select(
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
            "rounds_played",
        ]
    ).sort(["usage_count", "setup_signature"], descending=[True, False])


def _empty_setup_summary() -> pl.DataFrame:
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
            "rounds_played": pl.UInt32,
        }
    )


def smoke_setup_callout_breakdown(
    demo: awpy.demo.Demo,
    *,
    enriched: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Source→landing pair frequency across all smokes in the demo.

    This is a per-smoke roll-up (not per-setup): every smoke contributes
    one ``(side, phase, thrower_place, landing_place)`` cell. Ideal for
    coaching views like "how often do CT smokes pop at A Main from
    Heaven".

    Args:
        demo: A parsed :class:`awpy.demo.Demo`.
        enriched: Optional pre-computed :func:`grenade_events_enriched`.

    Returns:
        pl.DataFrame with columns ``map_name``, ``side``, ``phase``,
        ``source_place``, ``landing_place``, ``usage_count``,
        ``distinct_throwers``. Sorted by ``usage_count`` descending.
    """
    if enriched is None:
        enriched = grenade_events_enriched(demo)

    if enriched.is_empty():
        return _empty_callout_breakdown()

    smokes = enriched.filter(_is_smoke_grenade_expr())
    if smokes.is_empty():
        return _empty_callout_breakdown()

    return (
        smokes.group_by(
            [
                "map_name",
                "thrower_side",
                "phase",
                "thrower_place",
                "landing_place",
            ]
        )
        .agg(
            pl.len().cast(pl.UInt32).alias("usage_count"),
            pl.col("thrower_steamid").n_unique().cast(pl.UInt32).alias("distinct_throwers"),
        )
        .rename(
            {
                "thrower_side": "side",
                "thrower_place": "source_place",
            }
        )
        .select(
            [
                "map_name",
                "side",
                "phase",
                "source_place",
                "landing_place",
                "usage_count",
                "distinct_throwers",
            ]
        )
        .sort(
            ["usage_count", "source_place", "landing_place"],
            descending=[True, False, False],
            nulls_last=True,
        )
    )


def _empty_callout_breakdown() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "map_name": pl.Utf8,
            "side": pl.Utf8,
            "phase": pl.Utf8,
            "source_place": pl.Utf8,
            "landing_place": pl.Utf8,
            "usage_count": pl.UInt32,
            "distinct_throwers": pl.UInt32,
        }
    )


def smoke_player_patterns(
    demo: awpy.demo.Demo,
    *,
    enriched: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Per-player smoke usage fingerprint.

    For each ``(steamid, side)`` pair we report total smoke count, the
    player's most common source / landing callouts (mode), and the
    number of distinct sources / landings they throw from. High-usage
    players with few distinct sources are "anchors" for specific
    lineups; high-usage with many distinct sources are "utility
    generalists".

    Args:
        demo: A parsed :class:`awpy.demo.Demo`.
        enriched: Optional pre-computed :func:`grenade_events_enriched`.

    Returns:
        pl.DataFrame with columns ``steamid``, ``name``, ``side``,
        ``smoke_count``, ``most_common_source``, ``most_common_landing``,
        ``distinct_sources``, ``distinct_landings``. Sorted by
        ``smoke_count`` descending.
    """
    if enriched is None:
        enriched = grenade_events_enriched(demo)

    if enriched.is_empty():
        return _empty_player_patterns()

    smokes = enriched.filter(_is_smoke_grenade_expr())
    if smokes.is_empty():
        return _empty_player_patterns()

    return (
        smokes.group_by(["thrower_steamid", "thrower_name", "thrower_side"])
        .agg(
            pl.len().cast(pl.UInt32).alias("smoke_count"),
            pl.col("thrower_place").drop_nulls().mode().first().alias("most_common_source"),
            pl.col("landing_place").drop_nulls().mode().first().alias("most_common_landing"),
            pl.col("thrower_place").drop_nulls().n_unique().cast(pl.UInt32).alias("distinct_sources"),
            pl.col("landing_place").drop_nulls().n_unique().cast(pl.UInt32).alias("distinct_landings"),
        )
        .rename(
            {
                "thrower_steamid": "steamid",
                "thrower_name": "name",
                "thrower_side": "side",
            }
        )
        .select(
            [
                "steamid",
                "name",
                "side",
                "smoke_count",
                "most_common_source",
                "most_common_landing",
                "distinct_sources",
                "distinct_landings",
            ]
        )
        .sort(["smoke_count", "steamid"], descending=[True, False])
    )


def _empty_player_patterns() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "steamid": pl.UInt64,
            "name": pl.Utf8,
            "side": pl.Utf8,
            "smoke_count": pl.UInt32,
            "most_common_source": pl.Utf8,
            "most_common_landing": pl.Utf8,
            "distinct_sources": pl.UInt32,
            "distinct_landings": pl.UInt32,
        }
    )
