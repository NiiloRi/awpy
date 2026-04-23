# ruff: noqa: FBT003
# Polars expressions use positional booleans heavily (``pl.lit(True)`` etc.);
# disabling ``FBT003`` at the file level keeps the expressions readable.
"""Team identity and opponent scouting reports.

This module sits at the top of the analytics stack. It does **not**
add new measurements; it composes existing tables (:mod:`awpy.analytics`,
:mod:`awpy.analytics.utility`, the optional :mod:`awpy.awp` AWP layer)
into structured, coaching-friendly reports.

What this module *is*
---------------------

* :func:`team_identity_summary` — a structured description of how a
  team plays each side, which phases they win value in, which utility
  patterns recur, and which players carry which role.
* :func:`opponent_scout_report` — a complementary structured frame
  oriented around **how to prepare against** a team: repeatable setups,
  punishable concentrations, and areas of genuine strength.
* Small helpers that the two composers share:
  :func:`key_players`, :func:`repeatable_setups`, :func:`report_red_flags`,
  :func:`infer_team_rosters`.

What this module is **not**
---------------------------

* Not a PDF / HTML / dashboard renderer. Output is a pure-python
  structured value (dataclasses + ``pl.DataFrame``) with a
  :meth:`TeamIdentityReport.to_dict` / :meth:`OpponentScoutReport.to_dict`
  helper for downstream serialisation.
* Not a role-inference engine. ``key_players`` entries are documented
  heuristic shortcuts, not ground-truth role labels.
* Not a win-probability model. ``rounds_won`` and ``win_rate`` on any
  summary are **outcome-linked correlation signals** (they come from
  :func:`awpy.analytics.utility.grenade_impact_events`), not causal
  effectiveness scores.

Every "red flag" is a transparent heuristic with a documented threshold
— not a classifier. A coach reviewing the output should be able to say
"this flag fired because share X exceeded Y over N events" without
opening source.
"""

from __future__ import annotations

from dataclasses import dataclass, field, is_dataclass
from typing import TYPE_CHECKING, Any, Literal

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
from awpy.analytics.utility import (
    DEFAULT_UTILITY_IMPACT_CONFIG,
    UtilityImpactConfig,
    grenade_impact_events,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    import awpy.demo


Side = Literal["t", "ct"]
Severity = Literal["low", "medium", "high"]


# ---------------------------------------------------------------------------
# Filters and structured output types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScoutingFilter:
    """Subset selector applied uniformly to every section of a report.

    Every field is optional; ``None`` means "do not filter". When
    multiple filters are set they compose with AND semantics.
    """

    map_name: str | None = None
    side: Side | None = None
    player_steamids: tuple[int, ...] | None = None
    phase: str | None = None
    # Filter on the *thrower side's* round outcome. "won" keeps rounds
    # where the thrower-side won the round, "lost" keeps the inverse.
    round_outcome: Literal["won", "lost"] | None = None
    grenade_type_kind: Literal["smoke", "flash", "molotov", "he"] | None = None


@dataclass
class KeyPlayer:
    """A heuristic shortcut pointing at a player who stands out on one axis.

    ``role`` is a descriptor (e.g. ``"primary_awper"``, ``"top_smoker"``),
    not an inferred tactical role. ``rationale`` is a short, human-
    readable explanation of why the heuristic picked this player. All
    candidates with a tied metric are resolved by the lowest ``steamid``
    to keep output deterministic.
    """

    role: str
    steamid: int
    name: str
    side: Side | None
    metric: str
    value: float
    rationale: str


@dataclass
class RepeatableSetup:
    """A smoke setup signature flagged as frequently recurring."""

    setup_signature: str
    side: str
    map_name: str | None
    usage_count: int
    share_of_side_setups: float
    rounds_won: int | None
    win_rate: float | None
    plants: int | None
    plant_rate: float | None


@dataclass
class RedFlag:
    """A transparent heuristic observation about the team's play.

    ``severity`` is a three-level bucket (``low`` / ``medium`` /
    ``high``); the cut points live on the heuristic that produced the
    flag. ``evidence`` is a small dict of the numeric values the flag
    was based on, so a coach can spot-check the call.
    """

    flag_type: str
    severity: Severity
    description: str
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass
class TSideIdentity:
    """How the team plays the T-side."""

    round_count: int
    plant_count: int
    plant_rate: float
    plants_by_site: pl.DataFrame
    site_concentration: float
    common_smoke_setups: pl.DataFrame
    top_landing_places: pl.DataFrame
    source_to_landing_top_pairs: pl.DataFrame
    post_plant_smoke_share: float
    utility_per_round: float
    opening_win_rate: float | None
    opening_duel_areas: pl.DataFrame


@dataclass
class CTSideIdentity:
    """How the team plays the CT-side."""

    round_count: int
    opening_win_rate: float | None
    opening_duel_areas: pl.DataFrame
    common_setup_places: pl.DataFrame
    defensive_utility_concentration: float
    retake_proxy_rate: float | None
    save_proxy_rate: float | None
    setup_places_top: pl.DataFrame


@dataclass
class PhaseProfile:
    """Distribution of value across the phases of a round."""

    round_count: int
    grenade_usage_by_phase: pl.DataFrame
    win_rate_by_phase: pl.DataFrame
    utility_share_by_phase: pl.DataFrame


@dataclass
class AwpProfile:
    """A minimal slice of the AWP-layer output, if it's available."""

    primary_awper: KeyPlayer | None
    per_player: pl.DataFrame


@dataclass
class TeamIdentityReport:
    """Structured identity report for one team.

    Contains per-side identity blocks, a phase profile, utility usage,
    AWP summary (if parsed), opening-duel footprint, the key-player
    shortlist, repeatable setups and automatically raised red flags.
    """

    team_label: str
    map_names: list[str]
    round_count: int
    overview: dict[str, Any]
    t_side: TSideIdentity | None
    ct_side: CTSideIdentity | None
    phase_profile: PhaseProfile
    utility: dict[str, pl.DataFrame]
    awp: AwpProfile | None
    opening_duels: pl.DataFrame
    key_players: list[KeyPlayer]
    repeatable_setups: list[RepeatableSetup]
    red_flags: list[RedFlag]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready dict (DataFrames → list[dict])."""
        return _to_serializable(self)  # type: ignore[return-value]


@dataclass
class OpponentScoutReport:
    """Preparation-oriented view of one team."""

    opponent_label: str
    map_names: list[str]
    round_count: int
    core_tendencies: dict[str, pl.DataFrame]
    punishable_patterns: dict[str, Any]
    stable_strengths: dict[str, Any]
    key_players: list[KeyPlayer]
    red_flags: list[RedFlag]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready dict (DataFrames → list[dict])."""
        return _to_serializable(self)  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Thresholds for heuristic red flags (documented)
# ---------------------------------------------------------------------------
#
# These thresholds are intentionally conservative. They are exposed as
# module-level constants so downstream tooling can import and override
# them for experiments without editing the module.

# Minimum number of plants before site-bias is even considered.
RED_FLAG_MIN_PLANTS: int = 4
# Plant-share thresholds. > LOW triggers medium, > HIGH triggers high.
RED_FLAG_ONE_SITE_LOW: float = 0.70
RED_FLAG_ONE_SITE_HIGH: float = 0.88

# Minimum usages before a repeated setup is flagged.
RED_FLAG_MIN_REPEATED_SETUP_USAGE: int = 3
RED_FLAG_REPEATED_SETUP_SHARE_LOW: float = 0.30
RED_FLAG_REPEATED_SETUP_SHARE_HIGH: float = 0.50

# AWP concentration threshold. Count-based so short demos don't misfire.
RED_FLAG_MIN_AWP_KILLS: int = 5
RED_FLAG_AWP_SHARE_LOW: float = 0.60
RED_FLAG_AWP_SHARE_HIGH: float = 0.80

# Opening-area concentration.
RED_FLAG_MIN_OPENING_DUELS: int = 5
RED_FLAG_OPENING_AREA_SHARE_LOW: float = 0.45
RED_FLAG_OPENING_AREA_SHARE_HIGH: float = 0.65

# Utility concentration.
RED_FLAG_MIN_UTILITY_EVENTS: int = 10
RED_FLAG_UTILITY_SHARE_LOW: float = 0.45
RED_FLAG_UTILITY_SHARE_HIGH: float = 0.60

# Save-heavy proxy — rounds where CT lost and >=2 alive at round-end.
RED_FLAG_MIN_CT_LOSSES: int = 4
RED_FLAG_SAVE_RATE_LOW: float = 0.40
RED_FLAG_SAVE_RATE_HIGH: float = 0.60


# ---------------------------------------------------------------------------
# Roster inference
# ---------------------------------------------------------------------------


def infer_team_rosters(
    demo: awpy.demo.Demo,
) -> tuple[frozenset[int], frozenset[int]]:
    """Return two 5-player rosters inferred from the opening half.

    Uses the first round's per-side steamid sets as the two rosters.
    This is the simplest deterministic heuristic and works for the
    great majority of standard matchmaking / pro demos. For irregular
    demos (coaches swapping mid-game, substitutions, five-round
    scrims, …) callers should pass an explicit ``roster`` to the
    report builders instead.

    Args:
        demo: A parsed :class:`awpy.demo.Demo`.

    Returns:
        A tuple ``(t_roster, ct_roster)`` as frozensets of steamids.
        Empty frozensets are returned if the demo lacks the required
        columns.
    """
    ticks = demo.ticks
    rounds = demo.rounds
    needed_tick_cols = {"round_num", "steamid", "side"}
    if ticks.is_empty() or rounds.is_empty() or not needed_tick_cols.issubset(ticks.columns):
        return frozenset(), frozenset()

    first_round = rounds.sort("round_num").row(0, named=True)["round_num"]
    first = ticks.filter(pl.col("round_num") == first_round)
    if first.is_empty():
        return frozenset(), frozenset()

    t_steamids = (
        first.filter(pl.col("side") == "t")["steamid"].unique().to_list()
    )
    ct_steamids = (
        first.filter(pl.col("side") == "ct")["steamid"].unique().to_list()
    )
    return frozenset(t_steamids), frozenset(ct_steamids)


# ---------------------------------------------------------------------------
# Filter application
# ---------------------------------------------------------------------------


def _apply_impact_filter(
    events: pl.DataFrame,
    filters: ScoutingFilter,
) -> pl.DataFrame:
    if events.is_empty():
        return events
    filtered = events
    if filters.map_name is not None and "map_name" in filtered.columns:
        filtered = filtered.filter(pl.col("map_name") == filters.map_name)
    if filters.side is not None:
        filtered = filtered.filter(pl.col("thrower_side") == filters.side)
    if filters.player_steamids:
        ids = list(filters.player_steamids)
        filtered = filtered.filter(pl.col("thrower_steamid").is_in(ids))
    if filters.phase is not None:
        filtered = filtered.filter(pl.col("phase") == filters.phase)
    if filters.round_outcome == "won":
        filtered = filtered.filter(pl.col("thrower_side_won_round") == True)  # noqa: E712
    elif filters.round_outcome == "lost":
        filtered = filtered.filter(pl.col("thrower_side_won_round") == False)  # noqa: E712
    if filters.grenade_type_kind is not None:
        kind = filters.grenade_type_kind
        expr = {
            "smoke": _is_smoke_grenade_expr(),
            "flash": _is_flash_expr(),
            "molotov": _is_molotov_or_inc_expr(),
            "he": _is_he_grenade_expr(),
        }[kind]
        filtered = filtered.filter(expr)
    return filtered


def _apply_roster_filter(
    events: pl.DataFrame,
    roster: Collection[int] | None,
    *,
    steamid_col: str = "thrower_steamid",
) -> pl.DataFrame:
    if roster is None or events.is_empty() or steamid_col not in events.columns:
        return events
    ids = list(roster)
    return events.filter(pl.col(steamid_col).is_in(ids))


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def _herfindahl(series: pl.Series) -> float:
    """Herfindahl concentration index of integer counts.

    Returns a float in ``[0, 1]``. Higher = more concentrated in one
    bucket; ~1/N = evenly spread across N buckets. Returns 0 for an
    empty or null series.
    """
    if series.is_empty():
        return 0.0
    total = float(series.sum() or 0)
    if total <= 0:
        return 0.0
    shares = [float(v) / total for v in series.to_list() if v is not None]
    return sum(s * s for s in shares)


def _top_share(series: pl.Series) -> float:
    """Return the share of the largest bucket in an integer-count series."""
    if series.is_empty():
        return 0.0
    total = float(series.sum() or 0)
    if total <= 0:
        return 0.0
    max_value = float(series.max() or 0)
    return max_value / total


def _severity(value: float, *, low: float, high: float) -> Severity | None:
    if value >= high:
        return "high"
    if value >= low:
        return "medium"
    return None


def _to_serializable(obj: object) -> object:
    """Recursive conversion: dataclass → dict, DataFrame → list[dict]."""
    if isinstance(obj, pl.DataFrame):
        return obj.to_dicts()
    if isinstance(obj, pl.Series):
        return obj.to_list()
    if is_dataclass(obj) and not isinstance(obj, type):
        return {
            f: _to_serializable(getattr(obj, f))
            for f in obj.__dataclass_fields__  # type: ignore[attr-defined]
        }
    if isinstance(obj, dict):
        return {k: _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_to_serializable(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# Shared data prep
# ---------------------------------------------------------------------------


@dataclass
class _ReportData:
    """Pre-computed frames shared between identity and scout reports."""

    demo: awpy.demo.Demo
    impact: pl.DataFrame
    round_ctx: pl.DataFrame
    opening: pl.DataFrame
    setups: pl.DataFrame
    bomb: pl.DataFrame
    presence: pl.DataFrame | None
    awp_summary: pl.DataFrame | None
    map_names: list[str]


def _prepare_report_data(
    demo: awpy.demo.Demo,
    *,
    impact_events: pl.DataFrame | None,
    round_ctx: pl.DataFrame | None,
    opening: pl.DataFrame | None,
    setups: pl.DataFrame | None,
    bomb: pl.DataFrame | None,
    phases_df: pl.DataFrame | None,
    presence: pl.DataFrame | None,
    awp_summary: pl.DataFrame | None,
    config: UtilityImpactConfig,
) -> _ReportData:
    if round_ctx is None:
        round_ctx = round_context(demo)
    if opening is None:
        opening = opening_duels(demo, phases_df=phases_df)
    if setups is None:
        enriched = grenade_events_enriched(demo, phases_df=phases_df, presence=presence)
        setups = smoke_setups(demo, enriched=enriched, phases_df=phases_df, presence=presence)
    if bomb is None:
        bomb = bomb_timeline(demo, phases_df=phases_df)
    if impact_events is None:
        impact_events = grenade_impact_events(
            demo,
            round_ctx=round_ctx,
            opening=opening,
            bomb=bomb,
            setups=setups,
            phases_df=phases_df,
            presence=presence,
            config=config,
        )

    header = demo.header if isinstance(demo.header, dict) else {}
    map_names: list[str] = []
    name_from_header = header.get("map_name")
    if isinstance(name_from_header, str):
        map_names.append(name_from_header)
    if not impact_events.is_empty() and "map_name" in impact_events.columns:
        for m in impact_events["map_name"].drop_nulls().unique().to_list():
            if isinstance(m, str) and m not in map_names:
                map_names.append(m)

    return _ReportData(
        demo=demo,
        impact=impact_events,
        round_ctx=round_ctx,
        opening=opening,
        setups=setups,
        bomb=bomb,
        presence=presence,
        awp_summary=awp_summary,
        map_names=map_names,
    )


# ---------------------------------------------------------------------------
# Per-side identity builders
# ---------------------------------------------------------------------------


def _roster_round_outcomes(
    round_ctx: pl.DataFrame,
    roster: Collection[int] | None,
    opening: pl.DataFrame,
    *,
    side: Side,
) -> pl.DataFrame:
    """Return per-round `(round_num, side_won, planted, plant_site)` slice.

    When ``roster`` is provided we only keep rounds where at least one
    member of the roster was observed on the requested side in
    ``opening_duels`` (as attacker or victim).
    """
    if round_ctx.is_empty():
        return pl.DataFrame(
            schema={
                "round_num": pl.UInt32,
                "winner": pl.Utf8,
                "planted": pl.Boolean,
                "bomb_site": pl.Utf8,
                "side_won": pl.Boolean,
            }
        )

    rounds = round_ctx.select(
        pl.col("round_num"),
        pl.col("winner"),
        pl.col("planted"),
        pl.col("bomb_site"),
        (pl.col("winner") == side).alias("side_won"),
    )

    if roster is None or opening.is_empty():
        return rounds

    ids = list(roster)
    att = opening.filter(
        (pl.col("attacker_side") == side) & pl.col("attacker_steamid").is_in(ids)
    ).select("round_num")
    vic = opening.filter(
        (pl.col("victim_side") == side) & pl.col("victim_steamid").is_in(ids)
    ).select("round_num")
    matched = pl.concat([att, vic]).unique()
    return rounds.join(matched, on="round_num", how="inner")


def _build_t_side_identity(
    data: _ReportData,
    *,
    roster: Collection[int] | None,
    filters: ScoutingFilter,
) -> TSideIdentity:
    side_filters = ScoutingFilter(
        map_name=filters.map_name,
        side="t",
        player_steamids=filters.player_steamids,
        phase=filters.phase,
        round_outcome=filters.round_outcome,
        grenade_type_kind=filters.grenade_type_kind,
    )
    side_impact = _apply_impact_filter(data.impact, side_filters)
    side_impact = _apply_roster_filter(side_impact, roster)

    t_rounds = _roster_round_outcomes(
        data.round_ctx, roster, data.opening, side="t"
    )
    round_count = t_rounds.height
    plant_rows = t_rounds.filter(pl.col("planted") == True)  # noqa: E712
    plant_count = plant_rows.height
    plant_rate = (plant_count / round_count) if round_count else 0.0

    plants_by_site = (
        plant_rows.group_by("bomb_site", maintain_order=False)
        .agg(pl.len().cast(pl.UInt32).alias("plants"))
        .sort(["plants", "bomb_site"], descending=[True, False], nulls_last=True)
    )
    site_concentration = _herfindahl(
        plants_by_site["plants"] if "plants" in plants_by_site.columns else pl.Series([])
    )

    smoke_impact = side_impact.filter(
        (pl.col("grenade_type").fill_null("").str.to_lowercase().str.contains("smoke"))
        & ~pl.col("grenade_type").fill_null("").str.to_lowercase().str.contains("projectile")
    )
    common_smoke_setups = (
        smoke_impact.filter(pl.col("setup_signature").is_not_null())
        .group_by("setup_signature", maintain_order=False)
        .agg(
            pl.len().cast(pl.UInt32).alias("usage_count"),
            pl.col("thrower_side_won_round").cast(pl.Int64).sum().alias("rounds_won"),
            pl.col("thrower_side_planted").cast(pl.Int64).sum().alias("plants"),
        )
        .sort(["usage_count", "setup_signature"], descending=[True, False])
        .head(10)
    )

    top_landing_places = (
        side_impact.filter(pl.col("landing_place").is_not_null())
        .group_by("landing_place", maintain_order=False)
        .agg(pl.len().cast(pl.UInt32).alias("usage_count"))
        .sort(["usage_count", "landing_place"], descending=[True, False])
        .head(10)
    )

    source_to_landing_top_pairs = (
        side_impact.filter(
            pl.col("thrower_place").is_not_null() & pl.col("landing_place").is_not_null()
        )
        .group_by(["thrower_place", "landing_place"], maintain_order=False)
        .agg(pl.len().cast(pl.UInt32).alias("usage_count"))
        .sort(
            ["usage_count", "thrower_place", "landing_place"],
            descending=[True, False, False],
        )
        .head(10)
    )

    post_plant_share = 0.0
    if not smoke_impact.is_empty():
        post_plant = smoke_impact.filter(pl.col("after_plant") == True).height  # noqa: E712
        post_plant_share = post_plant / smoke_impact.height

    utility_per_round = (side_impact.height / round_count) if round_count else 0.0

    # Opening wins / losses from roster's perspective
    opening_win_rate: float | None = None
    if not data.opening.is_empty():
        op = data.opening
        if roster is not None:
            ids = list(roster)
            op = op.filter(
                ((pl.col("attacker_side") == "t") & pl.col("attacker_steamid").is_in(ids))
                | ((pl.col("victim_side") == "t") & pl.col("victim_steamid").is_in(ids))
            )
        if not op.is_empty():
            wins = op.filter(pl.col("attacker_side") == "t").height
            opening_win_rate = wins / op.height

    opening_duel_areas = (
        data.opening.filter(pl.col("attacker_side") == "t")
        .group_by("attacker_place", maintain_order=False)
        .agg(pl.len().cast(pl.UInt32).alias("opening_wins"))
        .sort(
            ["opening_wins", "attacker_place"],
            descending=[True, False],
            nulls_last=True,
        )
        if not data.opening.is_empty()
        else pl.DataFrame(
            schema={"attacker_place": pl.Utf8, "opening_wins": pl.UInt32}
        )
    )

    return TSideIdentity(
        round_count=round_count,
        plant_count=plant_count,
        plant_rate=plant_rate,
        plants_by_site=plants_by_site,
        site_concentration=site_concentration,
        common_smoke_setups=common_smoke_setups,
        top_landing_places=top_landing_places,
        source_to_landing_top_pairs=source_to_landing_top_pairs,
        post_plant_smoke_share=post_plant_share,
        utility_per_round=utility_per_round,
        opening_win_rate=opening_win_rate,
        opening_duel_areas=opening_duel_areas,
    )


def _build_ct_side_identity(
    data: _ReportData,
    *,
    roster: Collection[int] | None,
    filters: ScoutingFilter,
) -> CTSideIdentity:
    side_filters = ScoutingFilter(
        map_name=filters.map_name,
        side="ct",
        player_steamids=filters.player_steamids,
        phase=filters.phase,
        round_outcome=filters.round_outcome,
        grenade_type_kind=filters.grenade_type_kind,
    )
    side_impact = _apply_impact_filter(data.impact, side_filters)
    side_impact = _apply_roster_filter(side_impact, roster)

    ct_rounds = _roster_round_outcomes(
        data.round_ctx, roster, data.opening, side="ct"
    )
    round_count = ct_rounds.height

    opening_win_rate: float | None = None
    if not data.opening.is_empty():
        op = data.opening
        if roster is not None:
            ids = list(roster)
            op = op.filter(
                ((pl.col("attacker_side") == "ct") & pl.col("attacker_steamid").is_in(ids))
                | ((pl.col("victim_side") == "ct") & pl.col("victim_steamid").is_in(ids))
            )
        if not op.is_empty():
            wins = op.filter(pl.col("attacker_side") == "ct").height
            opening_win_rate = wins / op.height

    opening_duel_areas = (
        data.opening.filter(pl.col("attacker_side") == "ct")
        .group_by("attacker_place", maintain_order=False)
        .agg(pl.len().cast(pl.UInt32).alias("opening_wins"))
        .sort(
            ["opening_wins", "attacker_place"],
            descending=[True, False],
            nulls_last=True,
        )
        if not data.opening.is_empty()
        else pl.DataFrame(
            schema={"attacker_place": pl.Utf8, "opening_wins": pl.UInt32}
        )
    )

    # "Setup place" for CT is the thrower_place — where CTs throw their
    # utility from. A stable CT identity clusters on a small set of
    # throw-spots.
    setup_places = (
        side_impact.filter(pl.col("thrower_place").is_not_null())
        .group_by("thrower_place", maintain_order=False)
        .agg(pl.len().cast(pl.UInt32).alias("usage_count"))
        .sort(["usage_count", "thrower_place"], descending=[True, False])
    )
    common_setup_places = setup_places.head(10)
    defensive_utility_concentration = _herfindahl(
        setup_places["usage_count"] if "usage_count" in setup_places.columns else pl.Series([])
    )

    # Retake / save proxies.
    retake_proxy_rate = _ct_retake_proxy_rate(ct_rounds)
    save_proxy_rate = _ct_save_proxy_rate(data, ct_rounds)

    return CTSideIdentity(
        round_count=round_count,
        opening_win_rate=opening_win_rate,
        opening_duel_areas=opening_duel_areas,
        common_setup_places=common_setup_places,
        defensive_utility_concentration=defensive_utility_concentration,
        retake_proxy_rate=retake_proxy_rate,
        save_proxy_rate=save_proxy_rate,
        setup_places_top=common_setup_places,
    )


def _ct_retake_proxy_rate(ct_rounds: pl.DataFrame) -> float | None:
    """CT rounds won after a T plant, per CT round where a plant happened.

    This is a coarse proxy for retake success. Not a causal retake
    conversion rate — a 1v0 clutch after plant counts the same as a
    full retake.
    """
    if ct_rounds.is_empty():
        return None
    planted = ct_rounds.filter(pl.col("planted") == True)  # noqa: E712
    if planted.is_empty():
        return None
    retook = planted.filter(pl.col("side_won") == True).height  # noqa: E712
    return retook / planted.height


def _ct_save_proxy_rate(
    data: _ReportData, ct_rounds: pl.DataFrame
) -> float | None:
    """Share of CT-loss rounds where >=2 CTs were alive at round end.

    Uses ``demo.ticks`` at the round's ``end`` tick. This is a proxy
    for save tendency — a CT who survives doesn't always mean "they
    saved", but in practice the two correlate strongly at pro level.
    Returns None when the required columns are unavailable or no CT
    loss rounds exist.
    """
    ticks = data.demo.ticks
    rounds = data.demo.rounds
    needed = {"round_num", "tick", "steamid", "side", "health"}
    if ticks.is_empty() or rounds.is_empty() or not needed.issubset(ticks.columns):
        return None

    ct_losses = ct_rounds.filter(pl.col("side_won") == False)  # noqa: E712
    if ct_losses.is_empty():
        return None

    # Join each CT-loss round to the tick closest to its end.
    loss_round_nums = ct_losses["round_num"].to_list()
    rounds_narrow = rounds.select(
        pl.col("round_num").cast(ticks.schema["round_num"]),
        pl.col("end").alias("_round_end"),
    ).filter(pl.col("round_num").is_in(loss_round_nums))
    ticks_ct = ticks.filter(pl.col("side") == "ct")
    ct_live_by_round: dict[int, int] = {}
    for row in rounds_narrow.iter_rows(named=True):
        rn = row["round_num"]
        end_tick = row["_round_end"]
        # Closest tick at or before round end.
        snap = (
            ticks_ct.filter(pl.col("round_num") == rn)
            .filter(pl.col("tick") <= end_tick)
            .sort("tick")
            .tail(10)  # last 10 ticks is fine — we take max tick
        )
        if snap.is_empty():
            ct_live_by_round[rn] = 0
            continue
        final_tick = snap["tick"].max()
        at_end = snap.filter(pl.col("tick") == final_tick)
        alive = at_end.filter(pl.col("health") > 0).height
        ct_live_by_round[rn] = alive

    saved = sum(1 for rn in ct_losses["round_num"].to_list() if ct_live_by_round.get(rn, 0) >= 2)
    return saved / ct_losses.height


# ---------------------------------------------------------------------------
# Phase profile
# ---------------------------------------------------------------------------


def _build_phase_profile(
    data: _ReportData,
    *,
    roster: Collection[int] | None,
    filters: ScoutingFilter,
) -> PhaseProfile:
    impact = _apply_impact_filter(data.impact, filters)
    impact = _apply_roster_filter(impact, roster)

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

    if impact.is_empty():
        grenade_usage = pl.DataFrame(
            schema={
                "phase": pl.Utf8,
                "grenade_type_kind": pl.Utf8,
                "usage_count": pl.UInt32,
                "rounds_won": pl.Int64,
            }
        )
        win_rate_by_phase = pl.DataFrame(
            schema={
                "phase": pl.Utf8,
                "usage_count": pl.UInt32,
                "rounds_won": pl.Int64,
                "win_rate": pl.Float64,
            }
        )
        utility_share = pl.DataFrame(
            schema={
                "phase": pl.Utf8,
                "usage_count": pl.UInt32,
                "share": pl.Float64,
            }
        )
    else:
        annotated = impact.with_columns(kind_expr)
        grenade_usage = (
            annotated.group_by(["phase", "grenade_type_kind"], maintain_order=False)
            .agg(
                pl.len().cast(pl.UInt32).alias("usage_count"),
                pl.col("thrower_side_won_round").cast(pl.Int64).sum().alias("rounds_won"),
            )
            .sort(["usage_count", "grenade_type_kind"], descending=[True, False])
        )
        win_rate_by_phase = (
            annotated.group_by("phase", maintain_order=False)
            .agg(
                pl.len().cast(pl.UInt32).alias("usage_count"),
                pl.col("thrower_side_won_round").cast(pl.Int64).sum().alias("rounds_won"),
            )
            .with_columns(
                (pl.col("rounds_won") / pl.col("usage_count")).alias("win_rate")
            )
            .sort(["usage_count", "phase"], descending=[True, False], nulls_last=True)
        )
        total = max(1, annotated.height)
        utility_share = (
            annotated.group_by("phase", maintain_order=False)
            .agg(pl.len().cast(pl.UInt32).alias("usage_count"))
            .with_columns((pl.col("usage_count") / total).alias("share"))
            .sort(["usage_count", "phase"], descending=[True, False], nulls_last=True)
        )

    return PhaseProfile(
        round_count=data.round_ctx.height,
        grenade_usage_by_phase=grenade_usage,
        win_rate_by_phase=win_rate_by_phase,
        utility_share_by_phase=utility_share,
    )


# ---------------------------------------------------------------------------
# Utility / AWP blocks
# ---------------------------------------------------------------------------


def _build_utility_block(
    data: _ReportData,
    *,
    roster: Collection[int] | None,
    filters: ScoutingFilter,
) -> dict[str, pl.DataFrame]:
    impact = _apply_impact_filter(data.impact, filters)
    impact = _apply_roster_filter(impact, roster)
    if impact.is_empty():
        empty = pl.DataFrame(
            schema={
                "grenade_type_kind": pl.Utf8,
                "usage_count": pl.UInt32,
                "rounds_won": pl.Int64,
                "win_rate": pl.Float64,
            }
        )
        return {
            "by_type": empty,
            "top_flashers": pl.DataFrame(
                schema={"steamid": pl.UInt64, "name": pl.Utf8, "flash_count": pl.UInt32}
            ),
            "top_smokers": pl.DataFrame(
                schema={"steamid": pl.UInt64, "name": pl.Utf8, "smoke_count": pl.UInt32}
            ),
        }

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
    annotated = impact.with_columns(kind_expr)
    by_type = (
        annotated.group_by("grenade_type_kind", maintain_order=False)
        .agg(
            pl.len().cast(pl.UInt32).alias("usage_count"),
            pl.col("thrower_side_won_round").cast(pl.Int64).sum().alias("rounds_won"),
        )
        .with_columns((pl.col("rounds_won") / pl.col("usage_count")).alias("win_rate"))
        .sort(["usage_count", "grenade_type_kind"], descending=[True, False])
    )

    smokes = annotated.filter(pl.col("grenade_type_kind") == "smoke")
    flashes = annotated.filter(pl.col("grenade_type_kind") == "flash")

    top_smokers = (
        smokes.group_by(["thrower_steamid", "thrower_name"], maintain_order=False)
        .agg(pl.len().cast(pl.UInt32).alias("smoke_count"))
        .rename({"thrower_steamid": "steamid", "thrower_name": "name"})
        .sort(["smoke_count", "steamid"], descending=[True, False])
        .head(5)
    )
    top_flashers = (
        flashes.group_by(["thrower_steamid", "thrower_name"], maintain_order=False)
        .agg(pl.len().cast(pl.UInt32).alias("flash_count"))
        .rename({"thrower_steamid": "steamid", "thrower_name": "name"})
        .sort(["flash_count", "steamid"], descending=[True, False])
        .head(5)
    )

    return {
        "by_type": by_type,
        "top_smokers": top_smokers,
        "top_flashers": top_flashers,
    }


def _build_awp_profile(
    data: _ReportData,
    roster: Collection[int] | None,
) -> AwpProfile | None:
    summary = data.awp_summary
    if summary is None or summary.is_empty():
        return None
    scoped = summary
    if roster is not None and "steamid" in scoped.columns:
        ids = list(roster)
        scoped = scoped.filter(pl.col("steamid").is_in(ids))
    if scoped.is_empty():
        return AwpProfile(primary_awper=None, per_player=summary.head(0))

    # Sum awp_kills across sides; pick the steamid with max.
    if "awp_kills" in scoped.columns:
        agg = (
            scoped.group_by(["steamid", "name"], maintain_order=False)
            .agg(pl.col("awp_kills").sum().alias("awp_kills"))
            .sort(["awp_kills", "steamid"], descending=[True, False])
        )
        top = agg.row(0, named=True)
        if (top.get("awp_kills") or 0) > 0:
            primary = KeyPlayer(
                role="primary_awper",
                steamid=int(top["steamid"]),
                name=str(top["name"]),
                side=None,
                metric="awp_kills",
                value=float(top["awp_kills"]),
                rationale=(
                    "Leads the team in AWP kills across both sides."
                ),
            )
        else:
            primary = None
    else:
        primary = None

    return AwpProfile(primary_awper=primary, per_player=scoped)


# ---------------------------------------------------------------------------
# Key players
# ---------------------------------------------------------------------------


def key_players(
    demo: awpy.demo.Demo,
    *,
    roster: Collection[int] | None = None,
    filters: ScoutingFilter = ScoutingFilter(),  # noqa: B008
    impact_events: pl.DataFrame | None = None,
    round_ctx: pl.DataFrame | None = None,
    opening: pl.DataFrame | None = None,
    setups: pl.DataFrame | None = None,
    bomb: pl.DataFrame | None = None,
    phases_df: pl.DataFrame | None = None,
    presence: pl.DataFrame | None = None,
    awp_summary: pl.DataFrame | None = None,
    config: UtilityImpactConfig = DEFAULT_UTILITY_IMPACT_CONFIG,
) -> list[KeyPlayer]:
    """Return a deterministic shortlist of role-style key players.

    The list is a collection of **heuristic shortcuts**, not inferred
    tactical roles. Every entry carries the metric that selected it.

    Current roles, when data supports them:

    * ``primary_awper`` — most ``awp_kills`` across both sides (needs
      :func:`awpy.awp.awp_player_summary`).
    * ``top_smoker`` — most thrown smokes.
    * ``top_flasher`` — most thrown flashbangs.
    * ``top_utility_impact`` — most total utility events.
    * ``top_opening_involvement`` — most opening-duel involvements
      (either attacker or victim).
    * ``setup_anchor`` — most distinct ``setup_signature`` appearances,
      among setups with ``usage_count >= 2`` — a proxy for a player
      who recurs in multiple setup lineups.
    """
    data = _prepare_report_data(
        demo,
        impact_events=impact_events,
        round_ctx=round_ctx,
        opening=opening,
        setups=setups,
        bomb=bomb,
        phases_df=phases_df,
        presence=presence,
        awp_summary=awp_summary,
        config=config,
    )
    impact = _apply_impact_filter(data.impact, filters)
    impact = _apply_roster_filter(impact, roster)

    players: list[KeyPlayer] = []

    def _add_top(
        df: pl.DataFrame,
        *,
        role: str,
        metric: str,
        rationale: str,
    ) -> None:
        if df.is_empty():
            return
        row = df.row(0, named=True)
        if (row.get(metric) or 0) <= 0:
            return
        players.append(
            KeyPlayer(
                role=role,
                steamid=int(row["steamid"]),
                name=str(row.get("name") or row.get("thrower_name") or ""),
                side=row.get("side") if isinstance(row.get("side"), str) else None,
                metric=metric,
                value=float(row[metric]),
                rationale=rationale,
            )
        )

    if not impact.is_empty():
        grouped = (
            impact.group_by(["thrower_steamid", "thrower_name"], maintain_order=False)
            .agg(pl.len().cast(pl.UInt32).alias("total"))
            .rename({"thrower_steamid": "steamid", "thrower_name": "name"})
            .sort(["total", "steamid"], descending=[True, False])
        )
        _add_top(
            grouped,
            role="top_utility_impact",
            metric="total",
            rationale="Threw the most pieces of utility in the selected scope.",
        )

        smokes = (
            impact.filter(_is_smoke_grenade_expr())
            .group_by(["thrower_steamid", "thrower_name"], maintain_order=False)
            .agg(pl.len().cast(pl.UInt32).alias("smoke_count"))
            .rename({"thrower_steamid": "steamid", "thrower_name": "name"})
            .sort(["smoke_count", "steamid"], descending=[True, False])
        )
        _add_top(
            smokes,
            role="top_smoker",
            metric="smoke_count",
            rationale="Leads the team in smoke volume.",
        )

        flashes = (
            impact.filter(_is_flash_expr())
            .group_by(["thrower_steamid", "thrower_name"], maintain_order=False)
            .agg(pl.len().cast(pl.UInt32).alias("flash_count"))
            .rename({"thrower_steamid": "steamid", "thrower_name": "name"})
            .sort(["flash_count", "steamid"], descending=[True, False])
        )
        _add_top(
            flashes,
            role="top_flasher",
            metric="flash_count",
            rationale="Primary flash-prep player — most flashes thrown.",
        )

    if not data.opening.is_empty():
        op = data.opening
        if roster is not None:
            ids = list(roster)
            op = op.filter(
                pl.col("attacker_steamid").is_in(ids)
                | pl.col("victim_steamid").is_in(ids)
            )
        attackers = op.select(
            pl.col("attacker_steamid").alias("steamid"),
            pl.col("attacker_name").alias("name"),
        )
        victims = op.select(
            pl.col("victim_steamid").alias("steamid"),
            pl.col("victim_name").alias("name"),
        )
        involvements = pl.concat([attackers, victims], how="diagonal_relaxed")
        involvement_agg = (
            involvements.filter(pl.col("steamid").is_not_null())
            .group_by(["steamid", "name"], maintain_order=False)
            .agg(pl.len().cast(pl.UInt32).alias("opening_involvements"))
            .sort(["opening_involvements", "steamid"], descending=[True, False])
        )
        _add_top(
            involvement_agg,
            role="top_opening_involvement",
            metric="opening_involvements",
            rationale="Most involved in the round's first duel.",
        )

    if not data.setups.is_empty():
        # Players who appear in setups used >=2 times.
        setup_agg = (
            data.setups.filter(pl.col("smoke_count") >= 1)
            .explode("thrower_steamids")
            .rename({"thrower_steamids": "steamid"})
            .group_by("steamid", maintain_order=False)
            .agg(
                pl.col("setup_signature").n_unique().cast(pl.UInt32).alias("distinct_setups"),
                pl.len().cast(pl.UInt32).alias("setup_appearances"),
            )
            .sort(["setup_appearances", "steamid"], descending=[True, False])
        )
        if roster is not None:
            ids = list(roster)
            setup_agg = setup_agg.filter(pl.col("steamid").is_in(ids))
        if not setup_agg.is_empty():
            top = setup_agg.row(0, named=True)
            players.append(
                KeyPlayer(
                    role="setup_anchor",
                    steamid=int(top["steamid"]),
                    name="",
                    side=None,
                    metric="setup_appearances",
                    value=float(top["setup_appearances"]),
                    rationale=(
                        "Appears in the largest number of smoke setups — "
                        "likely recurring lineup anchor."
                    ),
                )
            )

    # AWP
    awp = _build_awp_profile(data, roster)
    if awp is not None and awp.primary_awper is not None:
        players.append(awp.primary_awper)

    # Dedup by (role, steamid) keeping first
    seen: set[tuple[str, int]] = set()
    unique_players: list[KeyPlayer] = []
    for kp in players:
        key = (kp.role, kp.steamid)
        if key in seen:
            continue
        seen.add(key)
        unique_players.append(kp)

    return unique_players


# ---------------------------------------------------------------------------
# Repeatable setups
# ---------------------------------------------------------------------------


def repeatable_setups(
    demo: awpy.demo.Demo,
    *,
    side: Side | None = None,
    top_k: int = 5,
    roster: Collection[int] | None = None,
    filters: ScoutingFilter = ScoutingFilter(),  # noqa: B008
    setups: pl.DataFrame | None = None,
    round_ctx: pl.DataFrame | None = None,
    phases_df: pl.DataFrame | None = None,
    presence: pl.DataFrame | None = None,
) -> list[RepeatableSetup]:
    """Identify recurring smoke setups the opponent can prepare against.

    Returns the top-K setups by ``usage_count`` after applying any
    side / roster / filter restrictions. ``share_of_side_setups`` is
    each setup's usage over the total setups in the same scope —
    giving a concentration signal alongside the raw count.
    """
    if setups is None:
        enriched = grenade_events_enriched(demo, phases_df=phases_df, presence=presence)
        setups = smoke_setups(demo, enriched=enriched, phases_df=phases_df, presence=presence)
    if round_ctx is None:
        round_ctx = round_context(demo)

    if setups.is_empty():
        return []

    scope = setups
    if filters.map_name is not None and "map_name" in scope.columns:
        scope = scope.filter(pl.col("map_name") == filters.map_name)
    if side is not None:
        scope = scope.filter(pl.col("side") == side)
    elif filters.side is not None:
        scope = scope.filter(pl.col("side") == filters.side)
    if filters.phase is not None:
        scope = scope.filter(pl.col("phase") == filters.phase)
    if roster is not None and "thrower_steamids" in scope.columns:
        ids = list(roster)
        scope = scope.filter(
            pl.col("thrower_steamids").list.eval(pl.element().is_in(ids)).list.any()
        )

    if scope.is_empty():
        return []

    total = scope.height

    # Join round winner to compute win_rate / plant_rate.
    joined = scope
    if not round_ctx.is_empty() and "winner" in round_ctx.columns:
        rc_narrow = round_ctx.select(
            pl.col("round_num").cast(scope.schema["round_num"]),
            pl.col("winner").alias("_winner"),
            pl.col("planted").alias("_planted"),
        )
        joined = scope.join(rc_narrow, on="round_num", how="left").with_columns(
            (pl.col("side") == pl.col("_winner")).cast(pl.Int64).alias("_won"),
            (
                (pl.col("side") == "t") & pl.col("_planted").fill_null(False)
            ).cast(pl.Int64).alias("_planted_by_side"),
        )
    else:
        joined = scope.with_columns(
            pl.lit(None, dtype=pl.Int64).alias("_won"),
            pl.lit(None, dtype=pl.Int64).alias("_planted_by_side"),
        )

    grouped = (
        joined.group_by(["setup_signature", "side", "map_name"], maintain_order=False)
        .agg(
            pl.len().cast(pl.UInt32).alias("usage_count"),
            pl.col("_won").sum().alias("rounds_won"),
            pl.col("_planted_by_side").sum().alias("plants"),
        )
        .sort(["usage_count", "setup_signature"], descending=[True, False])
        .head(top_k)
    )

    items: list[RepeatableSetup] = []
    for row in grouped.iter_rows(named=True):
        usage = int(row["usage_count"])
        rounds_won = row.get("rounds_won")
        plants = row.get("plants")
        items.append(
            RepeatableSetup(
                setup_signature=row["setup_signature"],
                side=row["side"],
                map_name=row.get("map_name"),
                usage_count=usage,
                share_of_side_setups=usage / total if total else 0.0,
                rounds_won=int(rounds_won) if rounds_won is not None else None,
                win_rate=(int(rounds_won) / usage) if rounds_won is not None and usage else None,
                plants=int(plants) if plants is not None else None,
                plant_rate=(int(plants) / usage) if plants is not None and usage else None,
            )
        )
    return items


# ---------------------------------------------------------------------------
# Red flags
# ---------------------------------------------------------------------------


def report_red_flags(  # noqa: PLR0912, PLR0915
    demo: awpy.demo.Demo,
    *,
    roster: Collection[int] | None = None,
    filters: ScoutingFilter = ScoutingFilter(),  # noqa: B008
    impact_events: pl.DataFrame | None = None,
    round_ctx: pl.DataFrame | None = None,
    opening: pl.DataFrame | None = None,
    setups: pl.DataFrame | None = None,
    bomb: pl.DataFrame | None = None,
    phases_df: pl.DataFrame | None = None,
    presence: pl.DataFrame | None = None,
    awp_summary: pl.DataFrame | None = None,
    config: UtilityImpactConfig = DEFAULT_UTILITY_IMPACT_CONFIG,
) -> list[RedFlag]:
    """Raise transparent heuristic flags on the selected scope.

    Every flag below is a documented threshold. Nothing in this list
    is a tactical judgement.

    Flags raised:

    * ``one_site_bias`` — T plants cluster on a single site.
    * ``repeated_smoke_setup`` — a single ``setup_signature`` carries
      >= :data:`RED_FLAG_REPEATED_SETUP_SHARE_LOW` of the side's setups.
    * ``awp_concentration`` — one player holds the majority of AWP
      kills.
    * ``opening_area_concentration`` — a single callout carries a
      dominant share of the side's opening-duel wins.
    * ``utility_concentration`` — one player is responsible for the
      bulk of utility events.
    * ``save_heavy`` — CT save proxy rate above
      :data:`RED_FLAG_SAVE_RATE_LOW`.
    """
    data = _prepare_report_data(
        demo,
        impact_events=impact_events,
        round_ctx=round_ctx,
        opening=opening,
        setups=setups,
        bomb=bomb,
        phases_df=phases_df,
        presence=presence,
        awp_summary=awp_summary,
        config=config,
    )
    impact = _apply_impact_filter(data.impact, filters)
    impact = _apply_roster_filter(impact, roster)

    flags: list[RedFlag] = []

    # --- one_site_bias ---
    t_rounds = _roster_round_outcomes(data.round_ctx, roster, data.opening, side="t")
    plant_rows = t_rounds.filter(pl.col("planted") == True)  # noqa: E712
    if plant_rows.height >= RED_FLAG_MIN_PLANTS:
        plants_by_site = (
            plant_rows.group_by("bomb_site", maintain_order=False)
            .agg(pl.len().cast(pl.UInt32).alias("plants"))
            .sort(["plants", "bomb_site"], descending=[True, False], nulls_last=True)
        )
        share = _top_share(plants_by_site["plants"])
        sev = _severity(
            share,
            low=RED_FLAG_ONE_SITE_LOW,
            high=RED_FLAG_ONE_SITE_HIGH,
        )
        if sev is not None:
            top = plants_by_site.row(0, named=True)
            flags.append(
                RedFlag(
                    flag_type="one_site_bias",
                    severity=sev,
                    description=(
                        f"T plants cluster on {top['bomb_site']}: "
                        f"{top['plants']} of {plant_rows.height} plants "
                        f"({share:.0%})."
                    ),
                    evidence={
                        "top_site": top["bomb_site"],
                        "top_plants": int(top["plants"]),
                        "total_plants": plant_rows.height,
                        "share": share,
                    },
                )
            )

    # --- repeated_smoke_setup ---
    for setup_side in ("t", "ct"):
        side_setups = data.setups.filter(pl.col("side") == setup_side)
        if roster is not None and not side_setups.is_empty():
            ids = list(roster)
            side_setups = side_setups.filter(
                pl.col("thrower_steamids").list.eval(pl.element().is_in(ids)).list.any()
            )
        if side_setups.is_empty() or side_setups.height < RED_FLAG_MIN_REPEATED_SETUP_USAGE:
            continue
        counts = (
            side_setups.group_by("setup_signature", maintain_order=False)
            .agg(pl.len().cast(pl.UInt32).alias("usage_count"))
            .sort(["usage_count", "setup_signature"], descending=[True, False])
        )
        share = _top_share(counts["usage_count"])
        sev = _severity(
            share,
            low=RED_FLAG_REPEATED_SETUP_SHARE_LOW,
            high=RED_FLAG_REPEATED_SETUP_SHARE_HIGH,
        )
        if sev is not None:
            top = counts.row(0, named=True)
            if top["usage_count"] < RED_FLAG_MIN_REPEATED_SETUP_USAGE:
                continue
            flags.append(
                RedFlag(
                    flag_type="repeated_smoke_setup",
                    severity=sev,
                    description=(
                        f"{setup_side.upper()} setup '{top['setup_signature']}' "
                        f"used {top['usage_count']} times "
                        f"({share:.0%} of their smoke setups)."
                    ),
                    evidence={
                        "side": setup_side,
                        "setup_signature": top["setup_signature"],
                        "usage_count": int(top["usage_count"]),
                        "total_setups": side_setups.height,
                        "share": share,
                    },
                )
            )

    # --- awp_concentration ---
    if data.awp_summary is not None and not data.awp_summary.is_empty() and "awp_kills" in data.awp_summary.columns:
        scope = data.awp_summary
        if roster is not None and "steamid" in scope.columns:
            ids = list(roster)
            scope = scope.filter(pl.col("steamid").is_in(ids))
        agg = (
            scope.group_by(["steamid", "name"], maintain_order=False)
            .agg(pl.col("awp_kills").sum().alias("awp_kills"))
            .sort(["awp_kills", "steamid"], descending=[True, False])
        )
        total_kills = int(agg["awp_kills"].sum() or 0)
        if total_kills >= RED_FLAG_MIN_AWP_KILLS and not agg.is_empty():
            top = agg.row(0, named=True)
            share = float(top["awp_kills"]) / total_kills if total_kills else 0.0
            sev = _severity(
                share, low=RED_FLAG_AWP_SHARE_LOW, high=RED_FLAG_AWP_SHARE_HIGH
            )
            if sev is not None:
                flags.append(
                    RedFlag(
                        flag_type="awp_concentration",
                        severity=sev,
                        description=(
                            f"{top['name']} has {int(top['awp_kills'])}/{total_kills} "
                            f"AWP kills ({share:.0%})."
                        ),
                        evidence={
                            "steamid": int(top["steamid"]),
                            "name": str(top["name"]),
                            "kills": int(top["awp_kills"]),
                            "team_kills": total_kills,
                            "share": share,
                        },
                    )
                )

    # --- opening_area_concentration ---
    for side_opening in ("t", "ct"):
        op = data.opening
        if op.is_empty():
            break
        side_op = op.filter(pl.col("attacker_side") == side_opening)
        if roster is not None:
            ids = list(roster)
            side_op = side_op.filter(pl.col("attacker_steamid").is_in(ids))
        if side_op.height < RED_FLAG_MIN_OPENING_DUELS:
            continue
        areas = (
            side_op.group_by("attacker_place", maintain_order=False)
            .agg(pl.len().cast(pl.UInt32).alias("wins"))
            .sort(
                ["wins", "attacker_place"],
                descending=[True, False],
                nulls_last=True,
            )
        )
        share = _top_share(areas["wins"])
        sev = _severity(
            share,
            low=RED_FLAG_OPENING_AREA_SHARE_LOW,
            high=RED_FLAG_OPENING_AREA_SHARE_HIGH,
        )
        if sev is not None:
            top = areas.row(0, named=True)
            flags.append(
                RedFlag(
                    flag_type="opening_area_concentration",
                    severity=sev,
                    description=(
                        f"{side_opening.upper()} opens from {top['attacker_place']} "
                        f"in {top['wins']}/{side_op.height} openings "
                        f"({share:.0%})."
                    ),
                    evidence={
                        "side": side_opening,
                        "area": top["attacker_place"],
                        "wins": int(top["wins"]),
                        "total_openings": side_op.height,
                        "share": share,
                    },
                )
            )

    # --- utility_concentration ---
    if impact.height >= RED_FLAG_MIN_UTILITY_EVENTS:
        counts = (
            impact.group_by(["thrower_steamid", "thrower_name"], maintain_order=False)
            .agg(pl.len().cast(pl.UInt32).alias("count"))
            .sort(["count", "thrower_steamid"], descending=[True, False])
        )
        share = _top_share(counts["count"])
        sev = _severity(
            share,
            low=RED_FLAG_UTILITY_SHARE_LOW,
            high=RED_FLAG_UTILITY_SHARE_HIGH,
        )
        if sev is not None:
            top = counts.row(0, named=True)
            flags.append(
                RedFlag(
                    flag_type="utility_concentration",
                    severity=sev,
                    description=(
                        f"{top['thrower_name']} threw {top['count']}/"
                        f"{impact.height} utility pieces ({share:.0%})."
                    ),
                    evidence={
                        "steamid": int(top["thrower_steamid"]),
                        "name": str(top["thrower_name"]),
                        "count": int(top["count"]),
                        "total": impact.height,
                        "share": share,
                    },
                )
            )

    # --- save_heavy ---
    ct_rounds = _roster_round_outcomes(data.round_ctx, roster, data.opening, side="ct")
    save_rate = _ct_save_proxy_rate(data, ct_rounds)
    ct_losses = ct_rounds.filter(pl.col("side_won") == False).height  # noqa: E712
    if save_rate is not None and ct_losses >= RED_FLAG_MIN_CT_LOSSES:
        sev = _severity(
            save_rate, low=RED_FLAG_SAVE_RATE_LOW, high=RED_FLAG_SAVE_RATE_HIGH
        )
        if sev is not None:
            flags.append(
                RedFlag(
                    flag_type="save_heavy",
                    severity=sev,
                    description=(
                        f"CT save-proxy rate {save_rate:.0%} over "
                        f"{ct_losses} losses (≥2 alive at round end)."
                    ),
                    evidence={
                        "save_rate": save_rate,
                        "ct_losses": ct_losses,
                    },
                )
            )

    return flags


# ---------------------------------------------------------------------------
# Team identity summary
# ---------------------------------------------------------------------------


def team_identity_summary(
    demo: awpy.demo.Demo,
    *,
    team_label: str = "team",
    roster: Collection[int] | None = None,
    filters: ScoutingFilter = ScoutingFilter(),  # noqa: B008
    impact_events: pl.DataFrame | None = None,
    round_ctx: pl.DataFrame | None = None,
    opening: pl.DataFrame | None = None,
    setups: pl.DataFrame | None = None,
    bomb: pl.DataFrame | None = None,
    phases_df: pl.DataFrame | None = None,
    presence: pl.DataFrame | None = None,
    awp_summary: pl.DataFrame | None = None,
    config: UtilityImpactConfig = DEFAULT_UTILITY_IMPACT_CONFIG,
) -> TeamIdentityReport:
    """Compose the full :class:`TeamIdentityReport`.

    This function does **not** add any new measurements. Every column
    in the output comes from one of the already-documented analytics
    tables. The returned structure is stable and suitable for
    downstream reporters / UIs.
    """
    data = _prepare_report_data(
        demo,
        impact_events=impact_events,
        round_ctx=round_ctx,
        opening=opening,
        setups=setups,
        bomb=bomb,
        phases_df=phases_df,
        presence=presence,
        awp_summary=awp_summary,
        config=config,
    )

    t_side = _build_t_side_identity(data, roster=roster, filters=filters)
    ct_side = _build_ct_side_identity(data, roster=roster, filters=filters)
    phase_profile = _build_phase_profile(data, roster=roster, filters=filters)
    utility = _build_utility_block(data, roster=roster, filters=filters)
    awp = _build_awp_profile(data, roster)

    overview = {
        "round_count": data.round_ctx.height,
        "impact_events": data.impact.height,
        "setup_count": data.setups.height,
        "opening_count": data.opening.height,
        "map_names": list(data.map_names),
    }

    key_player_list = key_players(
        demo,
        roster=roster,
        filters=filters,
        impact_events=data.impact,
        round_ctx=data.round_ctx,
        opening=data.opening,
        setups=data.setups,
        bomb=data.bomb,
        phases_df=phases_df,
        presence=presence,
        awp_summary=data.awp_summary,
        config=config,
    )
    repeat = repeatable_setups(
        demo,
        roster=roster,
        filters=filters,
        setups=data.setups,
        round_ctx=data.round_ctx,
        phases_df=phases_df,
        presence=presence,
    )
    flags = report_red_flags(
        demo,
        roster=roster,
        filters=filters,
        impact_events=data.impact,
        round_ctx=data.round_ctx,
        opening=data.opening,
        setups=data.setups,
        bomb=data.bomb,
        phases_df=phases_df,
        presence=presence,
        awp_summary=data.awp_summary,
        config=config,
    )

    return TeamIdentityReport(
        team_label=team_label,
        map_names=data.map_names,
        round_count=data.round_ctx.height,
        overview=overview,
        t_side=t_side,
        ct_side=ct_side,
        phase_profile=phase_profile,
        utility=utility,
        awp=awp,
        opening_duels=data.opening,
        key_players=key_player_list,
        repeatable_setups=repeat,
        red_flags=flags,
    )


# ---------------------------------------------------------------------------
# Opponent scouting report
# ---------------------------------------------------------------------------


def opponent_scout_report(
    demo: awpy.demo.Demo,
    *,
    opponent_label: str = "opponent",
    roster: Collection[int] | None = None,
    filters: ScoutingFilter = ScoutingFilter(),  # noqa: B008
    impact_events: pl.DataFrame | None = None,
    round_ctx: pl.DataFrame | None = None,
    opening: pl.DataFrame | None = None,
    setups: pl.DataFrame | None = None,
    bomb: pl.DataFrame | None = None,
    phases_df: pl.DataFrame | None = None,
    presence: pl.DataFrame | None = None,
    awp_summary: pl.DataFrame | None = None,
    config: UtilityImpactConfig = DEFAULT_UTILITY_IMPACT_CONFIG,
) -> OpponentScoutReport:
    """Compose a preparation-oriented view of one team.

    The scout report reuses the same measurements as
    :func:`team_identity_summary` but regroups them around three
    coaching questions:

    * **Core tendencies** — what does the team do most often?
    * **Punishable patterns** — what repeats so predictably we can
      prepare against it?
    * **Stable strengths** — where does their play survive scouting?

    Output is an :class:`OpponentScoutReport` dataclass with three
    dict-of-frame blocks plus the shared key-player / red-flag lists.
    """
    data = _prepare_report_data(
        demo,
        impact_events=impact_events,
        round_ctx=round_ctx,
        opening=opening,
        setups=setups,
        bomb=bomb,
        phases_df=phases_df,
        presence=presence,
        awp_summary=awp_summary,
        config=config,
    )

    impact = _apply_impact_filter(data.impact, filters)
    impact = _apply_roster_filter(impact, roster)

    # --- Core tendencies -------------------------------------------------
    t_rounds = _roster_round_outcomes(data.round_ctx, roster, data.opening, side="t")
    plants_by_site = (
        t_rounds.filter(pl.col("planted") == True)  # noqa: E712
        .group_by("bomb_site", maintain_order=False)
        .agg(pl.len().cast(pl.UInt32).alias("plants"))
        .sort(["plants", "bomb_site"], descending=[True, False], nulls_last=True)
    )
    top_smoke_setups_df = (
        data.setups.group_by(["side", "setup_signature"], maintain_order=False)
        .agg(pl.len().cast(pl.UInt32).alias("usage_count"))
        .sort(
            ["usage_count", "side", "setup_signature"],
            descending=[True, False, False],
        )
        .head(10)
        if not data.setups.is_empty()
        else pl.DataFrame(
            schema={"side": pl.Utf8, "setup_signature": pl.Utf8, "usage_count": pl.UInt32}
        )
    )
    if not data.opening.is_empty():
        opening_areas = (
            data.opening.group_by(["attacker_side", "attacker_place"], maintain_order=False)
            .agg(pl.len().cast(pl.UInt32).alias("wins"))
            .sort(
                ["wins", "attacker_side", "attacker_place"],
                descending=[True, False, False],
                nulls_last=True,
            )
            .head(10)
        )
    else:
        opening_areas = pl.DataFrame(
            schema={"attacker_side": pl.Utf8, "attacker_place": pl.Utf8, "wins": pl.UInt32}
        )
    ct_utility_places = (
        impact.filter(
            (pl.col("thrower_side") == "ct") & pl.col("thrower_place").is_not_null()
        )
        .group_by("thrower_place", maintain_order=False)
        .agg(pl.len().cast(pl.UInt32).alias("count"))
        .sort(["count", "thrower_place"], descending=[True, False])
        .head(10)
    )

    core_tendencies: dict[str, pl.DataFrame] = {
        "t_plants_by_site": plants_by_site,
        "top_smoke_setups": top_smoke_setups_df,
        "opening_duel_areas": opening_areas,
        "ct_utility_throw_places": ct_utility_places,
    }

    # --- Punishable patterns ---------------------------------------------
    repeat = repeatable_setups(
        demo,
        top_k=10,
        roster=roster,
        filters=filters,
        setups=data.setups,
        round_ctx=data.round_ctx,
        phases_df=phases_df,
        presence=presence,
    )
    site_concentration = _herfindahl(plants_by_site["plants"]) if "plants" in plants_by_site.columns else 0.0
    opening_concentration_by_side: dict[str, float] = {}
    if not data.opening.is_empty():
        for side_val in ("t", "ct"):
            scope_op = data.opening.filter(pl.col("attacker_side") == side_val)
            if scope_op.is_empty():
                continue
            counts = (
                scope_op.group_by("attacker_place", maintain_order=False)
                .agg(pl.len().cast(pl.UInt32).alias("wins"))
            )
            opening_concentration_by_side[side_val] = _herfindahl(counts["wins"])
    # Low-variation setup repeats from the returned repeat list.
    repeat_share_total = sum(r.share_of_side_setups for r in repeat)

    punishable: dict[str, Any] = {
        "repeatable_setups": [_to_serializable(r) for r in repeat],
        "site_concentration": site_concentration,
        "opening_concentration_by_side": opening_concentration_by_side,
        "top_repeat_share_total": repeat_share_total,
    }

    # --- Stable strengths ------------------------------------------------
    # Setups linked to plants AND wins — conservative "this works" shortlist.
    strong_setups_df: pl.DataFrame
    if not data.setups.is_empty() and not data.round_ctx.is_empty():
        rc_narrow = data.round_ctx.select(
            pl.col("round_num").cast(data.setups.schema["round_num"]),
            pl.col("winner").alias("_winner"),
            pl.col("planted").alias("_planted"),
        )
        joined = data.setups.join(rc_narrow, on="round_num", how="left").with_columns(
            (pl.col("side") == pl.col("_winner")).cast(pl.Int64).alias("_won"),
            (
                (pl.col("side") == "t") & pl.col("_planted").fill_null(False)
            ).cast(pl.Int64).alias("_plant"),
        )
        strong_setups_df = (
            joined.group_by(["side", "setup_signature"], maintain_order=False)
            .agg(
                pl.len().cast(pl.UInt32).alias("usage_count"),
                pl.col("_won").sum().alias("rounds_won"),
                pl.col("_plant").sum().alias("plants"),
            )
            .with_columns(
                (pl.col("rounds_won") / pl.col("usage_count")).alias("win_rate"),
                (pl.col("plants") / pl.col("usage_count")).alias("plant_rate"),
            )
            .filter((pl.col("usage_count") >= 2) & (pl.col("win_rate") >= 0.5))
            .sort(
                ["usage_count", "win_rate", "setup_signature"],
                descending=[True, True, False],
            )
            .head(10)
        )
    else:
        strong_setups_df = pl.DataFrame(
            schema={
                "side": pl.Utf8,
                "setup_signature": pl.Utf8,
                "usage_count": pl.UInt32,
                "rounds_won": pl.Int64,
                "plants": pl.Int64,
                "win_rate": pl.Float64,
                "plant_rate": pl.Float64,
            }
        )
    awp_profile = _build_awp_profile(data, roster)
    strong_players: list[dict[str, Any]] = []
    if awp_profile is not None and awp_profile.primary_awper is not None:
        strong_players.append(_to_serializable(awp_profile.primary_awper))

    stable: dict[str, Any] = {
        "strong_setups": strong_setups_df,
        "strong_players": strong_players,
    }

    players = key_players(
        demo,
        roster=roster,
        filters=filters,
        impact_events=data.impact,
        round_ctx=data.round_ctx,
        opening=data.opening,
        setups=data.setups,
        bomb=data.bomb,
        phases_df=phases_df,
        presence=presence,
        awp_summary=data.awp_summary,
        config=config,
    )
    flags = report_red_flags(
        demo,
        roster=roster,
        filters=filters,
        impact_events=data.impact,
        round_ctx=data.round_ctx,
        opening=data.opening,
        setups=data.setups,
        bomb=data.bomb,
        phases_df=phases_df,
        presence=presence,
        awp_summary=data.awp_summary,
        config=config,
    )

    return OpponentScoutReport(
        opponent_label=opponent_label,
        map_names=data.map_names,
        round_count=data.round_ctx.height,
        core_tendencies=core_tendencies,
        punishable_patterns=punishable,
        stable_strengths=stable,
        key_players=players,
        red_flags=flags,
    )


# ---------------------------------------------------------------------------
# Lightweight re-exports
# ---------------------------------------------------------------------------


__all__: Sequence[str] = (
    "RED_FLAG_AWP_SHARE_HIGH",
    "RED_FLAG_AWP_SHARE_LOW",
    "RED_FLAG_MIN_AWP_KILLS",
    "RED_FLAG_MIN_CT_LOSSES",
    "RED_FLAG_MIN_OPENING_DUELS",
    "RED_FLAG_MIN_PLANTS",
    "RED_FLAG_MIN_REPEATED_SETUP_USAGE",
    "RED_FLAG_MIN_UTILITY_EVENTS",
    "RED_FLAG_ONE_SITE_HIGH",
    "RED_FLAG_ONE_SITE_LOW",
    "RED_FLAG_OPENING_AREA_SHARE_HIGH",
    "RED_FLAG_OPENING_AREA_SHARE_LOW",
    "RED_FLAG_REPEATED_SETUP_SHARE_HIGH",
    "RED_FLAG_REPEATED_SETUP_SHARE_LOW",
    "RED_FLAG_SAVE_RATE_HIGH",
    "RED_FLAG_SAVE_RATE_LOW",
    "RED_FLAG_UTILITY_SHARE_HIGH",
    "RED_FLAG_UTILITY_SHARE_LOW",
    "AwpProfile",
    "CTSideIdentity",
    "KeyPlayer",
    "OpponentScoutReport",
    "PhaseProfile",
    "RedFlag",
    "RepeatableSetup",
    "ScoutingFilter",
    "TSideIdentity",
    "TeamIdentityReport",
    "infer_team_rosters",
    "key_players",
    "opponent_scout_report",
    "repeatable_setups",
    "report_red_flags",
    "team_identity_summary",
)
