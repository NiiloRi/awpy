"""Transparent, HLTV 2.1-inspired player rating — NOT the official HLTV metric.

This module provides :func:`pro_rating`, a rule-based player rating intended
to be useful for pro-level demo analysis. The structure is deliberately
modelled on what HLTV has publicly said about Rating 2.1 while being honest
that **the exact official formula is not public** and therefore this
implementation can only be an approximation.

**What is honest about this implementation.** HLTV has publicly described
the following about Rating 2.1, and those pieces are reflected here:

* Five equally-weighted subratings: kill, survival, KAST, impact, damage.
* Subratings are computed per side (CT and T).
* KAST in 2.1 no longer rewards a pure "save" in a lost round unless the
  player also contributed with a kill, assist, or traded death.
* Survival rewards traded deaths, penalises opening deaths, and penalises
  lost-round saves more than the older 2.0 metric.
* Kill rating weights opening kills and clean / un-assisted kills higher,
  and assisted kills lower.
* Impact considers multi-kill rounds, opening kills, and clutches.
* Damage rating is an ADR-based per-round damage signal, normalised per
  side. Only damage dealt to the actual opposition counts — team damage
  and self damage are filtered out before aggregation.
* At event level, the overall rating is designed to average around 1.00.

**What is NOT public, and is this module's own approximation.** Everything
below is our own transparent best-effort. None of it should be taken as the
official HLTV formula:

* The exact subrating weights inside each component.
* The precise bonus for opening kills and "perfect" kills.
* The precise survival penalty multipliers for opening deaths and lost saves.
* The exact per-side baselines that define a rating of ``1.00``.
* The clutch proxy uses "last alive on the winning side" as a definition.
  Real HLTV clutch detection likely uses finer tick-level alive tracking.

**What this rating tries to do.** Produce a transparent, reproducible,
side-aware, subrating-level rating that is directionally similar to HLTV
Rating 2.1 and easy to recalibrate later.

**What this rating does NOT claim to do.** It does not claim to reproduce
the exact official HLTV Rating 2.1 number, and comparisons against official
HLTV values require separate validation.

The calibration surface is :class:`ProRatingBaseline`, a frozen dataclass
exposing every side-aware baseline and weight used below. The defaults are
rough pro-average values; a future phase can fit these from a corpus.
"""

from dataclasses import dataclass

import polars as pl

import awpy.constants
import awpy.demo
from awpy.stats.kast import calculate_trades


@dataclass(frozen=True)
class ProRatingBaseline:
    """Calibration constants for :func:`pro_rating`.

    A rating of ``1.00`` in any subrating roughly means "a pro-average
    performance on that dimension on that side". Every field is documented;
    none of the numbers are HLTV-internal. They are starting points that can
    be recalibrated from a larger demo corpus in a future phase.
    """

    # --- Kill rating -----------------------------------------------------
    # Kills-per-round baselines used as the denominator when turning
    # weighted-kpr into a rating. Pro averages sit around 0.65-0.70.
    kpr_ct: float = 0.68
    kpr_t: float = 0.68
    # Multiplicative weights applied inside the kills numerator. Clean kills
    # (no assister, not assisted-by-self) get weight 1. Opening kills and
    # "perfect" kills (attacker ended the duel at full HP) add a bonus on
    # top of the clean weight. Assisted kills are discounted because the
    # credit is partially shared with the assister.
    opening_kill_bonus: float = 0.25
    perfect_kill_bonus: float = 0.20
    assisted_kill_discount: float = 0.5

    # --- Survival rating -------------------------------------------------
    # Won-round survival rate baselines. T-side pros survive noticeably
    # less often than CT-side pros (CT = defenders).
    survival_rate_ct: float = 0.40
    survival_rate_t: float = 0.33
    # Credit reclaimed by having a death traded. A value of 0.40 means a
    # traded death counts as 40% of a survived round.
    traded_death_credit: float = 0.40
    # Flat penalty per opening death. Opening deaths are especially costly.
    opening_death_penalty: float = 0.25
    # Penalty per lost-round save (survived, round lost, no kill / assist).
    # Stronger than in the older Rating 2.0 to match the 2.1 direction.
    lost_save_penalty: float = 0.15

    # --- KAST rating -----------------------------------------------------
    # Target round-share that contributes to KAST for an average pro.
    kast_rate_ct: float = 0.73
    kast_rate_t: float = 0.70

    # --- Impact rating ---------------------------------------------------
    # Impact is a weighted composite of (multi-kill rate, opening-kill rate,
    # clutch rate). Pro-average multi-kill rates sit slightly below 0.20;
    # opening kills are rarer (one per round across 10 players); clutches
    # are rarer still.
    multi_kill_rate_ct: float = 0.18
    multi_kill_rate_t: float = 0.20
    opening_kill_rate_ct: float = 0.10
    opening_kill_rate_t: float = 0.10
    clutch_rate: float = 0.02
    # Component weights for the impact composite. Must sum to 1 so that a
    # player who hits all three baselines gets an impact of ~1.00.
    impact_weight_multi_kill: float = 0.5
    impact_weight_opening_kill: float = 0.3
    impact_weight_clutch: float = 0.2

    # --- Damage rating ---------------------------------------------------
    # Average damage per round baselines. T-side usually gets more damage
    # because T initiates more fights.
    adr_ct: float = 75.0
    adr_t: float = 80.0


DEFAULT_PRO_RATING_BASELINE = ProRatingBaseline()


# Columns an aggregated per-(steamid, side) frame must provide before
# :func:`_compute_subratings` can turn them into subratings. Exposed so the
# unit tests can build a synthetic aggregate to exercise just the scoring
# rules without parsing a real demo.
AGGREGATE_COLUMNS: tuple[str, ...] = (
    "name",
    "steamid",
    "side",
    "n_rounds",
    "kills",
    "kills_clean",
    "kills_assisted",
    "perfect_kills",
    "opening_kills",
    "opening_deaths",
    "deaths",
    "traded_deaths",
    "assists",
    "damage",
    "survived_rounds",
    "survived_won",
    "lost_saves",
    "rounds_won",
    "multi_kill_rounds",
    "clutches",
    "kast_rounds",
)


def _build_per_round_features(demo: awpy.demo.Demo) -> pl.DataFrame:
    """Assemble a per-(round_num, steamid, side) feature frame from the demo.

    Every row represents one player's contribution inside one round on one
    side. This frame is the single source of truth the subrating formulas
    operate on; all downstream aggregation only depends on these columns.
    """
    # Spine — every (round, player, side) that shows up in the tick stream.
    spine = demo.ticks.select(["round_num", "steamid", "name", "side"]).unique()

    # Kills annotated with was_traded. ``calculate_trades`` is vectorized so
    # this stays cheap.
    kills = calculate_trades(demo)

    # Per-round attacker aggregates: total kills, assisted kills, perfect kills.
    has_attacker_health = "attacker_health" in kills.columns
    perfect_expr = (
        (pl.col("attacker_health") >= 100).cast(pl.Int64)
        if has_attacker_health
        else pl.lit(0).cast(pl.Int64)
    )
    attacker_feats = (
        kills.with_columns(
            pl.col("assister_steamid").is_not_null().cast(pl.Int64).alias("_is_assisted"),
            perfect_expr.alias("_is_perfect"),
        )
        .group_by(["attacker_steamid", "attacker_side", "round_num"])
        .agg(
            pl.len().alias("kills"),
            pl.col("_is_assisted").sum().alias("kills_assisted"),
            pl.col("_is_perfect").sum().alias("perfect_kills"),
        )
        .with_columns((pl.col("kills") - pl.col("kills_assisted")).alias("kills_clean"))
        .rename({"attacker_steamid": "steamid", "attacker_side": "side"})
    )

    # Opening kill / opening death — the first kill event in each round
    # decides both.
    opening_rows = (
        kills.sort(["round_num", "tick", "event_id"])
        .group_by("round_num", maintain_order=True)
        .first()
    )
    opening_attackers = opening_rows.select(
        pl.col("round_num"),
        pl.col("attacker_steamid").alias("steamid"),
        pl.col("attacker_side").alias("side"),
        pl.lit(1).alias("opening_kill"),
    )
    opening_victims = opening_rows.select(
        pl.col("round_num"),
        pl.col("victim_steamid").alias("steamid"),
        pl.col("victim_side").alias("side"),
        pl.lit(1).alias("opening_death"),
    )

    # Victim-side aggregates: deaths and traded deaths.
    death_feats = (
        kills.group_by(["victim_steamid", "victim_side", "round_num"])
        .agg(
            pl.len().alias("deaths"),
            pl.col("was_traded").cast(pl.Int64).sum().alias("traded_deaths"),
        )
        .rename({"victim_steamid": "steamid", "victim_side": "side"})
    )

    # Assister-side aggregates (used for KAST 2.1).
    assist_feats = (
        kills.filter(pl.col("assister_steamid").is_not_null())
        .group_by(["assister_steamid", "assister_side", "round_num"])
        .agg(pl.len().alias("assists"))
        .rename({"assister_steamid": "steamid", "assister_side": "side"})
    )

    # Damage dealt per round, clamped to victim health via dmg_health_real.
    # Self damage (attacker_steamid == victim_steamid) and team damage
    # (attacker_side == victim_side) are excluded — the damage signal must
    # reflect damage done to the actual opposition only, otherwise a
    # player who tags their own team or eats their own molotov would be
    # falsely rewarded by the damage subrating.
    damage_feats = (
        demo.damages.filter(
            pl.col("attacker_steamid").is_not_null()
            & pl.col("victim_steamid").is_not_null()
            & (pl.col("attacker_steamid") != pl.col("victim_steamid"))
            & pl.col("attacker_side").is_not_null()
            & pl.col("victim_side").is_not_null()
            & (pl.col("attacker_side") != pl.col("victim_side"))
        )
        .group_by(["attacker_steamid", "attacker_side", "round_num"])
        .agg(pl.col("dmg_health_real").sum().alias("damage"))
        .rename({"attacker_steamid": "steamid", "attacker_side": "side"})
    )

    # Round winner and per-side roster sizes (for clutch proxy).
    round_winners = demo.rounds.select(["round_num", "winner"])
    side_size = spine.group_by(["round_num", "side"]).agg(pl.len().alias("side_size"))
    side_deaths = (
        kills.group_by(["round_num", "victim_side"])
        .agg(pl.len().alias("side_deaths"))
        .rename({"victim_side": "side"})
    )

    # Join everything on (round_num, steamid, side).
    features = (
        spine.join(attacker_feats, on=["round_num", "steamid", "side"], how="left")
        .join(opening_attackers, on=["round_num", "steamid", "side"], how="left")
        .join(opening_victims, on=["round_num", "steamid", "side"], how="left")
        .join(death_feats, on=["round_num", "steamid", "side"], how="left")
        .join(assist_feats, on=["round_num", "steamid", "side"], how="left")
        .join(damage_feats, on=["round_num", "steamid", "side"], how="left")
        .join(round_winners, on="round_num", how="left")
        .join(side_size, on=["round_num", "side"], how="left")
        .join(side_deaths, on=["round_num", "side"], how="left")
    )

    # Null → 0 for numeric counters.
    zero_fill_cols = [
        "kills",
        "kills_assisted",
        "kills_clean",
        "perfect_kills",
        "opening_kill",
        "opening_death",
        "deaths",
        "traded_deaths",
        "assists",
        "damage",
        "side_deaths",
    ]
    features = features.with_columns([pl.col(c).fill_null(0) for c in zero_fill_cols])

    # Derived per-round flags.
    features = features.with_columns(
        (pl.col("deaths") == 0).cast(pl.Int64).alias("survived"),
        (pl.col("side") == pl.col("winner")).cast(pl.Int64).alias("round_won"),
        (pl.col("kills") >= 2).cast(pl.Int64).alias("multi_kill"),
    )
    return features.with_columns(
        ((pl.col("survived") == 1) & (pl.col("round_won") == 1)).cast(pl.Int64).alias("survived_won"),
        (
            (pl.col("survived") == 1)
            & (pl.col("round_won") == 0)
            & (pl.col("kills") == 0)
            & (pl.col("assists") == 0)
        )
        .cast(pl.Int64)
        .alias("lost_save"),
        # Clutch proxy: player won, survived, and every teammate on the
        # side died. The count check works even when a side was short
        # (4-stacked etc.) because ``side_size`` is measured from the
        # tick presence of that exact round.
        (
            (pl.col("round_won") == 1)
            & (pl.col("survived") == 1)
            & (pl.col("side_deaths") >= pl.col("side_size") - 1)
        )
        .cast(pl.Int64)
        .alias("clutch_proxy"),
        # KAST 2.1 contribution: kill OR assist OR traded death OR
        # (survived AND round won). A pure save in a lost round with no
        # other contribution deliberately does NOT count.
        (
            (pl.col("kills") > 0)
            | (pl.col("assists") > 0)
            | (pl.col("traded_deaths") > 0)
            | ((pl.col("survived") == 1) & (pl.col("round_won") == 1))
        )
        .cast(pl.Int64)
        .alias("kast_contribution"),
    )


def _aggregate_per_player_side(features: pl.DataFrame) -> pl.DataFrame:
    """Aggregate per-round features to one row per (steamid, name, side)."""
    return features.group_by(["steamid", "name", "side"]).agg(
        pl.col("round_num").n_unique().alias("n_rounds"),
        pl.col("kills").sum().alias("kills"),
        pl.col("kills_clean").sum().alias("kills_clean"),
        pl.col("kills_assisted").sum().alias("kills_assisted"),
        pl.col("perfect_kills").sum().alias("perfect_kills"),
        pl.col("opening_kill").sum().alias("opening_kills"),
        pl.col("opening_death").sum().alias("opening_deaths"),
        pl.col("deaths").sum().alias("deaths"),
        pl.col("traded_deaths").sum().alias("traded_deaths"),
        pl.col("assists").sum().alias("assists"),
        pl.col("damage").sum().alias("damage"),
        pl.col("survived").sum().alias("survived_rounds"),
        pl.col("survived_won").sum().alias("survived_won"),
        pl.col("lost_save").sum().alias("lost_saves"),
        pl.col("round_won").sum().alias("rounds_won"),
        pl.col("multi_kill").sum().alias("multi_kill_rounds"),
        pl.col("clutch_proxy").sum().alias("clutches"),
        pl.col("kast_contribution").sum().alias("kast_rounds"),
    )


def _compute_subratings(agg: pl.DataFrame, baseline: ProRatingBaseline) -> pl.DataFrame:
    """Turn a per-(steamid, side) aggregate into the five subratings + side composite.

    Purely a scoring function: the shape of ``agg`` must be exactly the one
    :func:`_aggregate_per_player_side` produces (see :data:`AGGREGATE_COLUMNS`).
    """

    def by_side(ct_value: float, t_value: float) -> pl.Expr:
        return pl.when(pl.col("side") == awpy.constants.CT_SIDE).then(ct_value).otherwise(t_value)

    n_rounds = pl.col("n_rounds")

    # --- Kill rating ---
    kpr_baseline = by_side(baseline.kpr_ct, baseline.kpr_t)
    weighted_kills = (
        pl.col("kills_clean")
        + baseline.opening_kill_bonus * pl.col("opening_kills")
        + baseline.perfect_kill_bonus * pl.col("perfect_kills")
        + baseline.assisted_kill_discount * pl.col("kills_assisted")
    )
    kill_rating = (weighted_kills / n_rounds) / kpr_baseline

    # --- Survival rating ---
    # adjusted_survival counts won-round survivals, adds traded-death credit,
    # subtracts opening-death and lost-save penalties, then normalises by
    # the side baseline survival rate.
    surv_baseline = by_side(baseline.survival_rate_ct, baseline.survival_rate_t)
    adjusted_survival_rate = (
        pl.col("survived_won")
        + baseline.traded_death_credit * pl.col("traded_deaths")
        - baseline.opening_death_penalty * pl.col("opening_deaths")
        - baseline.lost_save_penalty * pl.col("lost_saves")
    ) / n_rounds
    survival_rating = adjusted_survival_rate / surv_baseline

    # --- KAST rating ---
    kast_baseline = by_side(baseline.kast_rate_ct, baseline.kast_rate_t)
    kast_rating = (pl.col("kast_rounds") / n_rounds) / kast_baseline

    # --- Impact rating ---
    mk_baseline = by_side(baseline.multi_kill_rate_ct, baseline.multi_kill_rate_t)
    ok_baseline = by_side(baseline.opening_kill_rate_ct, baseline.opening_kill_rate_t)
    impact_rating = (
        baseline.impact_weight_multi_kill * ((pl.col("multi_kill_rounds") / n_rounds) / mk_baseline)
        + baseline.impact_weight_opening_kill * ((pl.col("opening_kills") / n_rounds) / ok_baseline)
        + baseline.impact_weight_clutch * ((pl.col("clutches") / n_rounds) / baseline.clutch_rate)
    )

    # --- Damage rating ---
    adr_baseline = by_side(baseline.adr_ct, baseline.adr_t)
    damage_rating = (pl.col("damage") / n_rounds) / adr_baseline

    with_subrat = agg.with_columns(
        kill_rating.alias("kill_rating"),
        survival_rating.alias("survival_rating"),
        kast_rating.alias("kast_rating"),
        impact_rating.alias("impact_rating"),
        damage_rating.alias("damage_rating"),
    )

    # Side composite: equal-weight average of the five subratings, matching
    # the publicly stated HLTV 2.1 structure.
    side_rating = (
        pl.col("kill_rating")
        + pl.col("survival_rating")
        + pl.col("kast_rating")
        + pl.col("impact_rating")
        + pl.col("damage_rating")
    ) / 5

    return with_subrat.with_columns(side_rating.alias("side_rating"))


def _pivot_to_wide(side_ratings: pl.DataFrame) -> pl.DataFrame:
    """Pivot the per-side table into the wide player-level output frame."""
    subrating_cols = [
        "kill_rating",
        "survival_rating",
        "kast_rating",
        "impact_rating",
        "damage_rating",
        "side_rating",
    ]
    side_frames: dict[str, pl.DataFrame] = {}
    for side_value, prefix in ((awpy.constants.CT_SIDE, "ct_"), (awpy.constants.T_SIDE, "t_")):
        side_df = side_ratings.filter(pl.col("side") == side_value).select(
            pl.col("name"),
            pl.col("steamid"),
            pl.col("n_rounds").alias(f"n_rounds_{prefix.rstrip('_')}"),
            *[pl.col(col).alias(f"{prefix}{col}") for col in subrating_cols],
        )
        side_frames[side_value] = side_df.rename({f"{prefix}side_rating": f"{prefix.rstrip('_')}_rating"})

    ct = side_frames[awpy.constants.CT_SIDE]
    t = side_frames[awpy.constants.T_SIDE]
    players = side_ratings.select(["name", "steamid"]).unique()

    merged = (
        players.join(ct, on=["name", "steamid"], how="left")
        .join(t, on=["name", "steamid"], how="left")
        .with_columns(
            pl.col("n_rounds_ct").fill_null(0),
            pl.col("n_rounds_t").fill_null(0),
        )
    )
    merged = merged.with_columns(
        (pl.col("n_rounds_ct") + pl.col("n_rounds_t")).alias("n_rounds"),
    )

    # Overall rating: weighted average of side ratings by rounds played on
    # each side. Players who only played one side get that side's rating.
    ct_contrib = (pl.col("ct_rating").fill_null(0) * pl.col("n_rounds_ct")).alias("_ct_contrib")
    t_contrib = (pl.col("t_rating").fill_null(0) * pl.col("n_rounds_t")).alias("_t_contrib")
    merged = merged.with_columns(ct_contrib, t_contrib)
    merged = merged.with_columns(
        pl.when(pl.col("n_rounds") > 0)
        .then((pl.col("_ct_contrib") + pl.col("_t_contrib")) / pl.col("n_rounds"))
        .otherwise(None)
        .alias("rating"),
    ).drop(["_ct_contrib", "_t_contrib"])

    ordered = [
        "name",
        "steamid",
        "n_rounds",
        "n_rounds_ct",
        "n_rounds_t",
        "rating",
        "ct_rating",
        "t_rating",
        "ct_kill_rating",
        "ct_survival_rating",
        "ct_kast_rating",
        "ct_impact_rating",
        "ct_damage_rating",
        "t_kill_rating",
        "t_survival_rating",
        "t_kast_rating",
        "t_impact_rating",
        "t_damage_rating",
    ]
    return merged.select([c for c in ordered if c in merged.columns]).sort("rating", descending=True, nulls_last=True)


def pro_rating(
    demo: awpy.demo.Demo,
    baseline: ProRatingBaseline | None = None,
) -> pl.DataFrame:
    """HLTV 2.1-inspired player rating — NOT the official HLTV 2.1 number.

    See the module-level docstring for the full rationale and a list of
    which pieces are publicly documented vs. our own approximation.

    The overall output is a wide per-player frame with ten subratings
    (five per side) plus side and overall composites. Rating ``1.00`` means
    "on par with the pro-average baselines in :class:`ProRatingBaseline`".

    Args:
        demo: A parsed :class:`awpy.demo.Demo`. Only needs the default parse;
            no extra player props are required.
        baseline: Optional :class:`ProRatingBaseline`. When ``None``, uses
            :data:`DEFAULT_PRO_RATING_BASELINE`.

    Returns:
        pl.DataFrame with columns ``name``, ``steamid``, ``n_rounds``,
        ``n_rounds_ct``, ``n_rounds_t``, ``rating``, ``ct_rating``,
        ``t_rating``, and the ten subratings
        ``{ct,t}_{kill,survival,kast,impact,damage}_rating``. Rows are
        sorted by ``rating`` descending.
    """
    if baseline is None:
        baseline = DEFAULT_PRO_RATING_BASELINE

    features = _build_per_round_features(demo)
    agg = _aggregate_per_player_side(features)
    side_ratings = _compute_subratings(agg, baseline)
    return _pivot_to_wide(side_ratings)
