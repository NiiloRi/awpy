"""Unit tests for :mod:`awpy.stats.pro_rating`.

These tests intentionally mix three layers:

* Direct scoring tests against :func:`_compute_subratings` with synthetic
  aggregates — fast and independent of any demo file.
* Feature-construction tests against :func:`_build_per_round_features`
  using a narrow fake demo — required to prove the KAST 2.1 / survival
  rules are actually wired up, not just that the math would be right.
* An end-to-end integration test against the MM demo fixture.
"""

import importlib
import math

import polars as pl
import pytest  # noqa: F401 (registers fixtures via import side effects)

import awpy.demo
import awpy.parsers.utils
import awpy.stats

# ``awpy.stats`` re-exports ``pro_rating`` as a callable — that attribute
# shadows the submodule at the same name. Load the submodule explicitly so
# tests can reach ``ProRatingBaseline``, helper privates, etc.
pr = importlib.import_module("awpy.stats.pro_rating")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _agg_row(  # noqa: PLR0913 — a per-column wide helper by design.
    *,
    steamid: int,
    name: str,
    side: str,
    n_rounds: int,
    kills: int = 0,
    kills_clean: int | None = None,
    kills_assisted: int = 0,
    perfect_kills: int = 0,
    opening_kills: int = 0,
    opening_deaths: int = 0,
    deaths: int = 0,
    traded_deaths: int = 0,
    assists: int = 0,
    damage: int = 0,
    survived_rounds: int = 0,
    survived_won: int = 0,
    lost_saves: int = 0,
    rounds_won: int = 0,
    multi_kill_rounds: int = 0,
    clutches: int = 0,
    kast_rounds: int = 0,
) -> dict:
    """Build a single aggregate row with sane defaults."""
    if kills_clean is None:
        kills_clean = kills - kills_assisted
    return {
        "steamid": steamid,
        "name": name,
        "side": side,
        "n_rounds": n_rounds,
        "kills": kills,
        "kills_clean": kills_clean,
        "kills_assisted": kills_assisted,
        "perfect_kills": perfect_kills,
        "opening_kills": opening_kills,
        "opening_deaths": opening_deaths,
        "deaths": deaths,
        "traded_deaths": traded_deaths,
        "assists": assists,
        "damage": damage,
        "survived_rounds": survived_rounds,
        "survived_won": survived_won,
        "lost_saves": lost_saves,
        "rounds_won": rounds_won,
        "multi_kill_rounds": multi_kill_rounds,
        "clutches": clutches,
        "kast_rounds": kast_rounds,
    }


def _agg(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(rows)


# ---------------------------------------------------------------------------
# Scoring formula tests
# ---------------------------------------------------------------------------


class TestSubratingFormulas:
    """Direct tests on :func:`_compute_subratings` — no demo involved."""

    def test_baseline_pro_is_approximately_1(self):
        """A player hitting every side-CT baseline scores ~1.0 on every subrating."""
        baseline = pr.DEFAULT_PRO_RATING_BASELINE
        rounds = 100
        row = _agg_row(
            steamid=1,
            name="baseline_pro",
            side="ct",
            n_rounds=rounds,
            kills=round(baseline.kpr_ct * rounds),
            kills_clean=round(baseline.kpr_ct * rounds),
            kills_assisted=0,
            perfect_kills=0,
            opening_kills=round(baseline.opening_kill_rate_ct * rounds),
            opening_deaths=0,
            deaths=0,
            traded_deaths=0,
            assists=0,
            damage=round(baseline.adr_ct * rounds),
            survived_rounds=round(baseline.survival_rate_ct * rounds),
            survived_won=round(baseline.survival_rate_ct * rounds),
            lost_saves=0,
            rounds_won=0,
            multi_kill_rounds=round(baseline.multi_kill_rate_ct * rounds),
            clutches=round(baseline.clutch_rate * rounds),
            kast_rounds=round(baseline.kast_rate_ct * rounds),
        )
        out = pr._compute_subratings(_agg([row]), baseline)
        # Kill rating — opening bonus tilts it slightly above 1, which is OK:
        # opening kills ARE good and a baseline player getting an average
        # share of them should be slightly rewarded. We just check it's
        # close to 1.
        subs = out.row(0, named=True)
        assert math.isclose(subs["damage_rating"], 1.0, abs_tol=0.02)
        assert math.isclose(subs["kast_rating"], 1.0, abs_tol=0.02)
        assert math.isclose(subs["impact_rating"], 1.0, abs_tol=0.05)
        # survived_won == baseline & no penalties → baseline-ratio ≈ 1
        assert math.isclose(subs["survival_rating"], 1.0, abs_tol=0.05)
        assert subs["kill_rating"] >= 1.0  # clean kills + some opening bonus
        assert math.isclose(subs["side_rating"], sum(
            subs[c] for c in (
                "kill_rating",
                "survival_rating",
                "kast_rating",
                "impact_rating",
                "damage_rating",
            )
        ) / 5)

    def test_opener_boosts_kill_and_impact(self):
        """Two players with equal KPR, but one of them is the opener — that one wins."""
        baseline = pr.DEFAULT_PRO_RATING_BASELINE
        rounds = 20
        opener = _agg_row(
            steamid=1, name="opener", side="ct", n_rounds=rounds,
            kills=14, kills_clean=14, opening_kills=8,
            damage=1500, kast_rounds=14,
        )
        slow = _agg_row(
            steamid=2, name="slow", side="ct", n_rounds=rounds,
            kills=14, kills_clean=14, opening_kills=0,
            damage=1500, kast_rounds=14,
        )
        out = pr._compute_subratings(_agg([opener, slow]), baseline)
        opener_row = out.filter(pl.col("name") == "opener").row(0, named=True)
        slow_row = out.filter(pl.col("name") == "slow").row(0, named=True)
        assert opener_row["kill_rating"] > slow_row["kill_rating"]
        assert opener_row["impact_rating"] > slow_row["impact_rating"]

    def test_multikill_boosts_impact(self):
        """More multi-kill rounds → higher impact, all else equal."""
        baseline = pr.DEFAULT_PRO_RATING_BASELINE
        rounds = 20
        frag_master = _agg_row(
            steamid=1, name="frag", side="ct", n_rounds=rounds,
            kills=14, kills_clean=14, multi_kill_rounds=7,
            damage=1500, kast_rounds=14,
        )
        steady = _agg_row(
            steamid=2, name="steady", side="ct", n_rounds=rounds,
            kills=14, kills_clean=14, multi_kill_rounds=1,
            damage=1500, kast_rounds=14,
        )
        out = pr._compute_subratings(_agg([frag_master, steady]), baseline)
        frag_row = out.filter(pl.col("name") == "frag").row(0, named=True)
        steady_row = out.filter(pl.col("name") == "steady").row(0, named=True)
        assert frag_row["impact_rating"] > steady_row["impact_rating"]

    def test_survival_penalises_lost_save_more_than_won_survival(self):
        """Two players, same survival rate — one won-survives, the other lost-saves."""
        baseline = pr.DEFAULT_PRO_RATING_BASELINE
        rounds = 20
        won_surv = _agg_row(
            steamid=1, name="won", side="ct", n_rounds=rounds,
            survived_rounds=10, survived_won=10, lost_saves=0,
            kast_rounds=10,  # survived-won counts for KAST
        )
        save_kid = _agg_row(
            steamid=2, name="save", side="ct", n_rounds=rounds,
            survived_rounds=10, survived_won=0, lost_saves=10,
            kast_rounds=0,  # lost save without contribution → no KAST
        )
        out = pr._compute_subratings(_agg([won_surv, save_kid]), baseline)
        won_row = out.filter(pl.col("name") == "won").row(0, named=True)
        save_row = out.filter(pl.col("name") == "save").row(0, named=True)
        assert won_row["survival_rating"] > save_row["survival_rating"]
        assert won_row["kast_rating"] > save_row["kast_rating"]

    def test_assisted_kills_count_less_than_clean_kills(self):
        """Assisted kills are discounted by ``assisted_kill_discount``."""
        baseline = pr.DEFAULT_PRO_RATING_BASELINE
        rounds = 20
        clean = _agg_row(
            steamid=1, name="clean", side="ct", n_rounds=rounds,
            kills=10, kills_clean=10, kills_assisted=0,
        )
        assisted = _agg_row(
            steamid=2, name="assisted", side="ct", n_rounds=rounds,
            kills=10, kills_clean=0, kills_assisted=10,
        )
        out = pr._compute_subratings(_agg([clean, assisted]), baseline)
        clean_r = out.filter(pl.col("name") == "clean").row(0, named=True)
        assisted_r = out.filter(pl.col("name") == "assisted").row(0, named=True)
        assert clean_r["kill_rating"] > assisted_r["kill_rating"]

    def test_opening_deaths_penalise_survival(self):
        """Opening deaths hit survival harder than normal deaths."""
        baseline = pr.DEFAULT_PRO_RATING_BASELINE
        rounds = 20
        normal_death = _agg_row(
            steamid=1, name="normal", side="ct", n_rounds=rounds,
            deaths=10, opening_deaths=0, survived_rounds=10, survived_won=5, lost_saves=0,
        )
        opener_victim = _agg_row(
            steamid=2, name="victim", side="ct", n_rounds=rounds,
            deaths=10, opening_deaths=10, survived_rounds=10, survived_won=5, lost_saves=0,
        )
        out = pr._compute_subratings(_agg([normal_death, opener_victim]), baseline)
        normal_r = out.filter(pl.col("name") == "normal").row(0, named=True)
        victim_r = out.filter(pl.col("name") == "victim").row(0, named=True)
        assert normal_r["survival_rating"] > victim_r["survival_rating"]

    def test_traded_death_credit_softens_survival_penalty(self):
        """A traded death should be less punishing than an untraded death."""
        baseline = pr.DEFAULT_PRO_RATING_BASELINE
        rounds = 20
        untraded = _agg_row(
            steamid=1, name="untraded", side="ct", n_rounds=rounds,
            deaths=10, traded_deaths=0, survived_rounds=10, survived_won=5,
        )
        traded = _agg_row(
            steamid=2, name="traded", side="ct", n_rounds=rounds,
            deaths=10, traded_deaths=10, survived_rounds=10, survived_won=5,
        )
        out = pr._compute_subratings(_agg([untraded, traded]), baseline)
        untraded_r = out.filter(pl.col("name") == "untraded").row(0, named=True)
        traded_r = out.filter(pl.col("name") == "traded").row(0, named=True)
        assert traded_r["survival_rating"] > untraded_r["survival_rating"]

    def test_side_composite_is_mean_of_five_subratings(self):
        """HLTV 2.1 says all five subratings weigh equally — verify the mean."""
        baseline = pr.DEFAULT_PRO_RATING_BASELINE
        row = _agg_row(
            steamid=1, name="p", side="ct", n_rounds=20,
            kills=12, kills_clean=10, kills_assisted=2,
            opening_kills=3, perfect_kills=1,
            deaths=9, traded_deaths=2, opening_deaths=2,
            assists=1, damage=1600,
            survived_rounds=11, survived_won=7, lost_saves=2, rounds_won=12,
            multi_kill_rounds=4, clutches=1, kast_rounds=14,
        )
        out = pr._compute_subratings(_agg([row]), baseline)
        r = out.row(0, named=True)
        expected = (
            r["kill_rating"] + r["survival_rating"] + r["kast_rating"]
            + r["impact_rating"] + r["damage_rating"]
        ) / 5
        assert math.isclose(r["side_rating"], expected, rel_tol=1e-9)


# ---------------------------------------------------------------------------
# Feature-construction tests (KAST 2.1 rule wiring)
# ---------------------------------------------------------------------------


class _FakeDemo:
    """Narrow fake exposing just what ``_build_per_round_features`` reads.

    We also implement what :func:`calculate_trades` touches — ``tickrate``
    and ``.kills`` — so we can route through the real trade logic.
    """

    def __init__(
        self,
        *,
        ticks: pl.DataFrame,
        kills: pl.DataFrame,
        damages: pl.DataFrame,
        rounds: pl.DataFrame,
        tickrate: int = 64,
    ) -> None:
        self.ticks = ticks
        self.kills = kills
        self.damages = damages
        self.rounds = rounds
        self.tickrate = tickrate


def _build_fake_demo_one_round_ct_wins() -> _FakeDemo:
    """One-round fake: CT wins, one kill (A(ct) kills D(t))."""
    # Roster: A,B,C on CT; D,E on T.
    ticks = pl.DataFrame(
        [
            {"round_num": 1, "tick": 200, "steamid": 1, "name": "A", "side": "ct"},
            {"round_num": 1, "tick": 200, "steamid": 2, "name": "B", "side": "ct"},
            {"round_num": 1, "tick": 200, "steamid": 3, "name": "C", "side": "ct"},
            {"round_num": 1, "tick": 200, "steamid": 4, "name": "D", "side": "t"},
            {"round_num": 1, "tick": 200, "steamid": 5, "name": "E", "side": "t"},
        ]
    )
    kills = awpy.parsers.utils.assign_event_id(
        pl.DataFrame(
            [
                {
                    "round_num": 1,
                    "tick": 150,
                    "attacker_steamid": 1,
                    "attacker_name": "A",
                    "attacker_side": "ct",
                    "victim_steamid": 4,
                    "victim_name": "D",
                    "victim_side": "t",
                    "assister_steamid": None,
                    "assister_name": None,
                    "assister_side": None,
                }
            ],
            schema={
                "round_num": pl.Int64,
                "tick": pl.Int64,
                "attacker_steamid": pl.Int64,
                "attacker_name": pl.Utf8,
                "attacker_side": pl.Utf8,
                "victim_steamid": pl.Int64,
                "victim_name": pl.Utf8,
                "victim_side": pl.Utf8,
                "assister_steamid": pl.Int64,
                "assister_name": pl.Utf8,
                "assister_side": pl.Utf8,
            },
        ),
        sort_by=["tick", "victim_steamid", "attacker_steamid"],
    )
    damages = pl.DataFrame(
        [
            {
                "round_num": 1,
                "tick": 150,
                "attacker_steamid": 1,
                "attacker_side": "ct",
                "victim_steamid": 4,
                "victim_side": "t",
                "dmg_health_real": 100,
            }
        ]
    )
    rounds = pl.DataFrame(
        [{"round_num": 1, "start": 50, "freeze_end": 100, "end": 300, "official_end": 320, "winner": "ct"}]
    )
    return _FakeDemo(ticks=ticks, kills=kills, damages=damages, rounds=rounds)


class TestKastContributionWiring:
    """The 2.1-style KAST rule must actually be expressed in the feature frame."""

    def test_survived_lost_save_without_contribution_does_not_contribute_to_kast(self):
        """Player E: survived a lost round with zero kills/assists/traded-deaths → KAST 0."""
        demo = _build_fake_demo_one_round_ct_wins()
        features = pr._build_per_round_features(demo)
        e_row = features.filter(pl.col("steamid") == 5).row(0, named=True)
        assert e_row["survived"] == 1
        assert e_row["round_won"] == 0
        assert e_row["kills"] == 0
        assert e_row["assists"] == 0
        assert e_row["traded_deaths"] == 0
        assert e_row["kast_contribution"] == 0
        assert e_row["lost_save"] == 1

    def test_survived_won_round_contributes_to_kast(self):
        """Player B: survived a won round (no kill needed) → KAST 1."""
        demo = _build_fake_demo_one_round_ct_wins()
        features = pr._build_per_round_features(demo)
        b_row = features.filter(pl.col("steamid") == 2).row(0, named=True)
        assert b_row["survived"] == 1
        assert b_row["round_won"] == 1
        assert b_row["kast_contribution"] == 1
        assert b_row["lost_save"] == 0

    def test_kill_gives_kast_even_on_losing_side(self):
        """Player A: got the kill → KAST 1 (already won anyway, but sanity)."""
        demo = _build_fake_demo_one_round_ct_wins()
        features = pr._build_per_round_features(demo)
        a_row = features.filter(pl.col("steamid") == 1).row(0, named=True)
        assert a_row["kills"] == 1
        assert a_row["kast_contribution"] == 1

    def test_opening_kill_and_death_flags(self):
        """The sole kill in the round is the opener; attacker + victim get flagged."""
        demo = _build_fake_demo_one_round_ct_wins()
        features = pr._build_per_round_features(demo)
        a_row = features.filter(pl.col("steamid") == 1).row(0, named=True)
        d_row = features.filter(pl.col("steamid") == 4).row(0, named=True)
        assert a_row["opening_kill"] == 1
        assert d_row["opening_death"] == 1


# ---------------------------------------------------------------------------
# Public pipeline + regression
# ---------------------------------------------------------------------------


class TestProRatingPublicPipeline:
    """End-to-end calls of the public ``pro_rating``."""

    def test_pro_rating_on_minimal_fake_demo(self):
        """Minimal fake demo must flow through all stages without crashing."""
        demo = _build_fake_demo_one_round_ct_wins()
        result = awpy.stats.pro_rating(demo)
        assert set(result.columns) >= {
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
        }
        assert result.height == 5

    def test_pro_rating_is_deterministic(self):
        """Same demo run twice → identical ratings."""
        demo_a = _build_fake_demo_one_round_ct_wins()
        demo_b = _build_fake_demo_one_round_ct_wins()
        out_a = awpy.stats.pro_rating(demo_a).sort("steamid")
        out_b = awpy.stats.pro_rating(demo_b).sort("steamid")
        assert out_a.equals(out_b)

    def test_baseline_is_configurable(self):
        """Passing a different baseline changes the numbers."""
        demo = _build_fake_demo_one_round_ct_wins()
        default_out = awpy.stats.pro_rating(demo)
        tighter = pr.ProRatingBaseline(kpr_ct=1.20, kpr_t=1.20)
        tighter_out = awpy.stats.pro_rating(demo, baseline=tighter)
        # Player A went from kill_rating using kpr=0.68 to kpr=1.20 → smaller.
        a_default = default_out.filter(pl.col("name") == "A").row(0, named=True)
        a_tighter = tighter_out.filter(pl.col("name") == "A").row(0, named=True)
        assert a_tighter["ct_kill_rating"] < a_default["ct_kill_rating"]

    def test_small_sample_does_not_crash(self):
        """A 1-round / 5-player demo shouldn't blow up the pipeline."""
        demo = _build_fake_demo_one_round_ct_wins()
        awpy.stats.pro_rating(demo)  # must not raise


class TestProRatingExports:
    """Public symbols surfaced via ``awpy.stats``."""

    def test_symbols_exported(self):
        """The public ``awpy.stats`` namespace carries the new rating surface."""
        assert callable(awpy.stats.pro_rating)
        assert awpy.stats.ProRatingBaseline is pr.ProRatingBaseline
        assert awpy.stats.DEFAULT_PRO_RATING_BASELINE is pr.DEFAULT_PRO_RATING_BASELINE

    def test_old_rating_not_replaced(self):
        """The legacy ``rating`` must still be callable and independent."""
        assert callable(awpy.stats.rating)
        # Sanity: the old rating is implemented in a different module.
        assert awpy.stats.rating.__module__ != awpy.stats.pro_rating.__module__


# ---------------------------------------------------------------------------
# Integration
# ---------------------------------------------------------------------------


class TestProRatingIntegration:
    """End-to-end against the real MM demo fixture."""

    def test_pro_rating_on_real_demo(self, parsed_mm_demo: awpy.demo.Demo):
        """Real MM demo must produce a sane rating frame."""
        out = awpy.stats.pro_rating(parsed_mm_demo)
        # One row per player who appeared in the demo.
        assert out.height == parsed_mm_demo.ticks.select("steamid").n_unique()
        # Sorted by rating descending — no null rating since all players played.
        assert out.filter(pl.col("rating").is_null()).is_empty()
        # Ratings land in a reasonable ballpark (some noise OK; bounds loose
        # because the baselines are starting-point guesses).
        ratings = out["rating"].to_list()
        assert all(0 < r < 3 for r in ratings), f"unexpected rating range: {ratings}"

    def test_pro_rating_old_rating_coexist(self, parsed_mm_demo: awpy.demo.Demo):
        """Legacy ``rating`` still works on the same demo."""
        legacy = awpy.stats.rating(parsed_mm_demo)
        new = awpy.stats.pro_rating(parsed_mm_demo)
        assert not legacy.is_empty()
        assert not new.is_empty()
        # They produce different shapes — legacy has a ``side`` column, new
        # pivots sides into columns.
        assert "side" in legacy.columns
        assert "ct_rating" in new.columns


# ---------------------------------------------------------------------------
# Correctness fix: damage subrating excludes team / self damage
# ---------------------------------------------------------------------------


def _damage_only_fake_demo(damages_rows: list[dict]) -> _FakeDemo:
    """Small fake demo for damage-subrating unit tests.

    One round, five players (3 CT: A=1, B=2, C=3; 2 T: D=4, E=5). The kills
    and rounds are minimal because the tests only read the ``damage``
    column from ``_build_per_round_features``.
    """
    ticks = pl.DataFrame(
        [
            {"round_num": 1, "tick": 200, "steamid": 1, "name": "A", "side": "ct"},
            {"round_num": 1, "tick": 200, "steamid": 2, "name": "B", "side": "ct"},
            {"round_num": 1, "tick": 200, "steamid": 3, "name": "C", "side": "ct"},
            {"round_num": 1, "tick": 200, "steamid": 4, "name": "D", "side": "t"},
            {"round_num": 1, "tick": 200, "steamid": 5, "name": "E", "side": "t"},
        ]
    )
    kills = awpy.parsers.utils.assign_event_id(
        pl.DataFrame(
            [
                {
                    "round_num": 1,
                    "tick": 150,
                    "attacker_steamid": 1,
                    "attacker_name": "A",
                    "attacker_side": "ct",
                    "victim_steamid": 4,
                    "victim_name": "D",
                    "victim_side": "t",
                    "assister_steamid": None,
                    "assister_name": None,
                    "assister_side": None,
                }
            ],
            schema={
                "round_num": pl.Int64,
                "tick": pl.Int64,
                "attacker_steamid": pl.Int64,
                "attacker_name": pl.Utf8,
                "attacker_side": pl.Utf8,
                "victim_steamid": pl.Int64,
                "victim_name": pl.Utf8,
                "victim_side": pl.Utf8,
                "assister_steamid": pl.Int64,
                "assister_name": pl.Utf8,
                "assister_side": pl.Utf8,
            },
        ),
        sort_by=["tick", "victim_steamid", "attacker_steamid"],
    )
    damages = pl.DataFrame(
        damages_rows,
        schema={
            "round_num": pl.Int64,
            "tick": pl.Int64,
            "attacker_steamid": pl.Int64,
            "attacker_side": pl.Utf8,
            "victim_steamid": pl.Int64,
            "victim_side": pl.Utf8,
            "dmg_health_real": pl.Int64,
        },
    )
    rounds = pl.DataFrame(
        [{"round_num": 1, "start": 50, "freeze_end": 100, "end": 300, "official_end": 320, "winner": "ct"}]
    )
    return _FakeDemo(ticks=ticks, kills=kills, damages=damages, rounds=rounds)


class TestDamageFiltering:
    """Damage subrating must only count damage dealt to opponents."""

    def test_enemy_damage_is_counted(self):
        """A (ct) → D (t): proper enemy damage, enters the rating signal."""
        demo = _damage_only_fake_demo(
            [
                {"round_num": 1, "tick": 150, "attacker_steamid": 1, "attacker_side": "ct",
                 "victim_steamid": 4, "victim_side": "t", "dmg_health_real": 100},
            ]
        )
        features = pr._build_per_round_features(demo)
        a_row = features.filter(pl.col("steamid") == 1).row(0, named=True)
        assert a_row["damage"] == 100

    def test_team_damage_is_excluded(self):
        """A (ct) → B (ct) team damage does NOT raise the rating signal."""
        demo = _damage_only_fake_demo(
            [
                {"round_num": 1, "tick": 150, "attacker_steamid": 1, "attacker_side": "ct",
                 "victim_steamid": 2, "victim_side": "ct", "dmg_health_real": 80},
            ]
        )
        features = pr._build_per_round_features(demo)
        a_row = features.filter(pl.col("steamid") == 1).row(0, named=True)
        assert a_row["damage"] == 0

    def test_self_damage_is_excluded(self):
        """A (ct) → A (ct) self damage (e.g. own molotov) does NOT count."""
        demo = _damage_only_fake_demo(
            [
                {"round_num": 1, "tick": 150, "attacker_steamid": 1, "attacker_side": "ct",
                 "victim_steamid": 1, "victim_side": "ct", "dmg_health_real": 50},
            ]
        )
        features = pr._build_per_round_features(demo)
        a_row = features.filter(pl.col("steamid") == 1).row(0, named=True)
        assert a_row["damage"] == 0

    def test_mixed_damage_only_enemy_counts(self):
        """Three damage rows (enemy 100, team 80, self 50) → damage column = 100."""
        demo = _damage_only_fake_demo(
            [
                {"round_num": 1, "tick": 140, "attacker_steamid": 1, "attacker_side": "ct",
                 "victim_steamid": 4, "victim_side": "t", "dmg_health_real": 100},
                {"round_num": 1, "tick": 150, "attacker_steamid": 1, "attacker_side": "ct",
                 "victim_steamid": 2, "victim_side": "ct", "dmg_health_real": 80},
                {"round_num": 1, "tick": 160, "attacker_steamid": 1, "attacker_side": "ct",
                 "victim_steamid": 1, "victim_side": "ct", "dmg_health_real": 50},
            ]
        )
        features = pr._build_per_round_features(demo)
        a_row = features.filter(pl.col("steamid") == 1).row(0, named=True)
        assert a_row["damage"] == 100

    def test_damage_rating_responds_to_filter(self):
        """Same attacker's damage total differs by enemy vs. team/self rows → rating differs."""
        enemy = _damage_only_fake_demo(
            [
                {"round_num": 1, "tick": 150, "attacker_steamid": 1, "attacker_side": "ct",
                 "victim_steamid": 4, "victim_side": "t", "dmg_health_real": 100},
            ]
        )
        team_only = _damage_only_fake_demo(
            [
                {"round_num": 1, "tick": 150, "attacker_steamid": 1, "attacker_side": "ct",
                 "victim_steamid": 2, "victim_side": "ct", "dmg_health_real": 100},
            ]
        )
        enemy_out = awpy.stats.pro_rating(enemy)
        team_out = awpy.stats.pro_rating(team_only)
        a_enemy = enemy_out.filter(pl.col("name") == "A").row(0, named=True)
        a_team = team_out.filter(pl.col("name") == "A").row(0, named=True)
        # With only team damage, A's damage_rating must not get credit.
        assert a_enemy["ct_damage_rating"] > a_team["ct_damage_rating"]

    def test_pro_rating_public_api_unchanged(self):
        """After the filter, ``pro_rating`` still returns the documented columns."""
        demo = _damage_only_fake_demo(
            [
                {"round_num": 1, "tick": 150, "attacker_steamid": 1, "attacker_side": "ct",
                 "victim_steamid": 4, "victim_side": "t", "dmg_health_real": 100},
            ]
        )
        out = awpy.stats.pro_rating(demo)
        for col in (
            "name", "steamid", "rating", "ct_rating", "t_rating",
            "ct_damage_rating", "t_damage_rating",
        ):
            assert col in out.columns
