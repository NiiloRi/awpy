"""Tests for :mod:`awpy.analytics.utility` — the utility-impact proxy layer.

These tests lean on a minimal :class:`_FakeDemo` stub so that the suite
stays hermetic. We never load a real demo file here — synthetic polars
frames are enough to exercise every branch of the impact layer.
"""

from __future__ import annotations

import polars as pl
import pytest

from awpy.analytics import utility

# ---------------------------------------------------------------------------
# Fake demo scaffolding
# ---------------------------------------------------------------------------


class _FakeDemo:
    """Minimal demo stand-in for utility-impact tests."""

    def __init__(
        self,
        *,
        rounds: pl.DataFrame | None = None,
        kills: pl.DataFrame | None = None,
        ticks: pl.DataFrame | None = None,
        grenades: pl.DataFrame | None = None,
        bomb: pl.DataFrame | None = None,
        damages: pl.DataFrame | None = None,
        header: dict | None = None,
        tickrate: int = 64,
    ) -> None:
        self.rounds = rounds if rounds is not None else _empty_rounds()
        self.kills = kills if kills is not None else _empty_kills()
        self.ticks = ticks if ticks is not None else _empty_ticks()
        self.grenades = grenades if grenades is not None else _empty_grenades()
        self.bomb = bomb if bomb is not None else _empty_bomb()
        self.damages = damages if damages is not None else _empty_damages()
        self.header = header or {"map_name": "de_test"}
        self.tickrate = tickrate


def _empty_rounds() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "round_num": pl.UInt32,
            "start": pl.Int64,
            "freeze_end": pl.Int64,
            "end": pl.Int64,
            "official_end": pl.Int64,
            "winner": pl.Utf8,
            "reason": pl.Utf8,
            "bomb_plant": pl.Int64,
            "bomb_site": pl.Utf8,
        }
    )


def _empty_kills() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "round_num": pl.UInt32,
            "tick": pl.Int64,
            "event_id": pl.UInt32,
            "attacker_steamid": pl.UInt64,
            "attacker_name": pl.Utf8,
            "attacker_side": pl.Utf8,
            "victim_steamid": pl.UInt64,
            "victim_name": pl.Utf8,
            "victim_side": pl.Utf8,
            "weapon": pl.Utf8,
        }
    )


def _empty_ticks() -> pl.DataFrame:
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
        }
    )


def _empty_grenades() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "event_id": pl.UInt32,
            "thrower_steamid": pl.UInt64,
            "thrower": pl.Utf8,
            "grenade_type": pl.Utf8,
            "tick": pl.Int64,
            "X": pl.Float64,
            "Y": pl.Float64,
            "Z": pl.Float64,
            "entity_id": pl.Int64,
            "round_num": pl.UInt32,
        }
    )


def _empty_bomb() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "event_id": pl.UInt32,
            "tick": pl.Int64,
            "event": pl.Utf8,
            "X": pl.Float64,
            "Y": pl.Float64,
            "Z": pl.Float64,
            "steamid": pl.UInt64,
            "name": pl.Utf8,
            "bombsite": pl.Utf8,
            "round_num": pl.UInt32,
        }
    )


def _empty_damages() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "round_num": pl.UInt32,
            "tick": pl.Int64,
            "attacker_steamid": pl.UInt64,
            "attacker_side": pl.Utf8,
            "victim_steamid": pl.UInt64,
            "victim_side": pl.Utf8,
            "weapon": pl.Utf8,
            "dmg_health": pl.Int64,
            "victim_health": pl.Int64,
            "dmg_health_real": pl.Int64,
        }
    )


def _rounds_df(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=_empty_rounds().schema)


def _kills_df(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=_empty_kills().schema)


def _ticks_df(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=_empty_ticks().schema)


def _grenades_df(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=_empty_grenades().schema)


def _damages_df(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=_empty_damages().schema)


def _round_row(
    *,
    round_num: int = 1,
    start: int = 0,
    freeze_end: int = 100,
    end: int = 2000,
    winner: str = "t",
    bomb_plant: int | None = None,
    bomb_site: str = "not_planted",
) -> dict:
    return {
        "round_num": round_num,
        "start": start,
        "freeze_end": freeze_end,
        "end": end,
        "official_end": end,
        "winner": winner,
        "reason": "t_killed",
        "bomb_plant": bomb_plant,
        "bomb_site": bomb_site,
    }


def _kill_row(
    *,
    round_num: int,
    tick: int,
    event_id: int,
    attacker_side: str,
    victim_side: str,
    attacker_steamid: int = 10,
    victim_steamid: int = 20,
    weapon: str = "ak47",
) -> dict:
    return {
        "round_num": round_num,
        "tick": tick,
        "event_id": event_id,
        "attacker_steamid": attacker_steamid,
        "attacker_name": "attacker",
        "attacker_side": attacker_side,
        "victim_steamid": victim_steamid,
        "victim_name": "victim",
        "victim_side": victim_side,
        "weapon": weapon,
    }


def _grenade_traj(
    *,
    entity_id: int,
    round_num: int,
    grenade_type: str,
    thrower_steamid: int,
    thrower: str,
    start_tick: int,
    end_tick: int,
    x: float = 100.0,
    y: float = 100.0,
    z: float = 10.0,
) -> list[dict]:
    """Return start+end trajectory rows for a single grenade."""
    rows: list[dict] = []
    for tick in (start_tick, end_tick):
        rows.append(
            {
                "event_id": entity_id,
                "thrower_steamid": thrower_steamid,
                "thrower": thrower,
                "grenade_type": grenade_type,
                "tick": tick,
                "X": x,
                "Y": y,
                "Z": z,
                "entity_id": entity_id,
                "round_num": round_num,
            }
        )
    return rows


def _thrower_tick(
    *,
    round_num: int,
    tick: int,
    steamid: int,
    name: str,
    side: str,
    place: str = "A Main",
    x: float = 100.0,
    y: float = 100.0,
    z: float = 10.0,
) -> dict:
    return {
        "round_num": round_num,
        "tick": tick,
        "steamid": steamid,
        "name": name,
        "side": side,
        "X": x,
        "Y": y,
        "Z": z,
        "place": place,
        "health": 100,
    }


# ---------------------------------------------------------------------------
# grenade_impact_events
# ---------------------------------------------------------------------------


class TestGrenadeImpactEvents:
    """The foundation per-grenade impact frame."""

    def test_empty_demo_returns_empty_schema(self):
        """No grenades → empty frame but all documented columns present."""
        demo = _FakeDemo()
        out = utility.grenade_impact_events(demo)
        assert out.is_empty()
        for col in (
            "entity_id", "grenade_type", "thrower_side_won_round",
            "before_opening", "after_plant", "setup_signature",
            "he_damage_dealt",
        ):
            assert col in out.columns

    def test_is_deterministic(self):
        """Repeated calls with the same demo return equal frames."""
        demo = _smoke_only_demo(winner="t")
        a = utility.grenade_impact_events(demo)
        b = utility.grenade_impact_events(demo)
        assert a.equals(b)

    def test_thrower_side_won_round_flag(self):
        """Thrower side == winner → thrower_side_won_round True."""
        demo = _smoke_only_demo(winner="t")
        row = utility.grenade_impact_events(demo).row(0, named=True)
        assert row["thrower_side_won_round"] is True

    def test_thrower_side_won_opening_flag(self):
        """Opening attacker side == thrower side → True."""
        demo = _smoke_with_opening(opening_side="t")
        row = utility.grenade_impact_events(demo).row(0, named=True)
        assert row["thrower_side_won_opening"] is True

    def test_before_opening_true_within_window(self):
        """Smoke end_tick 4 s before opening → before_opening True."""
        demo = _smoke_with_opening(opening_side="t", opening_tick=900, smoke_end=640)
        row = utility.grenade_impact_events(demo).row(0, named=True)
        assert row["before_opening"] is True
        assert row["after_opening"] is False

    def test_before_opening_false_outside_window(self):
        """Smoke end_tick 20 s before opening → before_opening False."""
        demo = _smoke_with_opening(opening_side="t", opening_tick=2000, smoke_end=500)
        row = utility.grenade_impact_events(demo).row(0, named=True)
        assert row["before_opening"] is False

    def test_after_opening_flag(self):
        """Smoke end_tick strictly after opening → after_opening True."""
        demo = _smoke_with_opening(opening_side="t", opening_tick=400, smoke_end=800)
        row = utility.grenade_impact_events(demo).row(0, named=True)
        assert row["after_opening"] is True
        assert row["before_opening"] is False

    def test_active_at_opening_uses_smoke_window(self):
        """Smoke started before opening, cloud covers it → active_at_opening True."""
        demo = _smoke_with_opening(
            opening_side="t", opening_tick=800, smoke_start=500, smoke_end=600
        )
        row = utility.grenade_impact_events(demo).row(0, named=True)
        # 600 + 18s*64 = 600 + 1152 = 1752 ≥ 800 → active
        assert row["active_at_opening"] is True

    def test_active_at_opening_false_for_flash(self):
        """Flashes have no lingering cloud — active_at_opening = False."""
        demo = _single_grenade_demo(
            grenade_type="flashbang",
            start_tick=300,
            end_tick=350,
            opening_tick=400,
            opening_side="t",
        )
        row = utility.grenade_impact_events(demo).row(0, named=True)
        assert row["active_at_opening"] is False
        assert row["before_opening"] is True

    def test_before_plant_and_after_plant_flags(self):
        """Plant tick governs both before/after flags and rounds flag."""
        demo = _smoke_with_plant(
            plant_tick=1000, smoke_start=700, smoke_end=800,
            winner="t", thrower_side="t",
        )
        row = utility.grenade_impact_events(demo).row(0, named=True)
        assert row["before_plant"] is True
        assert row["after_plant"] is False
        assert row["planted"] is True
        assert row["thrower_side_planted"] is True

    def test_after_plant_true_when_thrown_late(self):
        """Smoke end_tick after plant_tick → after_plant True."""
        demo = _smoke_with_plant(
            plant_tick=700, smoke_start=900, smoke_end=950,
            winner="t", thrower_side="t",
        )
        row = utility.grenade_impact_events(demo).row(0, named=True)
        assert row["after_plant"] is True
        assert row["before_plant"] is False

    def test_setup_signature_for_smoke_only(self):
        """Only smokes get a setup_signature; other grenade types stay null."""
        demo = _mixed_grenade_demo()
        out = utility.grenade_impact_events(demo)
        smoke_row = out.filter(pl.col("grenade_type") == "CSmokeGrenade").row(0, named=True)
        flash_row = out.filter(
            pl.col("grenade_type") == "CFlashbang"
        ).row(0, named=True)
        assert smoke_row["setup_signature"] is not None
        assert flash_row["setup_signature"] is None

    def test_he_damage_attribution(self):
        """HE damage is summed from damages with matching weapon and window."""
        demo = _he_with_damage()
        row = utility.grenade_impact_events(demo).filter(
            pl.col("grenade_type") == "CHEGrenade"
        ).row(0, named=True)
        assert row["he_damage_dealt"] == 45.0

    def test_config_window_is_respected(self):
        """Passing a tight config window tightens the before_opening flag."""
        demo = _smoke_with_opening(opening_side="t", opening_tick=900, smoke_end=640)
        loose = utility.grenade_impact_events(demo)
        tight = utility.grenade_impact_events(
            demo, config=utility.UtilityImpactConfig(pre_opening_window_seconds=2.0)
        )
        assert loose.row(0, named=True)["before_opening"] is True
        # 900 - 640 = 260 ticks ≈ 4.06 s — outside 2 s window
        assert tight.row(0, named=True)["before_opening"] is False


# ---------------------------------------------------------------------------
# smoke_setup_effectiveness
# ---------------------------------------------------------------------------


class TestSmokeSetupEffectiveness:
    """Outcome-linked per-signature summary."""

    def test_empty_demo_returns_empty_schema(self):
        """No smokes → empty frame with documented columns."""
        out = utility.smoke_setup_effectiveness(_FakeDemo())
        assert out.is_empty()
        for col in ("setup_signature", "win_rate", "plants"):
            assert col in out.columns

    def test_usage_count_and_rounds_won(self):
        """Repeated identical setup → usage_count = 2, rounds_won = 1."""
        demo = _repeated_setup_demo()
        out = utility.smoke_setup_effectiveness(demo)
        row = out.row(0, named=True)
        assert row["usage_count"] == 2
        assert row["rounds_won"] == 1  # only round 1 was won by T
        assert row["win_rate"] == pytest.approx(0.5)

    def test_plants_counted_only_for_t_side(self):
        """A T setup in a round that was planted contributes to plants."""
        demo = _planted_setup_demo()
        out = utility.smoke_setup_effectiveness(demo)
        row = out.row(0, named=True)
        assert row["plants"] == 1
        assert row["plant_rate"] == pytest.approx(1.0)

    def test_opening_win_rate(self):
        """Opening win attributed when thrower side won the opening duel."""
        demo = _opening_won_setup_demo()
        out = utility.smoke_setup_effectiveness(demo)
        row = out.row(0, named=True)
        assert row["opening_wins"] == 1
        assert row["opening_win_rate"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Per-type player impacts
# ---------------------------------------------------------------------------


class TestPlayerImpactSummaries:
    """Per-(steamid, side) smoke / flash / molotov / HE summaries."""

    def test_smoke_player_impact_counts(self):
        """Total smoke count and win-linked aggregates aggregate correctly."""
        demo = _repeated_setup_demo()
        out = utility.smoke_player_impact(demo).sort("steamid")
        assert "smoke_count" in out.columns
        assert out["smoke_count"].sum() == 2

    def test_flash_player_impact_filters_flashes_only(self):
        """Only flashbangs are counted in the flash summary."""
        demo = _mixed_grenade_demo()
        out = utility.flash_player_impact(demo)
        assert out.height == 1
        assert out["flash_count"].sum() == 1

    def test_molotov_player_impact_active_at_plant(self):
        """Molotov summary exposes the plant-active column."""
        demo = _moly_post_plant_demo()
        out = utility.molotov_player_impact(demo)
        assert "molotov_active_at_plant" in out.columns
        row = out.row(0, named=True)
        assert row["molotov_active_at_plant"] == 1

    def test_he_player_impact_damage_total(self):
        """HE summary sums he_damage_dealt into he_total_damage."""
        demo = _he_with_damage()
        out = utility.he_player_impact(demo)
        assert out.row(0, named=True)["he_total_damage"] == 45.0

    def test_empty_demo_returns_empty_summaries(self):
        """Every player summary returns empty with the correct schema."""
        demo = _FakeDemo()
        for fn, count_col in (
            (utility.smoke_player_impact, "smoke_count"),
            (utility.flash_player_impact, "flash_count"),
            (utility.molotov_player_impact, "molotov_count"),
            (utility.he_player_impact, "he_count"),
        ):
            out = fn(demo)
            assert out.is_empty()
            assert count_col in out.columns


# ---------------------------------------------------------------------------
# utility_player_summary
# ---------------------------------------------------------------------------


class TestUtilityPlayerSummary:
    """Combined per-player view."""

    def test_merges_all_grenade_types(self):
        """All grenade-type counts are present on one row per player."""
        demo = _mixed_grenade_demo()
        out = utility.utility_player_summary(demo)
        for col in ("smoke_count", "flash_count", "molotov_count", "he_count", "utility_count"):
            assert col in out.columns

    def test_fills_missing_counts_with_zero(self):
        """Players who didn't throw one of the types still get 0 in that column."""
        demo = _mixed_grenade_demo()
        out = utility.utility_player_summary(demo)
        # The player only threw one of each type: utility_count = 4
        total = out["utility_count"].sum()
        assert total == 4

    def test_empty_demo_returns_empty(self):
        """No grenades → empty summary frame."""
        out = utility.utility_player_summary(_FakeDemo())
        assert out.is_empty()


class TestUtilityPhaseBreakdown:
    """Phase x callout roll-up."""

    def test_phase_breakdown_from_phases_df(self):
        """With phases_df supplied, ``phase`` column is populated on the output."""
        demo = _smoke_only_demo(winner="t")
        phases = pl.DataFrame(
            [
                {"round_num": 1, "phase": "default", "start_tick": 100, "end_tick": 500},
                {"round_num": 1, "phase": "contact", "start_tick": 500, "end_tick": 2000},
            ],
            schema={"round_num": pl.UInt32, "phase": pl.Utf8, "start_tick": pl.Int64, "end_tick": pl.Int64},
        )
        out = utility.utility_phase_breakdown(demo, phases_df=phases)
        assert out.row(0, named=True)["phase"] == "default"

    def test_phase_fallback_without_phases_df(self):
        """Missing phases_df → phase column is present but null."""
        demo = _smoke_only_demo(winner="t")
        out = utility.utility_phase_breakdown(demo)
        assert out.row(0, named=True)["phase"] is None

    def test_win_rate_calculation(self):
        """Win rate is rounds_won / usage_count per grouping."""
        demo = _repeated_setup_demo()
        out = utility.utility_phase_breakdown(demo)
        row = out.row(0, named=True)
        assert row["usage_count"] == 2
        assert row["rounds_won"] == 1
        assert row["win_rate"] == pytest.approx(0.5)

    def test_empty_demo_returns_empty(self):
        """No grenades → empty breakdown frame."""
        out = utility.utility_phase_breakdown(_FakeDemo())
        assert out.is_empty()


class TestUtilityOutcomeBreakdown:
    """Configurable outcome-linked breakdown."""

    def test_group_by_accepts_valid_keys(self):
        """Valid group_by tuple groups the frame without error."""
        demo = _repeated_setup_demo()
        out = utility.utility_outcome_breakdown(
            demo, group_by=("thrower_side", "landing_place")
        )
        assert "thrower_side" in out.columns
        assert "landing_place" in out.columns

    def test_group_by_rejects_invalid_key(self):
        """Unsupported keys raise KeyError."""
        with pytest.raises(KeyError):
            utility.utility_outcome_breakdown(_FakeDemo(), group_by=("nope",))

    def test_grenade_type_kind_groups_types(self):
        """grenade_type_kind classifies grenades into coarse kinds."""
        demo = _mixed_grenade_demo()
        out = utility.utility_outcome_breakdown(
            demo, group_by=("grenade_type_kind",)
        )
        kinds = set(out["grenade_type_kind"].to_list())
        assert {"smoke", "flash", "molotov", "he"}.issubset(kinds)

    def test_empty_demo_returns_empty(self):
        """No events → empty frame with the requested group columns."""
        out = utility.utility_outcome_breakdown(
            _FakeDemo(), group_by=("thrower_side",)
        )
        assert out.is_empty()
        assert "thrower_side" in out.columns


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Edge-case coverage: no plant, no opening, single-use setup, round lost."""

    def test_round_without_opening_keeps_flags_false(self):
        """No kills → opening_tick null, before_opening False."""
        demo = _smoke_only_demo(winner="t")  # no kills by construction
        out = utility.grenade_impact_events(demo)
        assert out.row(0, named=True)["before_opening"] is False
        assert out.row(0, named=True)["opening_tick"] is None

    def test_round_without_plant_keeps_plant_flags_false(self):
        """No plant → before_plant / after_plant False."""
        demo = _smoke_only_demo(winner="ct")
        row = utility.grenade_impact_events(demo).row(0, named=True)
        assert row["plant_tick"] is None
        assert row["before_plant"] is False
        assert row["after_plant"] is False

    def test_setup_used_once(self):
        """A setup used once yields usage_count = 1."""
        demo = _smoke_only_demo(winner="t")
        out = utility.smoke_setup_effectiveness(demo)
        assert out["usage_count"].to_list() == [1]

    def test_round_lost_shows_zero_wins(self):
        """Thrower side loses → rounds_won = 0."""
        demo = _smoke_only_demo(winner="ct")  # thrower is T
        row = utility.smoke_setup_effectiveness(demo).row(0, named=True)
        assert row["rounds_won"] == 0
        assert row["win_rate"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Helpers for building scenario demos
# ---------------------------------------------------------------------------


def _smoke_only_demo(*, winner: str) -> _FakeDemo:
    """One T smoke in round 1, round winner configurable, no opening, no plant."""
    rounds = _rounds_df([_round_row(winner=winner)])
    grenades = _grenades_df(
        _grenade_traj(
            entity_id=1,
            round_num=1,
            grenade_type="CSmokeGrenade",
            thrower_steamid=10,
            thrower="T1",
            start_tick=200,
            end_tick=260,
        )
    )
    ticks = _ticks_df(
        [
            _thrower_tick(round_num=1, tick=200, steamid=10, name="T1", side="t"),
        ]
    )
    return _FakeDemo(rounds=rounds, grenades=grenades, ticks=ticks)


def _smoke_with_opening(
    *,
    opening_side: str,
    opening_tick: int = 500,
    smoke_start: int = 200,
    smoke_end: int = 260,
) -> _FakeDemo:
    """One T smoke + a kill at ``opening_tick`` by ``opening_side``."""
    rounds = _rounds_df([_round_row(winner=opening_side)])
    grenades = _grenades_df(
        _grenade_traj(
            entity_id=1,
            round_num=1,
            grenade_type="CSmokeGrenade",
            thrower_steamid=10,
            thrower="T1",
            start_tick=smoke_start,
            end_tick=smoke_end,
        )
    )
    ticks = _ticks_df(
        [_thrower_tick(round_num=1, tick=smoke_start, steamid=10, name="T1", side="t")]
    )
    other_side = "ct" if opening_side == "t" else "t"
    kills = _kills_df(
        [
            _kill_row(
                round_num=1,
                tick=opening_tick,
                event_id=1,
                attacker_side=opening_side,
                victim_side=other_side,
            )
        ]
    )
    return _FakeDemo(rounds=rounds, grenades=grenades, ticks=ticks, kills=kills)


def _smoke_with_plant(
    *,
    plant_tick: int,
    smoke_start: int,
    smoke_end: int,
    winner: str,
    thrower_side: str,
) -> _FakeDemo:
    rounds = _rounds_df(
        [_round_row(winner=winner, bomb_plant=plant_tick, bomb_site="A")]
    )
    grenades = _grenades_df(
        _grenade_traj(
            entity_id=1,
            round_num=1,
            grenade_type="CSmokeGrenade",
            thrower_steamid=10,
            thrower="T1",
            start_tick=smoke_start,
            end_tick=smoke_end,
        )
    )
    ticks = _ticks_df(
        [
            _thrower_tick(
                round_num=1,
                tick=smoke_start,
                steamid=10,
                name="T1",
                side=thrower_side,
            )
        ]
    )
    return _FakeDemo(rounds=rounds, grenades=grenades, ticks=ticks)


def _single_grenade_demo(
    *,
    grenade_type: str,
    start_tick: int,
    end_tick: int,
    opening_tick: int,
    opening_side: str,
) -> _FakeDemo:
    rounds = _rounds_df([_round_row(winner="t")])
    grenades = _grenades_df(
        _grenade_traj(
            entity_id=1,
            round_num=1,
            grenade_type=grenade_type,
            thrower_steamid=10,
            thrower="T1",
            start_tick=start_tick,
            end_tick=end_tick,
        )
    )
    ticks = _ticks_df(
        [_thrower_tick(round_num=1, tick=start_tick, steamid=10, name="T1", side="t")]
    )
    other = "ct" if opening_side == "t" else "t"
    kills = _kills_df(
        [
            _kill_row(
                round_num=1,
                tick=opening_tick,
                event_id=1,
                attacker_side=opening_side,
                victim_side=other,
            )
        ]
    )
    return _FakeDemo(rounds=rounds, grenades=grenades, ticks=ticks, kills=kills)


def _mixed_grenade_demo() -> _FakeDemo:
    """One T player throws every grenade type in round 1."""
    rounds = _rounds_df([_round_row(winner="t")])
    rows: list[dict] = []
    for ent_id, gt, start, end in (
        (1, "CSmokeGrenade", 200, 260),
        (2, "CFlashbang", 300, 310),
        (3, "CMolotovGrenade", 400, 420),
        (4, "CHEGrenade", 500, 510),
    ):
        rows.extend(
            _grenade_traj(
                entity_id=ent_id,
                round_num=1,
                grenade_type=gt,
                thrower_steamid=10,
                thrower="T1",
                start_tick=start,
                end_tick=end,
            )
        )
    grenades = _grenades_df(rows)
    ticks = _ticks_df(
        [
            _thrower_tick(round_num=1, tick=200, steamid=10, name="T1", side="t"),
            _thrower_tick(round_num=1, tick=300, steamid=10, name="T1", side="t"),
            _thrower_tick(round_num=1, tick=400, steamid=10, name="T1", side="t"),
            _thrower_tick(round_num=1, tick=500, steamid=10, name="T1", side="t"),
        ]
    )
    return _FakeDemo(rounds=rounds, grenades=grenades, ticks=ticks)


def _repeated_setup_demo() -> _FakeDemo:
    """Same T smoke signature in round 1 (T wins) and round 2 (CT wins)."""
    rounds = _rounds_df(
        [
            _round_row(round_num=1, start=0, freeze_end=100, end=2000, winner="t"),
            _round_row(round_num=2, start=2500, freeze_end=2600, end=4500, winner="ct"),
        ]
    )
    grenades = _grenades_df(
        _grenade_traj(
            entity_id=1, round_num=1, grenade_type="CSmokeGrenade",
            thrower_steamid=10, thrower="T1", start_tick=200, end_tick=260,
        )
        + _grenade_traj(
            entity_id=2, round_num=2, grenade_type="CSmokeGrenade",
            thrower_steamid=10, thrower="T1", start_tick=2700, end_tick=2760,
        )
    )
    ticks = _ticks_df(
        [
            _thrower_tick(round_num=1, tick=200, steamid=10, name="T1", side="t"),
            _thrower_tick(round_num=2, tick=2700, steamid=10, name="T1", side="t"),
        ]
    )
    return _FakeDemo(rounds=rounds, grenades=grenades, ticks=ticks)


def _planted_setup_demo() -> _FakeDemo:
    """A T smoke signature in a single round that gets planted."""
    rounds = _rounds_df(
        [_round_row(winner="t", bomb_plant=1500, bomb_site="A")]
    )
    grenades = _grenades_df(
        _grenade_traj(
            entity_id=1, round_num=1, grenade_type="CSmokeGrenade",
            thrower_steamid=10, thrower="T1", start_tick=200, end_tick=260,
        )
    )
    ticks = _ticks_df(
        [_thrower_tick(round_num=1, tick=200, steamid=10, name="T1", side="t")]
    )
    return _FakeDemo(rounds=rounds, grenades=grenades, ticks=ticks)


def _opening_won_setup_demo() -> _FakeDemo:
    """T smoke + T opening kill → thrower side won the opening."""
    rounds = _rounds_df([_round_row(winner="t")])
    grenades = _grenades_df(
        _grenade_traj(
            entity_id=1, round_num=1, grenade_type="CSmokeGrenade",
            thrower_steamid=10, thrower="T1", start_tick=200, end_tick=260,
        )
    )
    ticks = _ticks_df(
        [_thrower_tick(round_num=1, tick=200, steamid=10, name="T1", side="t")]
    )
    kills = _kills_df(
        [_kill_row(round_num=1, tick=300, event_id=1, attacker_side="t", victim_side="ct")]
    )
    return _FakeDemo(rounds=rounds, grenades=grenades, ticks=ticks, kills=kills)


def _he_with_damage() -> _FakeDemo:
    """One HE grenade plus two damage rows within the attribution window."""
    rounds = _rounds_df([_round_row(winner="t")])
    grenades = _grenades_df(
        _grenade_traj(
            entity_id=1, round_num=1, grenade_type="CHEGrenade",
            thrower_steamid=10, thrower="T1", start_tick=500, end_tick=510,
        )
    )
    ticks = _ticks_df(
        [_thrower_tick(round_num=1, tick=500, steamid=10, name="T1", side="t")]
    )
    damages = _damages_df(
        [
            {
                "round_num": 1, "tick": 511,
                "attacker_steamid": 10, "attacker_side": "t",
                "victim_steamid": 20, "victim_side": "ct",
                "weapon": "hegrenade",
                "dmg_health": 30, "victim_health": 100, "dmg_health_real": 30,
            },
            {
                "round_num": 1, "tick": 512,
                "attacker_steamid": 10, "attacker_side": "t",
                "victim_steamid": 21, "victim_side": "ct",
                "weapon": "hegrenade",
                "dmg_health": 15, "victim_health": 100, "dmg_health_real": 15,
            },
        ]
    )
    return _FakeDemo(
        rounds=rounds, grenades=grenades, ticks=ticks, damages=damages
    )


def _moly_post_plant_demo() -> _FakeDemo:
    """A molotov active at the plant tick → active_at_plant True."""
    rounds = _rounds_df(
        [_round_row(winner="ct", bomb_plant=1000, bomb_site="A")]
    )
    grenades = _grenades_df(
        _grenade_traj(
            entity_id=1, round_num=1, grenade_type="CMolotovGrenade",
            thrower_steamid=30, thrower="CT1", start_tick=950, end_tick=960,
        )
    )
    ticks = _ticks_df(
        [_thrower_tick(round_num=1, tick=950, steamid=30, name="CT1", side="ct")]
    )
    return _FakeDemo(rounds=rounds, grenades=grenades, ticks=ticks)
