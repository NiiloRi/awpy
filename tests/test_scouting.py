"""Tests for :mod:`awpy.analytics.scouting`.

The scouting layer composes existing analytics tables into structured
reports. These tests exercise the composition logic with synthetic
demos — no real demo file is loaded.
"""

from __future__ import annotations

import json

import polars as pl
import pytest

from awpy.analytics import scouting

# ---------------------------------------------------------------------------
# Fake demo scaffolding (shared with test_utility, repeated locally to
# keep the test module self-contained)
# ---------------------------------------------------------------------------


class _FakeDemo:
    """Minimal demo stand-in for scouting tests."""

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


# ---------------------------------------------------------------------------
# Scenario helpers
# ---------------------------------------------------------------------------


def _round_row(
    *,
    round_num: int,
    start: int,
    freeze_end: int,
    end: int,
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
        "reason": "",
        "bomb_plant": bomb_plant,
        "bomb_site": bomb_site,
    }


def _kill_row(
    *,
    round_num: int,
    tick: int,
    event_id: int,
    attacker_steamid: int,
    attacker_side: str,
    attacker_place: str,
    victim_steamid: int,
    victim_side: str,
    victim_place: str = "Mid",
    weapon: str = "ak47",
) -> dict:
    return {
        "round_num": round_num,
        "tick": tick,
        "event_id": event_id,
        "attacker_steamid": attacker_steamid,
        "attacker_name": f"att_{attacker_steamid}",
        "attacker_side": attacker_side,
        "attacker_X": 0.0,
        "attacker_Y": 0.0,
        "attacker_Z": 0.0,
        "attacker_place": attacker_place,
        "victim_steamid": victim_steamid,
        "victim_name": f"vic_{victim_steamid}",
        "victim_side": victim_side,
        "victim_X": 0.0,
        "victim_Y": 0.0,
        "victim_Z": 0.0,
        "victim_place": victim_place,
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
) -> list[dict]:
    return [
        {
            "event_id": entity_id,
            "thrower_steamid": thrower_steamid,
            "thrower": thrower,
            "grenade_type": grenade_type,
            "tick": tick,
            "X": 100.0, "Y": 100.0, "Z": 10.0,
            "entity_id": entity_id,
            "round_num": round_num,
        }
        for tick in (start_tick, end_tick)
    ]


def _tick_row(
    *,
    round_num: int,
    tick: int,
    steamid: int,
    name: str,
    side: str,
    place: str = "TSpawn",
    health: int = 100,
) -> dict:
    return {
        "round_num": round_num,
        "tick": tick,
        "steamid": steamid,
        "name": name,
        "side": side,
        "X": 100.0,
        "Y": 100.0,
        "Z": 10.0,
        "place": place,
        "health": health,
    }


def _basic_scenario_demo() -> _FakeDemo:
    """Three T-rounds, two with plants on A, one on B. A roster of steamids 1-5 is T."""
    rounds = pl.DataFrame(
        [
            _round_row(round_num=1, start=0, freeze_end=100, end=2000,
                       winner="t", bomb_plant=1000, bomb_site="A"),
            _round_row(round_num=2, start=2500, freeze_end=2600, end=4500,
                       winner="t", bomb_plant=3500, bomb_site="A"),
            _round_row(round_num=3, start=5000, freeze_end=5100, end=7000,
                       winner="ct", bomb_plant=None, bomb_site="not_planted"),
            _round_row(round_num=4, start=7500, freeze_end=7600, end=9500,
                       winner="t", bomb_plant=8500, bomb_site="A"),
            _round_row(round_num=5, start=10000, freeze_end=10100, end=12000,
                       winner="ct", bomb_plant=11000, bomb_site="B"),
        ],
        schema=_empty_rounds().schema,
    )
    # Ticks: roster (T = ids 1..5, CT = 6..10) present in round 1 and at round end
    tick_rows: list[dict] = []
    for rn, start, end in (
        (1, 150, 1999), (2, 2650, 4499), (3, 5150, 6999),
        (4, 7650, 9499), (5, 10150, 11999),
    ):
        # half-swap: still define T roster as 1..5 in round 1 (pre-swap demo).
        for sid, side in zip((1, 2, 3, 4, 5), ["t"] * 5, strict=False):
            tick_rows.append(_tick_row(round_num=rn, tick=start, steamid=sid,
                                       name=f"p{sid}", side=side))
            tick_rows.append(_tick_row(round_num=rn, tick=end, steamid=sid,
                                       name=f"p{sid}", side=side,
                                       health=100 if rn != 3 else 0))
        for sid in (6, 7, 8, 9, 10):
            tick_rows.append(_tick_row(round_num=rn, tick=start, steamid=sid,
                                       name=f"p{sid}", side="ct"))
            # At round end — CT alive in round 3 (a CT-loss save proxy test)
            alive_health = 100 if rn == 3 else 0
            tick_rows.append(_tick_row(round_num=rn, tick=end, steamid=sid,
                                       name=f"p{sid}", side="ct",
                                       health=alive_health))
    ticks = pl.DataFrame(tick_rows, schema=_empty_ticks().schema)

    kills = pl.DataFrame(
        [
            _kill_row(round_num=1, tick=400, event_id=1,
                      attacker_steamid=1, attacker_side="t", attacker_place="A Main",
                      victim_steamid=6, victim_side="ct"),
            _kill_row(round_num=2, tick=2900, event_id=2,
                      attacker_steamid=1, attacker_side="t", attacker_place="A Main",
                      victim_steamid=6, victim_side="ct"),
            _kill_row(round_num=3, tick=5400, event_id=3,
                      attacker_steamid=6, attacker_side="ct", attacker_place="CT Spawn",
                      victim_steamid=1, victim_side="t"),
            _kill_row(round_num=4, tick=7900, event_id=4,
                      attacker_steamid=2, attacker_side="t", attacker_place="A Main",
                      victim_steamid=6, victim_side="ct"),
            _kill_row(round_num=5, tick=10400, event_id=5,
                      attacker_steamid=6, attacker_side="ct", attacker_place="Ramp",
                      victim_steamid=1, victim_side="t"),
        ],
        schema=_empty_kills().schema,
    )

    # Grenades: T player 1 throws many smokes from TSpawn → BombsiteA (repeat setup)
    gren_rows: list[dict] = []
    eid = 1
    for rn, stick in ((1, 200), (2, 2700), (4, 7700)):
        gren_rows.extend(_grenade_traj(
            entity_id=eid, round_num=rn, grenade_type="CSmokeGrenade",
            thrower_steamid=1, thrower="p1", start_tick=stick, end_tick=stick + 60,
        ))
        eid += 1
    # Add player 2 smokes (different spot, less concentration)
    for rn, stick in ((1, 250), (4, 7750)):
        gren_rows.extend(_grenade_traj(
            entity_id=eid, round_num=rn, grenade_type="CSmokeGrenade",
            thrower_steamid=2, thrower="p2", start_tick=stick, end_tick=stick + 60,
        ))
        eid += 1
    # Add a flash
    gren_rows.extend(_grenade_traj(
        entity_id=eid, round_num=1, grenade_type="CFlashbang",
        thrower_steamid=3, thrower="p3", start_tick=300, end_tick=310,
    ))
    eid += 1
    # Molotov
    gren_rows.extend(_grenade_traj(
        entity_id=eid, round_num=2, grenade_type="CMolotovGrenade",
        thrower_steamid=3, thrower="p3", start_tick=3100, end_tick=3110,
    ))

    # Ensure thrower ticks exist (so throw-place lookup works)
    for r in gren_rows:
        if r["tick"] in {200, 250, 2700, 3100, 7700, 7750, 300}:
            tick_rows.append(_tick_row(
                round_num=r["round_num"], tick=r["tick"],
                steamid=r["thrower_steamid"], name=r["thrower"], side="t",
                place="TSpawn",
            ))
    ticks = pl.DataFrame(tick_rows, schema=_empty_ticks().schema)

    grenades = pl.DataFrame(gren_rows, schema=_empty_grenades().schema)

    return _FakeDemo(rounds=rounds, kills=kills, ticks=ticks, grenades=grenades)


# ---------------------------------------------------------------------------
# infer_team_rosters
# ---------------------------------------------------------------------------


class TestInferTeamRosters:
    """Team roster inference from first-round sides."""

    def test_splits_ten_players_five_each(self):
        """First-round T + CT sides yield two 5-player rosters."""
        demo = _basic_scenario_demo()
        t, ct = scouting.infer_team_rosters(demo)
        assert t == frozenset({1, 2, 3, 4, 5})
        assert ct == frozenset({6, 7, 8, 9, 10})

    def test_empty_demo_returns_empty_sets(self):
        """A demo with no ticks returns two empty frozensets."""
        t, ct = scouting.infer_team_rosters(_FakeDemo())
        assert t == frozenset()
        assert ct == frozenset()


# ---------------------------------------------------------------------------
# team_identity_summary
# ---------------------------------------------------------------------------


class TestTeamIdentitySummary:
    """The full identity report."""

    def test_returns_structured_report(self):
        """The report is a TeamIdentityReport dataclass with the documented blocks."""
        demo = _basic_scenario_demo()
        report = scouting.team_identity_summary(demo, team_label="team_a")
        assert isinstance(report, scouting.TeamIdentityReport)
        assert report.team_label == "team_a"
        assert report.t_side is not None
        assert report.ct_side is not None

    def test_is_deterministic(self):
        """Repeated composition gives equal reports."""
        demo = _basic_scenario_demo()
        r1 = scouting.team_identity_summary(demo)
        r2 = scouting.team_identity_summary(demo)
        assert r1.to_dict() == r2.to_dict()

    def test_t_side_plants_by_site_sums_to_total(self):
        """Without a roster, plants_by_site sees every planted round."""
        demo = _basic_scenario_demo()
        report = scouting.team_identity_summary(demo)
        assert report.t_side is not None
        total_plants = report.t_side.plants_by_site["plants"].sum()
        # 3 T-won plants (rounds 1, 2, 4) + 1 CT-won plant (round 5) = 4 total.
        assert total_plants == 4

    def test_roster_narrows_to_team_rounds(self):
        """A roster that never plays keeps the T-side report empty."""
        demo = _basic_scenario_demo()
        # An unseen steamid set yields zero matched rounds.
        report = scouting.team_identity_summary(demo, roster={999})
        assert report.t_side is not None
        assert report.t_side.round_count == 0

    def test_roster_filters_to_given_steamids(self):
        """Passing a roster narrows player-scoped blocks to those steamids."""
        demo = _basic_scenario_demo()
        full = scouting.team_identity_summary(demo)
        narrowed = scouting.team_identity_summary(demo, roster={1})
        # Top smoker with roster={1} is still player 1, but counts narrower.
        top_smoker_full = next(
            (kp for kp in full.key_players if kp.role == "top_smoker"), None
        )
        top_smoker_narrow = next(
            (kp for kp in narrowed.key_players if kp.role == "top_smoker"), None
        )
        assert top_smoker_full is not None
        assert top_smoker_narrow is not None
        assert top_smoker_narrow.value <= top_smoker_full.value


# ---------------------------------------------------------------------------
# opponent_scout_report
# ---------------------------------------------------------------------------


class TestOpponentScoutReport:
    """The scouting report view."""

    def test_has_three_sections(self):
        """core_tendencies / punishable_patterns / stable_strengths are present."""
        demo = _basic_scenario_demo()
        report = scouting.opponent_scout_report(demo, opponent_label="them")
        assert isinstance(report, scouting.OpponentScoutReport)
        assert set(report.core_tendencies.keys()) >= {
            "t_plants_by_site", "top_smoke_setups", "opening_duel_areas",
            "ct_utility_throw_places",
        }
        assert "repeatable_setups" in report.punishable_patterns
        assert "strong_setups" in report.stable_strengths

    def test_to_dict_is_json_ready(self):
        """to_dict returns a nested python object with DataFrames → list[dict]."""
        demo = _basic_scenario_demo()
        out = scouting.opponent_scout_report(demo).to_dict()
        assert isinstance(out, dict)
        assert isinstance(out["core_tendencies"]["t_plants_by_site"], list)

    def test_empty_demo_does_not_crash(self):
        """An empty demo produces a valid but mostly-empty report."""
        report = scouting.opponent_scout_report(_FakeDemo())
        assert report.round_count == 0
        assert report.core_tendencies["t_plants_by_site"].is_empty()
        assert report.key_players == []


# ---------------------------------------------------------------------------
# key_players
# ---------------------------------------------------------------------------


class TestKeyPlayers:
    """Heuristic key-player shortcuts."""

    def test_top_smoker_is_detected(self):
        """A player with most smokes is flagged as top_smoker."""
        demo = _basic_scenario_demo()
        players = scouting.key_players(demo)
        roles = {kp.role for kp in players}
        assert "top_smoker" in roles

    def test_top_utility_impact_is_detected(self):
        """Utility volume leader is flagged regardless of type."""
        demo = _basic_scenario_demo()
        players = scouting.key_players(demo)
        assert any(kp.role == "top_utility_impact" for kp in players)

    def test_empty_demo_returns_empty_list(self):
        """With nothing to measure, key_players returns []."""
        assert scouting.key_players(_FakeDemo()) == []


# ---------------------------------------------------------------------------
# repeatable_setups
# ---------------------------------------------------------------------------


class TestRepeatableSetups:
    """Setup repeat detection."""

    def test_returns_top_k_items(self):
        """Top-K is respected."""
        demo = _basic_scenario_demo()
        items = scouting.repeatable_setups(demo, top_k=2, side="t")
        assert len(items) <= 2
        assert all(isinstance(r, scouting.RepeatableSetup) for r in items)

    def test_empty_setups_returns_empty(self):
        """An empty demo yields no repeatable setups."""
        assert scouting.repeatable_setups(_FakeDemo()) == []

    def test_share_of_side_setups_is_computed(self):
        """share_of_side_setups is usage / total."""
        demo = _basic_scenario_demo()
        items = scouting.repeatable_setups(demo, side="t")
        # Total T setups ≤ 3 (one signature per round due to clustering)
        # Share must be in (0, 1]
        for r in items:
            assert 0.0 < r.share_of_side_setups <= 1.0


# ---------------------------------------------------------------------------
# report_red_flags
# ---------------------------------------------------------------------------


class TestReportRedFlags:
    """Red flag heuristics."""

    def test_one_site_bias_flag_fires(self):
        """When 3/3 plants land on A and plants >= min → one_site_bias flag."""
        demo = _basic_scenario_demo()
        flags = scouting.report_red_flags(demo)
        flag_types = {f.flag_type for f in flags}
        # 3 T plants all on A → plant share = 1.0 ≥ HIGH (0.88)
        assert "one_site_bias" in flag_types

    def test_severity_labelling(self):
        """Severity is one of low / medium / high."""
        demo = _basic_scenario_demo()
        flags = scouting.report_red_flags(demo)
        for f in flags:
            assert f.severity in {"low", "medium", "high"}
            assert isinstance(f.evidence, dict)

    def test_empty_demo_returns_empty_list(self):
        """No events → no flags."""
        assert scouting.report_red_flags(_FakeDemo()) == []


# ---------------------------------------------------------------------------
# Filter semantics
# ---------------------------------------------------------------------------


class TestFilters:
    """ScoutingFilter composition."""

    def test_side_filter_applied(self):
        """Setting side='t' narrows impact-events to T throwers."""
        demo = _basic_scenario_demo()
        narrowed = scouting.team_identity_summary(
            demo, filters=scouting.ScoutingFilter(side="t")
        )
        # All smokers should be T players
        for kp in narrowed.key_players:
            if kp.role == "top_smoker":
                assert kp.steamid in {1, 2, 3, 4, 5}

    def test_grenade_kind_filter(self):
        """Filtering grenade_type_kind='flash' keeps only flashes in impact."""
        demo = _basic_scenario_demo()
        report = scouting.team_identity_summary(
            demo, filters=scouting.ScoutingFilter(grenade_type_kind="flash")
        )
        by_type = report.utility["by_type"]
        if not by_type.is_empty():
            kinds = set(by_type["grenade_type_kind"].to_list())
            assert kinds <= {"flash"}

    def test_map_filter_does_not_match_returns_empty(self):
        """Filter on an unseen map name yields empty scope."""
        demo = _basic_scenario_demo()
        report = scouting.team_identity_summary(
            demo, filters=scouting.ScoutingFilter(map_name="de_nowhere")
        )
        assert report.utility["by_type"].is_empty()


# ---------------------------------------------------------------------------
# AWP integration fallback
# ---------------------------------------------------------------------------


class TestAwpFallback:
    """AWP block is optional and degrades gracefully."""

    def test_no_awp_summary_returns_none(self):
        """Without awp_summary argument the report's awp block is None."""
        demo = _basic_scenario_demo()
        report = scouting.team_identity_summary(demo)
        assert report.awp is None

    def test_primary_awper_detected_when_awp_summary_provided(self):
        """A synthetic awp_summary with one dominant player adds primary_awper."""
        demo = _basic_scenario_demo()
        awp_summary = pl.DataFrame(
            [
                {"steamid": 1, "name": "p1", "side": "t", "awp_kills": 8},
                {"steamid": 2, "name": "p2", "side": "t", "awp_kills": 1},
            ],
            schema={
                "steamid": pl.UInt64, "name": pl.Utf8, "side": pl.Utf8,
                "awp_kills": pl.Int64,
            },
        )
        report = scouting.team_identity_summary(demo, awp_summary=awp_summary)
        assert report.awp is not None
        assert report.awp.primary_awper is not None
        assert report.awp.primary_awper.steamid == 1


# ---------------------------------------------------------------------------
# Concentration / helpers
# ---------------------------------------------------------------------------


class TestHelpers:
    """Internal helpers are numerically sane."""

    def test_herfindahl_even_spread(self):
        """Evenly spread counts give ≈ 1/N."""
        val = scouting._herfindahl(pl.Series([1, 1, 1, 1]))
        assert val == pytest.approx(0.25)

    def test_herfindahl_one_bucket(self):
        """A single non-zero bucket gives 1.0."""
        val = scouting._herfindahl(pl.Series([10, 0, 0]))
        assert val == pytest.approx(1.0)

    def test_top_share(self):
        """Top share is max / total."""
        val = scouting._top_share(pl.Series([6, 2, 2]))
        assert val == pytest.approx(0.6)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Robustness against degenerate demos."""

    def test_demo_without_plants(self):
        """No plants → site_concentration = 0, no one_site_bias flag."""
        demo = _FakeDemo(
            rounds=pl.DataFrame(
                [_round_row(round_num=1, start=0, freeze_end=100, end=2000, winner="ct")],
                schema=_empty_rounds().schema,
            )
        )
        report = scouting.team_identity_summary(demo)
        assert report.t_side is not None
        assert report.t_side.plant_count == 0

    def test_demo_without_opening_duels(self):
        """No kills → opening_win_rate is None for both sides."""
        demo = _FakeDemo(
            rounds=pl.DataFrame(
                [_round_row(round_num=1, start=0, freeze_end=100, end=2000, winner="ct")],
                schema=_empty_rounds().schema,
            )
        )
        report = scouting.team_identity_summary(demo)
        assert report.t_side is not None
        assert report.t_side.opening_win_rate is None

    def test_demo_without_smoke_setups(self):
        """No smokes → no repeatable_setups items, no repeated_smoke_setup flag."""
        demo = _FakeDemo(
            rounds=pl.DataFrame(
                [_round_row(round_num=1, start=0, freeze_end=100, end=2000, winner="t",
                            bomb_plant=1000, bomb_site="A")],
                schema=_empty_rounds().schema,
            )
        )
        assert scouting.repeatable_setups(demo) == []
        flags = scouting.report_red_flags(demo)
        assert not any(f.flag_type == "repeated_smoke_setup" for f in flags)

    def test_to_dict_roundtrip(self):
        """to_dict produces fully JSON-serialisable output."""
        demo = _basic_scenario_demo()
        report = scouting.team_identity_summary(demo)
        as_dict = report.to_dict()
        # Should at least round-trip through json (handles dict/list/str/int/float/bool/None).
        json_str = json.dumps(as_dict, default=str)
        assert "team_label" in json_str
