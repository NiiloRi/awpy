"""Tests for :mod:`awpy.analytics` — the canonical analytics tables.

Each test builds a narrow ``_FakeDemo`` stub exposing just the
attributes the analytics function under test reads. The tests deliberately
avoid loading a real demo file so that the suite stays fast and hermetic.
"""

from __future__ import annotations

import polars as pl
import pytest

from awpy import analytics

# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


class _FakeDemo:
    """Minimal demo stand-in for analytics tests."""

    def __init__(
        self,
        *,
        rounds: pl.DataFrame | None = None,
        kills: pl.DataFrame | None = None,
        ticks: pl.DataFrame | None = None,
        grenades: pl.DataFrame | None = None,
        bomb: pl.DataFrame | None = None,
        header: dict | None = None,
    ) -> None:
        self.rounds = rounds if rounds is not None else _empty_rounds()
        self.kills = kills if kills is not None else _empty_kills()
        self.ticks = ticks if ticks is not None else _empty_ticks()
        self.grenades = grenades if grenades is not None else _empty_grenades()
        self.bomb = bomb if bomb is not None else _empty_bomb()
        self.header = header or {"map_name": "de_test"}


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


def _round(
    *,
    round_num: int,
    start: int,
    freeze_end: int,
    end: int,
    official_end: int | None = None,
    winner: str = "ct",
    reason: str = "ct_killed",
    bomb_plant: int | None = None,
    bomb_site: str = "not_planted",
) -> dict:
    return {
        "round_num": round_num,
        "start": start,
        "freeze_end": freeze_end,
        "end": end,
        "official_end": official_end if official_end is not None else end,
        "winner": winner,
        "reason": reason,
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
    victim_steamid: int,
    victim_side: str,
    attacker_name: str = "attacker",
    victim_name: str = "victim",
    weapon: str = "ak47",
) -> dict:
    return {
        "round_num": round_num,
        "tick": tick,
        "event_id": event_id,
        "attacker_steamid": attacker_steamid,
        "attacker_name": attacker_name,
        "attacker_side": attacker_side,
        "victim_steamid": victim_steamid,
        "victim_name": victim_name,
        "victim_side": victim_side,
        "weapon": weapon,
    }


def _tick_row(
    *,
    round_num: int,
    tick: int,
    steamid: int,
    name: str,
    side: str,
    place: str,
    x: float = 0.0,
    y: float = 0.0,
    z: float = 0.0,
    health: int = 100,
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
        "health": health,
    }


def _rounds_df(rows: list[dict]) -> pl.DataFrame:
    schema = _empty_rounds().schema
    return pl.DataFrame(rows, schema=schema)


def _kills_df(rows: list[dict]) -> pl.DataFrame:
    schema = _empty_kills().schema
    return pl.DataFrame(rows, schema=schema)


def _ticks_df(rows: list[dict]) -> pl.DataFrame:
    schema = _empty_ticks().schema
    return pl.DataFrame(rows, schema=schema)


# ---------------------------------------------------------------------------
# round_context
# ---------------------------------------------------------------------------


class TestRoundContext:
    """Per-round frame with winner / opening / plant status."""

    def test_empty_demo_returns_empty_schema(self):
        """No rounds → empty frame but with documented columns."""
        demo = _FakeDemo()
        ctx = analytics.round_context(demo)
        assert ctx.is_empty()
        for col in ("round_num", "winner", "opening_tick", "planted"):
            assert col in ctx.columns

    def test_plant_flag_is_derived(self):
        """``planted`` is True iff ``bomb_plant`` is non-null."""
        demo = _FakeDemo(
            rounds=_rounds_df(
                [
                    _round(round_num=1, start=0, freeze_end=100, end=1000, bomb_plant=400),
                    _round(round_num=2, start=1500, freeze_end=1600, end=2500, bomb_plant=None),
                ]
            )
        )
        ctx = analytics.round_context(demo).sort("round_num")
        assert ctx["planted"].to_list() == [True, False]

    def test_opening_columns_filled_from_first_kill(self):
        """The first kill by (tick, event_id) becomes the opening context."""
        demo = _FakeDemo(
            rounds=_rounds_df(
                [_round(round_num=1, start=0, freeze_end=100, end=1000)]
            ),
            kills=_kills_df(
                [
                    _kill_row(round_num=1, tick=300, event_id=1,
                              attacker_steamid=2, attacker_side="t",
                              victim_steamid=1, victim_side="ct", weapon="awp"),
                    _kill_row(round_num=1, tick=200, event_id=0,
                              attacker_steamid=1, attacker_side="ct",
                              victim_steamid=2, victim_side="t", weapon="ak47"),
                ]
            ),
        )
        row = analytics.round_context(demo).row(0, named=True)
        # The tick=200 kill is earlier → it is the opener.
        assert row["opening_tick"] == 200
        assert row["opening_attacker_steamid"] == 1
        assert row["opening_weapon"] == "ak47"

    def test_opening_null_when_no_kills(self):
        """Rounds with no kills have null opening columns but valid schema."""
        demo = _FakeDemo(
            rounds=_rounds_df(
                [_round(round_num=1, start=0, freeze_end=100, end=1000)]
            )
        )
        row = analytics.round_context(demo).row(0, named=True)
        assert row["opening_tick"] is None
        assert row["opening_weapon"] is None

    def test_round_economy_opt_in_attaches_buy_class(self):
        """Passing round_economy adds ct/t buy-class + equip value columns."""
        demo = _FakeDemo(
            rounds=_rounds_df(
                [_round(round_num=1, start=0, freeze_end=100, end=1000)]
            )
        )
        economy = pl.DataFrame(
            [
                {"round_num": 1, "side": "ct", "buy_class": "full_buy", "team_equip_value": 22000},
                {"round_num": 1, "side": "t", "buy_class": "eco", "team_equip_value": 2500},
            ]
        )
        ctx = analytics.round_context(demo, round_economy=economy)
        row = ctx.row(0, named=True)
        assert row["ct_buy_class"] == "full_buy"
        assert row["t_buy_class"] == "eco"
        assert row["ct_team_equip_value"] == 22000

    def test_is_deterministic(self):
        """Same demo → same output."""
        demo = _FakeDemo(
            rounds=_rounds_df(
                [
                    _round(round_num=1, start=0, freeze_end=100, end=1000, bomb_plant=400),
                    _round(round_num=2, start=1500, freeze_end=1600, end=2500),
                ]
            )
        )
        assert analytics.round_context(demo).equals(analytics.round_context(demo))


# ---------------------------------------------------------------------------
# player_presence
# ---------------------------------------------------------------------------


class TestPlayerPresence:
    """Per-tick per-player canonical presence frame."""

    def test_schema_columns(self):
        """All documented columns appear on the output."""
        demo = _FakeDemo(
            ticks=_ticks_df(
                [_tick_row(round_num=1, tick=200, steamid=1, name="a", side="ct", place="Ramp")]
            )
        )
        out = analytics.player_presence(demo)
        expected = (
            "round_num", "tick", "steamid", "name", "side",
            "X", "Y", "Z", "place", "health", "is_alive", "phase",
        )
        for col in expected:
            assert col in out.columns

    def test_is_alive_flag_from_health(self):
        """``is_alive = health > 0``."""
        demo = _FakeDemo(
            ticks=_ticks_df(
                [
                    _tick_row(round_num=1, tick=200, steamid=1, name="a", side="ct", place="Ramp", health=100),
                    _tick_row(round_num=1, tick=200, steamid=2, name="b", side="t", place="A", health=0),
                ]
            )
        )
        out = analytics.player_presence(demo).sort("steamid")
        assert out["is_alive"].to_list() == [True, False]

    def test_phase_tagging_opt_in(self):
        """Passing ``phases_df`` populates the ``phase`` column."""
        demo = _FakeDemo(
            ticks=_ticks_df(
                [_tick_row(round_num=1, tick=250, steamid=1, name="a", side="ct", place="Ramp")]
            )
        )
        phases = pl.DataFrame(
            [
                {"round_num": 1, "phase": "default", "start_tick": 100, "end_tick": 200},
                {"round_num": 1, "phase": "contact", "start_tick": 200, "end_tick": 400},
            ],
            schema={"round_num": pl.UInt32, "phase": pl.Utf8, "start_tick": pl.Int64, "end_tick": pl.Int64},
        )
        out = analytics.player_presence(demo, phases_df=phases)
        assert out["phase"].to_list() == ["contact"]

    def test_phase_null_when_phases_omitted(self):
        """Without ``phases_df``, the phase column is null for every row."""
        demo = _FakeDemo(
            ticks=_ticks_df(
                [_tick_row(round_num=1, tick=250, steamid=1, name="a", side="ct", place="Ramp")]
            )
        )
        out = analytics.player_presence(demo)
        assert out["phase"].to_list() == [None]

    def test_is_deterministic(self):
        """Same demo → same player-presence output across runs."""
        demo = _FakeDemo(
            ticks=_ticks_df(
                [_tick_row(round_num=1, tick=200, steamid=1, name="a", side="ct", place="Ramp")]
            )
        )
        assert analytics.player_presence(demo).equals(analytics.player_presence(demo))

    def test_empty_demo_returns_empty(self):
        """No ticks → empty frame but with the documented schema."""
        demo = _FakeDemo()
        out = analytics.player_presence(demo)
        assert out.is_empty()
        assert "is_alive" in out.columns


# ---------------------------------------------------------------------------
# team_presence
# ---------------------------------------------------------------------------


class TestTeamPresence:
    """Team occupancy per (round, tick, side, place)."""

    def test_counts_unique_players_per_cell(self):
        """3 CT in Heaven at tick 200 → player_count = 3."""
        demo = _FakeDemo(
            ticks=_ticks_df(
                [
                    _tick_row(round_num=1, tick=200, steamid=1, name="a", side="ct", place="Heaven"),
                    _tick_row(round_num=1, tick=200, steamid=2, name="b", side="ct", place="Heaven"),
                    _tick_row(round_num=1, tick=200, steamid=3, name="c", side="ct", place="Heaven"),
                    _tick_row(round_num=1, tick=200, steamid=4, name="d", side="t", place="A"),
                ]
            )
        )
        out = analytics.team_presence(demo).sort(["side", "place"])
        ct_row = out.filter((pl.col("side") == "ct") & (pl.col("place") == "Heaven")).row(0, named=True)
        t_row = out.filter((pl.col("side") == "t") & (pl.col("place") == "A")).row(0, named=True)
        assert ct_row["player_count"] == 3
        assert t_row["player_count"] == 1

    def test_dead_players_are_excluded(self):
        """A dead player (health=0) is not part of the count."""
        demo = _FakeDemo(
            ticks=_ticks_df(
                [
                    _tick_row(round_num=1, tick=200, steamid=1, name="a", side="ct", place="Ramp", health=100),
                    _tick_row(round_num=1, tick=200, steamid=2, name="b", side="ct", place="Ramp", health=0),
                ]
            )
        )
        row = analytics.team_presence(demo).row(0, named=True)
        assert row["player_count"] == 1

    def test_null_place_rows_are_dropped(self):
        """Callout-less ticks don't contribute to team occupancy cells."""
        demo = _FakeDemo(
            ticks=_ticks_df(
                [
                    _tick_row(round_num=1, tick=200, steamid=1, name="a", side="ct", place=None),
                    _tick_row(round_num=1, tick=200, steamid=2, name="b", side="ct", place="Ramp"),
                ]
            )
        )
        out = analytics.team_presence(demo)
        assert out.height == 1

    def test_does_not_bleed_across_rounds(self):
        """Ticks in round 1 don't pollute round 2's cells."""
        demo = _FakeDemo(
            ticks=_ticks_df(
                [
                    _tick_row(round_num=1, tick=200, steamid=1, name="a", side="ct", place="Ramp"),
                    _tick_row(round_num=2, tick=1500, steamid=1, name="a", side="ct", place="Ramp"),
                ]
            )
        )
        out = analytics.team_presence(demo).sort("round_num")
        assert out["round_num"].to_list() == [1, 2]


# ---------------------------------------------------------------------------
# opening_duels
# ---------------------------------------------------------------------------


class TestOpeningDuels:
    """One row per round describing the first kill."""

    def test_one_row_per_round_with_kills(self):
        """Two rounds with one kill each → two rows."""
        demo = _FakeDemo(
            kills=_kills_df(
                [
                    _kill_row(round_num=1, tick=200, event_id=0, attacker_steamid=1, attacker_side="ct",
                              victim_steamid=2, victim_side="t"),
                    _kill_row(round_num=1, tick=300, event_id=1, attacker_steamid=3, attacker_side="t",
                              victim_steamid=4, victim_side="ct"),
                    _kill_row(round_num=2, tick=2000, event_id=2, attacker_steamid=5, attacker_side="t",
                              victim_steamid=6, victim_side="ct"),
                ]
            )
        )
        out = analytics.opening_duels(demo).sort("round_num")
        assert out.height == 2
        assert out.row(0, named=True)["tick"] == 200  # earlier tick wins
        assert out.row(1, named=True)["tick"] == 2000

    def test_phase_tagging_opt_in(self):
        """A supplied ``phases_df`` annotates the duel with the matching phase."""
        demo = _FakeDemo(
            kills=_kills_df(
                [
                    _kill_row(round_num=1, tick=250, event_id=0, attacker_steamid=1, attacker_side="ct",
                              victim_steamid=2, victim_side="t"),
                ]
            )
        )
        phases = pl.DataFrame(
            [
                {"round_num": 1, "phase": "default", "start_tick": 100, "end_tick": 200},
                {"round_num": 1, "phase": "contact", "start_tick": 200, "end_tick": 400},
            ],
            schema={"round_num": pl.UInt32, "phase": pl.Utf8, "start_tick": pl.Int64, "end_tick": pl.Int64},
        )
        out = analytics.opening_duels(demo, phases_df=phases)
        assert out["phase"].to_list() == ["contact"]

    def test_empty_kills_returns_empty_schema(self):
        """No kills → empty frame but with the documented schema."""
        demo = _FakeDemo()
        out = analytics.opening_duels(demo)
        assert out.is_empty()
        assert "attacker_steamid" in out.columns

    def test_is_deterministic(self):
        """Same demo → same opening-duels output."""
        demo = _FakeDemo(
            kills=_kills_df(
                [
                    _kill_row(round_num=1, tick=200, event_id=0, attacker_steamid=1, attacker_side="ct",
                              victim_steamid=2, victim_side="t"),
                ]
            )
        )
        assert analytics.opening_duels(demo).equals(analytics.opening_duels(demo))


# ---------------------------------------------------------------------------
# grenade_events_enriched
# ---------------------------------------------------------------------------


class TestGrenadeEventsEnriched:
    """One row per thrown grenade with throw/land context."""

    def _grenade_rows(self, rows: list[dict]) -> pl.DataFrame:
        schema = _empty_grenades().schema
        return pl.DataFrame(rows, schema=schema)

    def test_aggregates_trajectory_to_one_row(self):
        """Three trajectory rows for one grenade → one aggregated row."""
        gr = self._grenade_rows(
            [
                {"event_id": 0, "thrower_steamid": 1, "thrower": "a", "grenade_type": "smoke",
                 "tick": 100, "X": 10.0, "Y": 20.0, "Z": 30.0, "entity_id": 99, "round_num": 1},
                {"event_id": 1, "thrower_steamid": 1, "thrower": "a", "grenade_type": "smoke",
                 "tick": 150, "X": 50.0, "Y": 60.0, "Z": 70.0, "entity_id": 99, "round_num": 1},
                {"event_id": 2, "thrower_steamid": 1, "thrower": "a", "grenade_type": "smoke",
                 "tick": 200, "X": 90.0, "Y": 95.0, "Z": 99.0, "entity_id": 99, "round_num": 1},
            ]
        )
        ticks = _ticks_df(
            [_tick_row(round_num=1, tick=100, steamid=1, name="a", side="ct", place="Ramp")]
        )
        demo = _FakeDemo(grenades=gr, ticks=ticks)
        out = analytics.grenade_events_enriched(demo)
        assert out.height == 1
        row = out.row(0, named=True)
        assert row["start_tick"] == 100
        assert row["end_tick"] == 200
        assert row["start_X"] == 10.0
        assert row["end_X"] == 90.0
        assert row["thrower_side"] == "ct"
        assert row["thrower_place"] == "Ramp"
        assert row["thrower_name"] == "a"

    def test_multiple_grenades_split_by_entity(self):
        """Two entity_ids → two rows."""
        gr = self._grenade_rows(
            [
                {"event_id": 0, "thrower_steamid": 1, "thrower": "a", "grenade_type": "smoke",
                 "tick": 100, "X": 0.0, "Y": 0.0, "Z": 0.0, "entity_id": 99, "round_num": 1},
                {"event_id": 1, "thrower_steamid": 2, "thrower": "b", "grenade_type": "flash",
                 "tick": 120, "X": 0.0, "Y": 0.0, "Z": 0.0, "entity_id": 100, "round_num": 1},
            ]
        )
        demo = _FakeDemo(grenades=gr)
        out = analytics.grenade_events_enriched(demo)
        assert out.height == 2
        assert set(out["grenade_type"].to_list()) == {"smoke", "flash"}

    def test_empty_grenades_returns_empty_schema(self):
        """No grenades → empty frame but with the documented schema."""
        demo = _FakeDemo()
        out = analytics.grenade_events_enriched(demo)
        assert out.is_empty()
        assert "thrower_side" in out.columns


# ---------------------------------------------------------------------------
# bomb_timeline
# ---------------------------------------------------------------------------


class TestBombTimeline:
    """Canonical bomb timeline ordered by tick."""

    def _bomb_rows(self, rows: list[dict]) -> pl.DataFrame:
        schema = _empty_bomb().schema
        return pl.DataFrame(rows, schema=schema)

    def test_events_are_ordered_by_tick(self):
        """The timeline is sorted by (round_num, tick, event_id)."""
        bomb = self._bomb_rows(
            [
                {"event_id": 1, "tick": 500, "event": "plant", "X": 0.0, "Y": 0.0, "Z": 0.0,
                 "steamid": 1, "name": "a", "bombsite": "A", "round_num": 1},
                {"event_id": 0, "tick": 300, "event": "pickup", "X": 0.0, "Y": 0.0, "Z": 0.0,
                 "steamid": 1, "name": "a", "bombsite": None, "round_num": 1},
                {"event_id": 2, "tick": 800, "event": "detonate", "X": 0.0, "Y": 0.0, "Z": 0.0,
                 "steamid": 1, "name": "a", "bombsite": None, "round_num": 1},
            ]
        )
        demo = _FakeDemo(bomb=bomb)
        out = analytics.bomb_timeline(demo)
        assert out["event"].to_list() == ["pickup", "plant", "detonate"]
        assert out["tick"].to_list() == [300, 500, 800]

    def test_phase_tagging_opt_in(self):
        """Phase annotation carries through for bomb events."""
        bomb = self._bomb_rows(
            [
                {"event_id": 0, "tick": 500, "event": "plant", "X": 0.0, "Y": 0.0, "Z": 0.0,
                 "steamid": 1, "name": "a", "bombsite": "A", "round_num": 1},
            ]
        )
        demo = _FakeDemo(bomb=bomb)
        phases = pl.DataFrame(
            [{"round_num": 1, "phase": "post_plant", "start_tick": 500, "end_tick": 1000}],
            schema={"round_num": pl.UInt32, "phase": pl.Utf8, "start_tick": pl.Int64, "end_tick": pl.Int64},
        )
        out = analytics.bomb_timeline(demo, phases_df=phases)
        assert out["phase"].to_list() == ["post_plant"]

    def test_empty_bomb_returns_empty_schema(self):
        """No bomb events → empty frame but with the documented schema."""
        demo = _FakeDemo()
        out = analytics.bomb_timeline(demo)
        assert out.is_empty()
        assert "bombsite" in out.columns


# ---------------------------------------------------------------------------
# heatmap_points
# ---------------------------------------------------------------------------


class TestHeatmapPoints:
    """Per-tick position points for heatmap building."""

    def test_map_name_appears(self):
        """The map name from the demo header is tagged onto every point."""
        demo = _FakeDemo(
            ticks=_ticks_df(
                [_tick_row(round_num=1, tick=200, steamid=1, name="a", side="ct", place="Ramp")]
            ),
            header={"map_name": "de_mirage"},
        )
        out = analytics.heatmap_points(demo)
        assert out["map_name"].to_list() == ["de_mirage"]

    def test_dead_players_are_excluded(self):
        """Heatmap points must only contain alive players."""
        demo = _FakeDemo(
            ticks=_ticks_df(
                [
                    _tick_row(round_num=1, tick=200, steamid=1, name="a", side="ct", place="Ramp", health=100),
                    _tick_row(round_num=1, tick=200, steamid=2, name="b", side="t", place="A", health=0),
                ]
            )
        )
        out = analytics.heatmap_points(demo)
        assert out.height == 1
        assert out["steamid"].to_list() == [1]

    def test_schema_contains_map_and_coords(self):
        """The documented columns (``map_name`` + position + place) are all present."""
        demo = _FakeDemo(
            ticks=_ticks_df(
                [_tick_row(round_num=1, tick=200, steamid=1, name="a", side="ct", place="Ramp")]
            ),
        )
        out = analytics.heatmap_points(demo)
        for col in ("map_name", "round_num", "tick", "steamid", "X", "Y", "Z", "place"):
            assert col in out.columns

    def test_reuses_precomputed_presence(self):
        """Passing a pre-computed presence frame yields the same output."""
        demo = _FakeDemo(
            ticks=_ticks_df(
                [_tick_row(round_num=1, tick=200, steamid=1, name="a", side="ct", place="Ramp")]
            ),
        )
        presence = analytics.player_presence(demo)
        with_precomputed = analytics.heatmap_points(demo, presence=presence)
        without_precomputed = analytics.heatmap_points(demo)
        assert with_precomputed.equals(without_precomputed)

    def test_empty_ticks_returns_empty_with_schema(self):
        """No ticks → empty frame but the ``map_name`` column is still there."""
        demo = _FakeDemo()
        out = analytics.heatmap_points(demo)
        assert out.is_empty()
        assert "map_name" in out.columns


# ---------------------------------------------------------------------------
# Module exports
# ---------------------------------------------------------------------------


class TestModuleExports:
    """The public function names are all importable from ``awpy.analytics``."""

    @pytest.mark.parametrize("name", [
        "round_context",
        "player_presence",
        "team_presence",
        "opening_duels",
        "grenade_events_enriched",
        "bomb_timeline",
        "heatmap_points",
    ])
    def test_callable(self, name: str):
        """Every canonical analytics function is a callable symbol."""
        assert callable(getattr(analytics, name))


# ---------------------------------------------------------------------------
# Smoke setup layer
# ---------------------------------------------------------------------------


def _grenade_df(rows: list[dict]) -> pl.DataFrame:
    schema = _empty_grenades().schema
    return pl.DataFrame(rows, schema=schema)


def _grenade_traj_row(
    *,
    entity_id: int,
    tick: int,
    thrower_steamid: int,
    thrower: str,
    grenade_type: str,
    round_num: int,
    x: float = 0.0,
    y: float = 0.0,
    z: float = 0.0,
    event_id: int = 0,
) -> dict:
    return {
        "event_id": event_id,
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


class _FakeDemoWithTickrate(_FakeDemo):
    """A fake demo that also exposes ``tickrate`` — smoke_setups reads it."""

    def __init__(self, *, tickrate: int = 64, **kwargs: pl.DataFrame | dict | None) -> None:
        super().__init__(**kwargs)
        self.tickrate = tickrate


class TestGrenadeExtensions:
    """New additive columns on ``grenade_events_enriched``."""

    def test_landing_place_picks_nearest_player_at_end_tick(self):
        """Landing callout comes from the closest player's place at end_tick."""
        gr = _grenade_df(
            [
                _grenade_traj_row(entity_id=99, tick=100, thrower_steamid=1, thrower="a",
                                  grenade_type="CSmokeGrenade", round_num=1,
                                  x=0.0, y=0.0, z=0.0, event_id=0),
                _grenade_traj_row(entity_id=99, tick=200, thrower_steamid=1, thrower="a",
                                  grenade_type="CSmokeGrenade", round_num=1,
                                  x=500.0, y=500.0, z=0.0, event_id=1),
            ]
        )
        ticks = _ticks_df(
            [
                # Thrower at throw tick 100 in "Banana".
                _tick_row(round_num=1, tick=100, steamid=1, name="a", side="t", place="Banana",
                          x=0.0, y=0.0, z=0.0),
                # Two players at end tick 200; the closer one decides the landing_place.
                _tick_row(round_num=1, tick=200, steamid=2, name="b", side="ct", place="A Site",
                          x=510.0, y=505.0, z=0.0),
                _tick_row(round_num=1, tick=200, steamid=3, name="c", side="ct", place="Heaven",
                          x=2000.0, y=2000.0, z=2000.0),
            ]
        )
        demo = _FakeDemoWithTickrate(grenades=gr, ticks=ticks)
        enriched = analytics.grenade_events_enriched(demo)
        row = enriched.row(0, named=True)
        assert row["landing_place"] == "A Site"
        assert row["thrower_place"] == "Banana"

    def test_landing_place_null_when_no_player_within_distance(self):
        """No player within the distance threshold → landing_place is null."""
        gr = _grenade_df(
            [
                _grenade_traj_row(entity_id=99, tick=100, thrower_steamid=1, thrower="a",
                                  grenade_type="CSmokeGrenade", round_num=1, event_id=0),
                _grenade_traj_row(entity_id=99, tick=200, thrower_steamid=1, thrower="a",
                                  grenade_type="CSmokeGrenade", round_num=1,
                                  x=10000.0, y=10000.0, z=10000.0, event_id=1),
            ]
        )
        ticks = _ticks_df(
            [
                _tick_row(round_num=1, tick=100, steamid=1, name="a", side="t", place="Banana"),
                _tick_row(round_num=1, tick=200, steamid=2, name="b", side="ct", place="A Site",
                          x=0.0, y=0.0, z=0.0),
            ]
        )
        demo = _FakeDemoWithTickrate(grenades=gr, ticks=ticks)
        enriched = analytics.grenade_events_enriched(demo)
        assert enriched.row(0, named=True)["landing_place"] is None

    def test_throw_and_landing_aliases_match_start_and_end(self):
        """``throw_*`` / ``landing_*`` columns mirror ``start_*`` / ``end_*``."""
        gr = _grenade_df(
            [
                _grenade_traj_row(entity_id=99, tick=100, thrower_steamid=1, thrower="a",
                                  grenade_type="CSmokeGrenade", round_num=1,
                                  x=1.0, y=2.0, z=3.0, event_id=0),
                _grenade_traj_row(entity_id=99, tick=200, thrower_steamid=1, thrower="a",
                                  grenade_type="CSmokeGrenade", round_num=1,
                                  x=10.0, y=20.0, z=30.0, event_id=1),
            ]
        )
        demo = _FakeDemoWithTickrate(grenades=gr)
        row = analytics.grenade_events_enriched(demo).row(0, named=True)
        assert row["throw_X"] == row["start_X"]
        assert row["throw_Y"] == row["start_Y"]
        assert row["throw_Z"] == row["start_Z"]
        assert row["landing_X"] == row["end_X"]
        assert row["landing_Y"] == row["end_Y"]
        assert row["landing_Z"] == row["end_Z"]

    def test_map_name_attached_from_header(self):
        """``map_name`` from the demo header shows up on every enriched row."""
        gr = _grenade_df(
            [
                _grenade_traj_row(entity_id=99, tick=100, thrower_steamid=1, thrower="a",
                                  grenade_type="CSmokeGrenade", round_num=1, event_id=0),
            ]
        )
        demo = _FakeDemoWithTickrate(grenades=gr, header={"map_name": "de_mirage"})
        out = analytics.grenade_events_enriched(demo)
        assert out["map_name"].to_list() == ["de_mirage"]

    def test_other_grenade_types_survive(self):
        """Non-smoke grenade types keep their entity rows (source→landing works)."""
        gr = _grenade_df(
            [
                _grenade_traj_row(entity_id=1, tick=100, thrower_steamid=1, thrower="a",
                                  grenade_type="CMolotovGrenade", round_num=1, event_id=0),
                _grenade_traj_row(entity_id=2, tick=110, thrower_steamid=1, thrower="a",
                                  grenade_type="CFlashbang", round_num=1, event_id=1),
                _grenade_traj_row(entity_id=3, tick=120, thrower_steamid=1, thrower="a",
                                  grenade_type="CHEGrenade", round_num=1, event_id=2),
            ]
        )
        demo = _FakeDemoWithTickrate(grenades=gr)
        out = analytics.grenade_events_enriched(demo)
        assert out.height == 3
        for col in ("landing_place", "landing_X", "landing_Y", "landing_Z", "throw_X"):
            assert col in out.columns


def _smoke_traj(entity_id: int, t0: int, t1: int, steamid: int, name: str,
                _place: str, landing_xyz: tuple[float, float, float],
                round_num: int = 1) -> list[dict]:
    """Two trajectory rows per smoke — start at origin, end at landing_xyz.

    ``_place`` is accepted for caller ergonomics (matches the tuple shape
    used by :func:`_smoke_demo`) but is unused inside the helper — the
    thrower's callout is set from the ticks frame, not from the grenade
    trajectory.
    """
    return [
        _grenade_traj_row(
            entity_id=entity_id, tick=t0, thrower_steamid=steamid, thrower=name,
            grenade_type="CSmokeGrenade", round_num=round_num, x=0.0, y=0.0, z=0.0,
            event_id=entity_id * 2,
        ),
        _grenade_traj_row(
            entity_id=entity_id, tick=t1, thrower_steamid=steamid, thrower=name,
            grenade_type="CSmokeGrenade", round_num=round_num,
            x=landing_xyz[0], y=landing_xyz[1], z=landing_xyz[2],
            event_id=entity_id * 2 + 1,
        ),
    ]


def _smoke_demo(
    smokes: list[tuple[int, int, int, int, str, str, tuple[float, float, float]]],
    ticks_rows: list[dict] | None = None,
    round_num: int = 1,
    side: str = "t",
    header: dict | None = None,
) -> _FakeDemoWithTickrate:
    """Compact demo builder for smoke-setup tests.

    ``smokes`` is a list of
    ``(entity_id, t0, t1, steamid, name, source_place, landing_xyz)``.
    All throwers are placed at ``source_place`` at ``t0`` and a probe
    player at each landing at ``t1`` so ``landing_place`` can be
    attributed. Probe ``place`` is keyed on the landing coordinate
    triple, so two smokes that land at the same (x, y, z) produce the
    same landing callout (independent of entity_id).
    """
    def _probe_place(lx: float, ly: float, lz: float) -> str:
        return f"land_{int(lx)}_{int(ly)}_{int(lz)}"

    gr_rows = []
    tr = []
    used_probe_tick_keys: set[tuple[int, int]] = set()
    for (entity_id, t0, t1, steamid, name, src, (lx, ly, lz)) in smokes:
        gr_rows += _smoke_traj(entity_id, t0, t1, steamid, name, src, (lx, ly, lz), round_num)
        # Thrower at source_place at t0 (idempotent across multiple smokes from same thrower).
        tr.append(_tick_row(round_num=round_num, tick=t0, steamid=steamid, name=name,
                             side=side, place=src, x=0.0, y=0.0, z=0.0))
        # Probe at landing. Place name is derived from the landing
        # coordinate triple so identical landings → identical callout.
        # Probe steamid is keyed on the coord triple too, so identical
        # landings share one probe row per tick.
        probe_steamid = 1000 + abs(hash((int(lx), int(ly), int(lz)))) % 1000
        if (t1, probe_steamid) not in used_probe_tick_keys:
            tr.append(_tick_row(
                round_num=round_num, tick=t1, steamid=probe_steamid,
                name=f"probe_{probe_steamid}", side="ct",
                place=_probe_place(lx, ly, lz), x=lx, y=ly, z=lz,
            ))
            used_probe_tick_keys.add((t1, probe_steamid))
    if ticks_rows:
        tr += ticks_rows
    return _FakeDemoWithTickrate(
        grenades=_grenade_df(gr_rows),
        ticks=_ticks_df(tr),
        header=header or {"map_name": "de_ancient"},
    )


class TestSmokeSetups:
    """Temporal-window grouping of smokes into setups."""

    def test_single_smoke_is_its_own_setup(self):
        """One smoke in a round → one setup with smoke_count=1."""
        demo = _smoke_demo([(99, 100, 200, 1, "a", "Banana", (500.0, 0.0, 0.0))])
        out = analytics.smoke_setups(demo)
        assert out.height == 1
        row = out.row(0, named=True)
        assert row["smoke_count"] == 1
        assert row["source_places"] == ["Banana"]

    def test_tight_smokes_cluster_into_one_setup(self):
        """Two smokes 1 second apart (< 5s window) → one setup, count=2."""
        demo = _smoke_demo(
            [
                (1, 100, 200, 1, "a", "Banana", (500.0, 0.0, 0.0)),
                (2, 150, 250, 1, "a", "Banana", (600.0, 0.0, 0.0)),
            ]
        )
        out = analytics.smoke_setups(demo)
        assert out.height == 1
        assert out.row(0, named=True)["smoke_count"] == 2

    def test_far_apart_smokes_form_two_setups(self):
        """Two smokes 10 seconds apart (> 5s window) → two setups."""
        # tickrate=64; window=5s → 320 ticks; separation = 400 > window
        demo = _smoke_demo(
            [
                (1, 100, 200, 1, "a", "Banana", (500.0, 0.0, 0.0)),
                (2, 600, 700, 1, "a", "Banana", (600.0, 0.0, 0.0)),
            ]
        )
        out = analytics.smoke_setups(demo)
        assert out.height == 2

    def test_different_rounds_never_merge(self):
        """Round boundary always breaks clustering."""
        demo = _smoke_demo(
            [
                (1, 100, 200, 1, "a", "Banana", (500.0, 0.0, 0.0)),
                (2, 150, 250, 1, "a", "Banana", (600.0, 0.0, 0.0)),
            ],
        )
        # Add second round as separate grenades
        gr_round2 = _smoke_traj(3, 1000, 1100, 1, "a", "Banana", (700.0, 0.0, 0.0), round_num=2)
        ticks_round2 = [
            _tick_row(round_num=2, tick=1000, steamid=1, name="a", side="t", place="Banana"),
            _tick_row(round_num=2, tick=1100, steamid=200, name="probe", side="ct",
                      place="land_far", x=700.0, y=0.0, z=0.0),
        ]
        combined_gr = pl.concat([demo.grenades, _grenade_df(gr_round2)])
        combined_ticks = pl.concat([demo.ticks, _ticks_df(ticks_round2)])
        combined = _FakeDemoWithTickrate(grenades=combined_gr, ticks=combined_ticks)
        out = analytics.smoke_setups(combined)
        assert out.height == 2
        assert set(out["round_num"].to_list()) == {1, 2}

    def test_setup_signature_is_deterministic(self):
        """Repeated calls on the same demo produce identical signatures."""
        demo = _smoke_demo([(99, 100, 200, 1, "a", "Banana", (500.0, 0.0, 0.0))])
        a = analytics.smoke_setups(demo)
        b = analytics.smoke_setups(demo)
        assert a["setup_signature"].to_list() == b["setup_signature"].to_list()

    def test_same_landings_produce_same_signature(self):
        """Two setups with the same landing_places set get identical signatures."""
        demo_a = _smoke_demo([(1, 100, 200, 1, "a", "Banana", (500.0, 0.0, 0.0))])
        demo_b = _smoke_demo([(2, 300, 400, 1, "a", "Banana", (500.0, 0.0, 0.0))])
        sig_a = analytics.smoke_setups(demo_a).row(0, named=True)["setup_signature"]
        sig_b = analytics.smoke_setups(demo_b).row(0, named=True)["setup_signature"]
        assert sig_a == sig_b

    def test_different_landings_produce_different_signatures(self):
        """Different landing places → different signatures (no collision)."""
        demo_a = _smoke_demo([(1, 100, 200, 1, "a", "Banana", (500.0, 0.0, 0.0))])
        demo_b = _smoke_demo([(1, 100, 200, 1, "a", "Banana", (8000.0, 0.0, 0.0))])
        sig_a = analytics.smoke_setups(demo_a).row(0, named=True)["setup_signature"]
        sig_b = analytics.smoke_setups(demo_b).row(0, named=True)["setup_signature"]
        assert sig_a != sig_b

    def test_landing_places_list_is_sorted(self):
        """Setup signature lists are alphabetically canonical."""
        demo = _smoke_demo(
            [
                (1, 100, 200, 1, "a", "Banana", (500.0, 0.0, 0.0)),
                (2, 150, 250, 1, "a", "Banana", (600.0, 0.0, 0.0)),
            ]
        )
        landings = analytics.smoke_setups(demo).row(0, named=True)["landing_places"]
        assert landings == sorted(landings)

    def test_missing_phase_renders_empty_in_signature(self):
        """When phase is null, the signature includes an empty phase slot."""
        demo = _smoke_demo([(99, 100, 200, 1, "a", "Banana", (500.0, 0.0, 0.0))])
        out = analytics.smoke_setups(demo)
        sig = out.row(0, named=True)["setup_signature"]
        # phase is null → empty between the two pipes around phase.
        assert "||" in sig

    def test_empty_grenades_returns_empty_schema(self):
        """No grenades → empty setup frame with the full schema."""
        demo = _FakeDemoWithTickrate()
        out = analytics.smoke_setups(demo)
        assert out.is_empty()
        for col in ("round_num", "side", "phase", "setup_signature", "landing_places"):
            assert col in out.columns

    def test_non_smoke_grenade_types_ignored(self):
        """Flashes and HEs don't land in smoke_setups output."""
        gr = _grenade_df(
            [
                _grenade_traj_row(entity_id=1, tick=100, thrower_steamid=1, thrower="a",
                                  grenade_type="CFlashbang", round_num=1, event_id=0),
                _grenade_traj_row(entity_id=2, tick=110, thrower_steamid=1, thrower="a",
                                  grenade_type="CHEGrenade", round_num=1, event_id=1),
            ]
        )
        demo = _FakeDemoWithTickrate(grenades=gr)
        out = analytics.smoke_setups(demo)
        assert out.is_empty()


class TestSmokeSetupSummary:
    """Aggregation across setups — most common signatures."""

    def test_same_signature_aggregates_usage(self):
        """Two rounds with the same signature → usage_count=2."""
        # Round 1 + round 2 both throw a single smoke to "land_1".
        gr = _grenade_df(
            _smoke_traj(1, 100, 200, 1, "a", "Banana", (500.0, 0.0, 0.0), round_num=1)
            + _smoke_traj(2, 2000, 2100, 1, "a", "Banana", (500.0, 0.0, 0.0), round_num=2)
        )
        ticks = _ticks_df(
            [
                _tick_row(round_num=1, tick=100, steamid=1, name="a", side="t", place="Banana"),
                _tick_row(round_num=1, tick=200, steamid=10, name="p1", side="ct", place="A Site",
                          x=500.0, y=0.0, z=0.0),
                _tick_row(round_num=2, tick=2000, steamid=1, name="a", side="t", place="Banana"),
                _tick_row(round_num=2, tick=2100, steamid=10, name="p1", side="ct", place="A Site",
                          x=500.0, y=0.0, z=0.0),
            ]
        )
        demo = _FakeDemoWithTickrate(grenades=gr, ticks=ticks)
        setups = analytics.smoke_setups(demo)
        summary = analytics.smoke_setup_summary(demo, setups=setups)
        assert summary.height == 1
        assert summary.row(0, named=True)["usage_count"] == 2

    def test_round_ctx_attaches_rounds_won(self):
        """Passing round_ctx surfaces ``rounds_won`` per signature."""
        gr = _grenade_df(
            _smoke_traj(1, 100, 200, 1, "a", "Banana", (500.0, 0.0, 0.0), round_num=1)
        )
        ticks = _ticks_df(
            [
                _tick_row(round_num=1, tick=100, steamid=1, name="a", side="t", place="Banana"),
                _tick_row(round_num=1, tick=200, steamid=10, name="p", side="ct", place="A Site",
                          x=500.0, y=0.0, z=0.0),
            ]
        )
        rounds = _rounds_df(
            [_round(round_num=1, start=0, freeze_end=50, end=300, winner="t")]
        )
        demo = _FakeDemoWithTickrate(grenades=gr, ticks=ticks, rounds=rounds)
        rc = analytics.round_context(demo)
        summary = analytics.smoke_setup_summary(demo, round_ctx=rc)
        assert summary.row(0, named=True)["rounds_won"] == 1
        assert summary.row(0, named=True)["rounds_played"] == 1

    def test_without_round_ctx_win_columns_are_null(self):
        """Without a round_context, win-outcome columns stay null (no lying)."""
        gr = _grenade_df(
            _smoke_traj(1, 100, 200, 1, "a", "Banana", (500.0, 0.0, 0.0), round_num=1)
        )
        ticks = _ticks_df(
            [
                _tick_row(round_num=1, tick=100, steamid=1, name="a", side="t", place="Banana"),
                _tick_row(round_num=1, tick=200, steamid=10, name="p", side="ct", place="A Site",
                          x=500.0, y=0.0, z=0.0),
            ]
        )
        demo = _FakeDemoWithTickrate(grenades=gr, ticks=ticks)
        summary = analytics.smoke_setup_summary(demo)
        # No round_ctx → rounds_won / rounds_played null.
        row = summary.row(0, named=True)
        assert row["rounds_won"] is None
        assert row["rounds_played"] is None

    def test_empty_setups_returns_empty_schema(self):
        """No setups → empty summary frame with documented columns."""
        demo = _FakeDemoWithTickrate()
        summary = analytics.smoke_setup_summary(demo)
        assert summary.is_empty()
        for col in ("map_name", "setup_signature", "usage_count", "rounds_won"):
            assert col in summary.columns


class TestSmokeSetupCalloutBreakdown:
    """Per-smoke source→landing pair frequency."""

    def test_counts_source_landing_pairs(self):
        """Two smokes from Banana → Land both count into the same cell."""
        gr = _grenade_df(
            _smoke_traj(1, 100, 200, 1, "a", "Banana", (500.0, 0.0, 0.0), round_num=1)
            + _smoke_traj(2, 150, 250, 1, "a", "Banana", (500.0, 0.0, 0.0), round_num=1)
        )
        ticks = _ticks_df(
            [
                _tick_row(round_num=1, tick=100, steamid=1, name="a", side="t", place="Banana"),
                _tick_row(round_num=1, tick=150, steamid=1, name="a", side="t", place="Banana"),
                _tick_row(round_num=1, tick=200, steamid=10, name="p", side="ct", place="A Site",
                          x=500.0, y=0.0, z=0.0),
                _tick_row(round_num=1, tick=250, steamid=10, name="p", side="ct", place="A Site",
                          x=500.0, y=0.0, z=0.0),
            ]
        )
        demo = _FakeDemoWithTickrate(grenades=gr, ticks=ticks)
        out = analytics.smoke_setup_callout_breakdown(demo)
        assert out.height == 1
        row = out.row(0, named=True)
        assert row["source_place"] == "Banana"
        assert row["landing_place"] == "A Site"
        assert row["usage_count"] == 2
        assert row["distinct_throwers"] == 1

    def test_empty_returns_empty_schema(self):
        """No grenades → empty breakdown frame with documented columns."""
        out = analytics.smoke_setup_callout_breakdown(_FakeDemoWithTickrate())
        assert out.is_empty()
        for col in ("source_place", "landing_place", "usage_count"):
            assert col in out.columns


class TestSmokePlayerPatterns:
    """Per-player smoke fingerprint."""

    def test_player_smoke_counts_and_common_callouts(self):
        """Per-player smoke count + most common source / landing."""
        gr = _grenade_df(
            _smoke_traj(1, 100, 200, 1, "a", "Banana", (500.0, 0.0, 0.0))
            + _smoke_traj(2, 300, 400, 1, "a", "Banana", (500.0, 0.0, 0.0))
            + _smoke_traj(3, 500, 600, 2, "b", "Mid", (800.0, 0.0, 0.0))
        )
        ticks = _ticks_df(
            [
                _tick_row(round_num=1, tick=100, steamid=1, name="a", side="t", place="Banana"),
                _tick_row(round_num=1, tick=300, steamid=1, name="a", side="t", place="Banana"),
                _tick_row(round_num=1, tick=500, steamid=2, name="b", side="t", place="Mid"),
                _tick_row(round_num=1, tick=200, steamid=10, name="p", side="ct", place="A Site",
                          x=500.0, y=0.0, z=0.0),
                _tick_row(round_num=1, tick=400, steamid=10, name="p", side="ct", place="A Site",
                          x=500.0, y=0.0, z=0.0),
                _tick_row(round_num=1, tick=600, steamid=10, name="p", side="ct", place="Heaven",
                          x=800.0, y=0.0, z=0.0),
            ]
        )
        demo = _FakeDemoWithTickrate(grenades=gr, ticks=ticks)
        out = analytics.smoke_player_patterns(demo)
        a_row = out.filter(pl.col("name") == "a").row(0, named=True)
        b_row = out.filter(pl.col("name") == "b").row(0, named=True)
        assert a_row["smoke_count"] == 2
        assert a_row["most_common_source"] == "Banana"
        assert a_row["most_common_landing"] == "A Site"
        assert b_row["smoke_count"] == 1
        assert b_row["most_common_landing"] == "Heaven"

    def test_empty_returns_empty_schema(self):
        """No grenades → empty player-pattern frame with documented columns."""
        out = analytics.smoke_player_patterns(_FakeDemoWithTickrate())
        assert out.is_empty()
        for col in ("steamid", "name", "side", "smoke_count"):
            assert col in out.columns


class TestSmokeSetupIntegration:
    """Cross-function consistency checks."""

    def test_smoke_setup_count_matches_smoke_filter_on_enriched(self):
        """Total smokes in setups == total smoke-type rows in enriched."""
        demo = _smoke_demo(
            [
                (1, 100, 200, 1, "a", "Banana", (500.0, 0.0, 0.0)),
                (2, 150, 250, 1, "a", "Banana", (600.0, 0.0, 0.0)),
                (3, 1000, 1100, 2, "b", "Mid", (800.0, 0.0, 0.0)),
            ],
        )
        enriched = analytics.grenade_events_enriched(demo)
        setups = analytics.smoke_setups(demo, enriched=enriched)
        total_in_setups = setups["smoke_count"].sum()
        total_smokes = enriched.filter(
            pl.col("grenade_type").str.to_lowercase().str.contains("smoke")
            & ~pl.col("grenade_type").str.to_lowercase().str.contains("projectile")
        ).height
        assert total_in_setups == total_smokes

    def test_all_outputs_are_deterministic(self):
        """Every new smoke-setup function returns identical output twice in a row."""
        demo = _smoke_demo([(99, 100, 200, 1, "a", "Banana", (500.0, 0.0, 0.0))])
        assert analytics.smoke_setups(demo).equals(analytics.smoke_setups(demo))
        assert analytics.smoke_setup_summary(demo).equals(analytics.smoke_setup_summary(demo))
        assert analytics.smoke_setup_callout_breakdown(demo).equals(
            analytics.smoke_setup_callout_breakdown(demo)
        )
        assert analytics.smoke_player_patterns(demo).equals(
            analytics.smoke_player_patterns(demo)
        )
