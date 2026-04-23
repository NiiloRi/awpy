"""Unit tests for :mod:`awpy.stats.economy`."""

import polars as pl
import pytest

import awpy.demo
import awpy.stats
from awpy.stats import economy


class _FakeDemo:
    """Minimal demo stand-in. Real :class:`awpy.demo.Demo` is heavy.

    ``freeze_end_snapshot`` / ``round_economy`` only touch ``.ticks`` and
    ``.rounds`` — that is all this stub needs to expose.
    """

    def __init__(self, ticks: pl.DataFrame, rounds: pl.DataFrame) -> None:
        self.ticks = ticks
        self.rounds = rounds


def _make_ticks(rows: list[dict]) -> pl.DataFrame:
    """Build a ticks-shaped DataFrame with all economy columns."""
    return pl.DataFrame(rows)


def _make_rounds(rows: list[dict]) -> pl.DataFrame:
    """Build a rounds-shaped DataFrame with (at least) ``round_num`` and ``freeze_end``."""
    return pl.DataFrame(rows)


class TestFreezeEndSnapshot:
    """Rules for the freeze-end lookup and output shape."""

    def _tick_row(
        self,
        *,
        round_num: int,
        tick: int,
        steamid: int,
        name: str,
        side: str,
        inventory: list[str] | None = None,
        equip_value: int = 0,
        armor_value: int = 0,
        has_helmet: bool = False,
        has_defuser: bool = False,
        health: int = 100,
    ) -> dict:
        return {
            "round_num": round_num,
            "tick": tick,
            "steamid": steamid,
            "name": name,
            "side": side,
            "inventory": inventory or [],
            "current_equip_value": equip_value,
            "armor_value": armor_value,
            "has_helmet": has_helmet,
            "has_defuser": has_defuser,
            "health": health,
        }

    def test_picks_exact_freeze_end_tick(self):
        """When a tick row exists exactly at freeze_end, it is the one used."""
        ticks = _make_ticks(
            [
                self._tick_row(
                    round_num=1, tick=100, steamid=10, name="A", side="ct", equip_value=4000
                ),
                self._tick_row(
                    round_num=1, tick=200, steamid=10, name="A", side="ct", equip_value=3000
                ),
            ]
        )
        rounds = _make_rounds(
            [{"round_num": 1, "start": 50, "freeze_end": 100, "end": 400, "official_end": 420}]
        )
        snap = economy.freeze_end_snapshot(_FakeDemo(ticks, rounds))
        assert snap.height == 1
        row = snap.row(0, named=True)
        assert row["tick"] == 100
        assert row["current_equip_value"] == 4000

    def test_fallback_to_nearest_tick_at_or_after_freeze_end(self):
        """If freeze_end itself isn't sampled, use the earliest tick >= freeze_end."""
        ticks = _make_ticks(
            [
                # tick 80 is BEFORE freeze_end=100 → excluded
                self._tick_row(
                    round_num=1, tick=80, steamid=10, name="A", side="ct", equip_value=999
                ),
                # tick 110 is the first tick >= 100 → this is the snapshot row
                self._tick_row(
                    round_num=1, tick=110, steamid=10, name="A", side="ct", equip_value=4500
                ),
                self._tick_row(
                    round_num=1, tick=200, steamid=10, name="A", side="ct", equip_value=3000
                ),
            ]
        )
        rounds = _make_rounds(
            [{"round_num": 1, "start": 50, "freeze_end": 100, "end": 400, "official_end": 420}]
        )
        snap = economy.freeze_end_snapshot(_FakeDemo(ticks, rounds))
        assert snap.height == 1
        assert snap.row(0, named=True)["tick"] == 110
        assert snap.row(0, named=True)["current_equip_value"] == 4500

    def test_one_row_per_round_and_player(self):
        """Output must have exactly one row per (round, player)."""
        ticks = _make_ticks(
            [
                self._tick_row(round_num=1, tick=100, steamid=10, name="A", side="ct"),
                self._tick_row(round_num=1, tick=101, steamid=10, name="A", side="ct"),
                self._tick_row(round_num=1, tick=100, steamid=20, name="B", side="t"),
                self._tick_row(round_num=2, tick=400, steamid=10, name="A", side="t"),
                self._tick_row(round_num=2, tick=400, steamid=20, name="B", side="ct"),
            ]
        )
        rounds = _make_rounds(
            [
                {"round_num": 1, "start": 50, "freeze_end": 100, "end": 300, "official_end": 320},
                {"round_num": 2, "start": 350, "freeze_end": 400, "end": 600, "official_end": 620},
            ]
        )
        snap = economy.freeze_end_snapshot(_FakeDemo(ticks, rounds))
        pairs = set(zip(snap["round_num"].to_list(), snap["steamid"].to_list(), strict=True))
        assert pairs == {(1, 10), (1, 20), (2, 10), (2, 20)}
        # No duplicates.
        assert snap.height == 4

    def test_does_not_bleed_ticks_across_rounds(self):
        """A tick from a later round must never be picked for an earlier round."""
        ticks = _make_ticks(
            [
                # Only one tick row, and it belongs to round 2.
                self._tick_row(round_num=2, tick=500, steamid=10, name="A", side="ct"),
            ]
        )
        rounds = _make_rounds(
            [
                {"round_num": 1, "start": 50, "freeze_end": 100, "end": 300, "official_end": 320},
                {"round_num": 2, "start": 400, "freeze_end": 450, "end": 600, "official_end": 620},
            ]
        )
        snap = economy.freeze_end_snapshot(_FakeDemo(ticks, rounds))
        # Round 1 has no tick — it should simply be absent from the output,
        # NOT picked up from round 2.
        assert set(snap["round_num"].to_list()) == {2}

    def test_output_columns_are_present(self):
        """The advertised output columns are in the returned frame."""
        ticks = _make_ticks(
            [self._tick_row(round_num=1, tick=100, steamid=10, name="A", side="ct")]
        )
        rounds = _make_rounds([{"round_num": 1, "start": 50, "freeze_end": 100, "end": 300, "official_end": 320}])
        snap = economy.freeze_end_snapshot(_FakeDemo(ticks, rounds))
        for col in (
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
        ):
            assert col in snap.columns

    def test_missing_economy_column_raises_keyerror(self):
        """Missing economy columns must raise a clear error that names the fix."""
        # Drop ``inventory`` from the ticks schema — simulate a default parse.
        ticks = pl.DataFrame(
            [
                {
                    "round_num": 1,
                    "tick": 100,
                    "steamid": 10,
                    "name": "A",
                    "side": "ct",
                    "current_equip_value": 4000,
                    "armor_value": 100,
                    "has_helmet": True,
                    "has_defuser": False,
                }
            ]
        )
        rounds = _make_rounds([{"round_num": 1, "start": 50, "freeze_end": 100, "end": 300, "official_end": 320}])
        with pytest.raises(KeyError, match="inventory"):
            economy.freeze_end_snapshot(_FakeDemo(ticks, rounds))

    def test_health_and_place_included_when_present(self):
        """Optional ``health`` / ``place`` columns are preserved when present."""
        row = {
            "round_num": 1,
            "tick": 100,
            "steamid": 10,
            "name": "A",
            "side": "ct",
            "inventory": [],
            "current_equip_value": 4000,
            "armor_value": 100,
            "has_helmet": True,
            "has_defuser": False,
            "health": 90,
            "place": "BombsiteA",
        }
        ticks = pl.DataFrame([row])
        rounds = _make_rounds([{"round_num": 1, "start": 50, "freeze_end": 100, "end": 300, "official_end": 320}])
        snap = economy.freeze_end_snapshot(_FakeDemo(ticks, rounds))
        assert "health" in snap.columns
        assert "place" in snap.columns
        assert snap.row(0, named=True)["place"] == "BombsiteA"


class TestRoundEconomy:
    """Buy classifier + per-side aggregation rules."""

    @staticmethod
    def _snapshot(rows: list[dict]) -> pl.DataFrame:
        return pl.DataFrame(rows)

    def _player(
        self,
        *,
        round_num: int,
        side: str,
        steamid: int,
        equip_value: int,
        armor_value: int = 0,
        has_helmet: bool = False,
        has_defuser: bool = False,
    ) -> dict:
        return {
            "round_num": round_num,
            "tick": 100,
            "name": f"p{steamid}",
            "steamid": steamid,
            "side": side,
            "inventory": [],
            "current_equip_value": equip_value,
            "armor_value": armor_value,
            "has_helmet": has_helmet,
            "has_defuser": has_defuser,
        }

    def test_full_buy_threshold(self):
        """Team total >= 20000 maps to ``full_buy``."""
        snapshot = self._snapshot(
            [self._player(round_num=1, side="ct", steamid=i, equip_value=4500) for i in range(5)]
        )  # sum = 22500
        demo = _FakeDemo(pl.DataFrame(), pl.DataFrame())
        out = economy.round_economy(demo, snapshot=snapshot)
        assert out.filter(pl.col("round_num") == 1)["buy_class"].item() == "full_buy"

    def test_semi_buy_threshold(self):
        """10000 <= team total < 20000 maps to ``semi_buy``."""
        snapshot = self._snapshot(
            [self._player(round_num=1, side="ct", steamid=i, equip_value=3000) for i in range(5)]
        )  # sum = 15000
        demo = _FakeDemo(pl.DataFrame(), pl.DataFrame())
        out = economy.round_economy(demo, snapshot=snapshot)
        assert out["buy_class"].item() == "semi_buy"

    def test_force_buy_threshold(self):
        """5000 <= team total < 10000 maps to ``force_buy``."""
        snapshot = self._snapshot(
            [self._player(round_num=1, side="ct", steamid=i, equip_value=1400) for i in range(5)]
        )  # sum = 7000
        demo = _FakeDemo(pl.DataFrame(), pl.DataFrame())
        out = economy.round_economy(demo, snapshot=snapshot)
        assert out["buy_class"].item() == "force_buy"

    def test_eco_threshold(self):
        """Team total < 5000 maps to ``eco``."""
        snapshot = self._snapshot(
            [self._player(round_num=1, side="ct", steamid=i, equip_value=500) for i in range(5)]
        )  # sum = 2500
        demo = _FakeDemo(pl.DataFrame(), pl.DataFrame())
        out = economy.round_economy(demo, snapshot=snapshot)
        assert out["buy_class"].item() == "eco"

    def test_bonus_class_not_emitted(self):
        """``bonus`` is explicitly left for a follow-up phase."""
        snapshot = self._snapshot(
            [
                self._player(round_num=1, side="ct", steamid=i, equip_value=v)
                for i, v in enumerate([500, 3000, 5000, 8000, 22000])
            ]
        )
        demo = _FakeDemo(pl.DataFrame(), pl.DataFrame())
        out = economy.round_economy(demo, snapshot=snapshot)
        assert "bonus" not in out["buy_class"].unique().to_list()
        # And no class outside the documented set leaks in.
        assert set(out["buy_class"].to_list()).issubset(set(economy.BUY_CLASSES))

    def test_per_side_aggregation_is_split(self):
        """CT and T are aggregated separately within the same round."""
        snapshot = self._snapshot(
            [
                *[self._player(round_num=1, side="ct", steamid=i, equip_value=5000) for i in range(5)],
                *[self._player(round_num=1, side="t", steamid=100 + i, equip_value=500) for i in range(5)],
            ]
        )
        demo = _FakeDemo(pl.DataFrame(), pl.DataFrame())
        out = economy.round_economy(demo, snapshot=snapshot)
        ct_row = out.filter((pl.col("round_num") == 1) & (pl.col("side") == "ct")).row(0, named=True)
        t_row = out.filter((pl.col("round_num") == 1) & (pl.col("side") == "t")).row(0, named=True)
        assert ct_row["team_equip_value"] == 25000
        assert ct_row["buy_class"] == "full_buy"
        assert t_row["team_equip_value"] == 2500
        assert t_row["buy_class"] == "eco"

    def test_armor_helmet_defuser_counts(self):
        """Armor/helmet/defuser counts reflect the snapshot booleans and armor_value."""
        snapshot = self._snapshot(
            [
                self._player(
                    round_num=1, side="ct", steamid=1, equip_value=4000,
                    armor_value=100, has_helmet=True, has_defuser=True,
                ),
                self._player(
                    round_num=1, side="ct", steamid=2, equip_value=4000,
                    armor_value=100, has_helmet=False, has_defuser=False,
                ),
                self._player(
                    round_num=1, side="ct", steamid=3, equip_value=4000,
                    armor_value=0, has_helmet=False, has_defuser=True,
                ),
            ]
        )
        demo = _FakeDemo(pl.DataFrame(), pl.DataFrame())
        out = economy.round_economy(demo, snapshot=snapshot)
        row = out.filter(pl.col("side") == "ct").row(0, named=True)
        assert row["armor_count"] == 2
        assert row["helmet_count"] == 1
        assert row["defuser_count"] == 2
        assert row["n_players"] == 3

    def test_threshold_boundaries_are_inclusive_at_lower_bound(self):
        """Exact threshold values fall into the higher band (``>=`` semantics)."""
        snapshot = self._snapshot(
            [
                # Exactly 20000 → full_buy
                *[self._player(round_num=1, side="ct", steamid=i, equip_value=4000) for i in range(5)],
                # Exactly 10000 → semi_buy
                *[self._player(round_num=2, side="ct", steamid=i, equip_value=2000) for i in range(5)],
                # Exactly 5000 → force_buy
                *[self._player(round_num=3, side="ct", steamid=i, equip_value=1000) for i in range(5)],
            ]
        )
        demo = _FakeDemo(pl.DataFrame(), pl.DataFrame())
        out = economy.round_economy(demo, snapshot=snapshot)
        classes = {row["round_num"]: row["buy_class"] for row in out.iter_rows(named=True)}
        assert classes[1] == "full_buy"
        assert classes[2] == "semi_buy"
        assert classes[3] == "force_buy"


class TestEconomyExports:
    """The economy helpers must be reachable via the ``awpy.stats`` namespace."""

    def test_symbols_exported(self):
        """The public API is callable / importable from ``awpy.stats``."""
        assert callable(awpy.stats.freeze_end_snapshot)
        assert callable(awpy.stats.round_economy)
        assert awpy.stats.ECONOMY_PLAYER_PROPS == economy.ECONOMY_PLAYER_PROPS
        assert awpy.stats.BUY_CLASSES == economy.BUY_CLASSES
        assert awpy.stats.BUY_CLASS_THRESHOLDS == economy.BUY_CLASS_THRESHOLDS


class TestEconomyIntegration:
    """End-to-end: real demo → economy helpers. Requires the MM demo fixture."""

    def test_snapshot_on_real_demo(self, parsed_mm_demo: awpy.demo.Demo):
        """Re-parse the MM demo with the economy props and build a snapshot."""
        dem = awpy.demo.Demo(path=parsed_mm_demo.path)
        dem.parse(player_props=economy.ECONOMY_PLAYER_PROPS)
        snap = economy.freeze_end_snapshot(dem)
        # One row per (round, player).
        assert snap.height > 0
        assert snap.height == snap.select(["round_num", "steamid"]).unique().height
        # Each row's tick is >= that round's freeze_end.
        joined = snap.join(
            dem.rounds.select(pl.col("round_num"), pl.col("freeze_end")),
            on="round_num",
            how="inner",
        )
        assert joined.filter(pl.col("tick") < pl.col("freeze_end")).is_empty()

    def test_round_economy_on_real_demo(self, parsed_mm_demo: awpy.demo.Demo):
        """Round economy should emit only documented classes and split by side."""
        dem = awpy.demo.Demo(path=parsed_mm_demo.path)
        dem.parse(player_props=economy.ECONOMY_PLAYER_PROPS)
        summary = economy.round_economy(dem)
        assert summary.height > 0
        assert set(summary["buy_class"].unique().to_list()).issubset(set(economy.BUY_CLASSES))
        # Up to 2 rows per round (ct + t).
        per_round = summary.group_by("round_num").len()
        assert per_round["len"].max() <= 2
