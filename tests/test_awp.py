"""Unit tests for :mod:`awpy.awp`.

These tests build a narrow ``_FakeDemo`` stub exposing just the attributes
the AWP analysis helpers read: ``.ticks``, ``.kills``, ``.rounds``. That
keeps every test fast and independent of any demo file.
"""

from __future__ import annotations

import polars as pl
import pytest

import awpy.demo
from awpy import awp

# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


class _FakeDemo:
    """Minimal demo stand-in for AWP analysis tests."""

    def __init__(
        self,
        *,
        ticks: pl.DataFrame,
        kills: pl.DataFrame | None = None,
        rounds: pl.DataFrame | None = None,
        shots: pl.DataFrame | None = None,
    ) -> None:
        self.ticks = ticks
        self.kills = kills if kills is not None else _empty_kills()
        self.rounds = rounds if rounds is not None else pl.DataFrame()
        self.shots = shots if shots is not None else _empty_shots()


def _empty_kills() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "round_num": pl.Int64,
            "tick": pl.Int64,
            "event_id": pl.UInt32,
            "attacker_steamid": pl.Int64,
            "victim_steamid": pl.Int64,
            "weapon": pl.Utf8,
        }
    )


def _tick_rows(
    *,
    steamid: int,
    name: str,
    side: str,
    round_num: int,
    tick_start: int,
    tick_end: int,
    place: str,
    yaw: float,
    zoom_lvl: float = 0.0,
    active_weapon_name: str = "AWP",
    step: int = 1,
) -> list[dict]:
    """Generate a run of tick rows with constant state."""
    return [
        {
            "round_num": round_num,
            "tick": t,
            "steamid": steamid,
            "name": name,
            "side": side,
            "place": place,
            "active_weapon_name": active_weapon_name,
            "zoom_lvl": zoom_lvl,
            "yaw": yaw,
        }
        for t in range(tick_start, tick_end + 1, step)
    ]


def _ticks(rows: list[dict]) -> pl.DataFrame:
    """Build a ticks DataFrame with the expected schema."""
    return pl.DataFrame(
        rows,
        schema={
            "round_num": pl.Int64,
            "tick": pl.Int64,
            "steamid": pl.Int64,
            "name": pl.Utf8,
            "side": pl.Utf8,
            "place": pl.Utf8,
            "active_weapon_name": pl.Utf8,
            "zoom_lvl": pl.Float64,
            "yaw": pl.Float64,
        },
    )


def _kill_rows(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={
            "round_num": pl.Int64,
            "tick": pl.Int64,
            "event_id": pl.UInt32,
            "attacker_steamid": pl.Int64,
            "victim_steamid": pl.Int64,
            "weapon": pl.Utf8,
        },
    )


def _empty_shots() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "round_num": pl.Int64,
            "tick": pl.Int64,
            "event_id": pl.UInt32,
            "player_steamid": pl.Int64,
            "player_name": pl.Utf8,
            "player_side": pl.Utf8,
            "player_place": pl.Utf8,
            "player_yaw": pl.Float64,
            "player_zoom_lvl": pl.Float64,
            "weapon": pl.Utf8,
        }
    )


def _shot_rows(rows: list[dict]) -> pl.DataFrame:
    """Build a shots-shaped DataFrame (AWP-only rows are produced by the caller)."""
    return pl.DataFrame(
        rows,
        schema={
            "round_num": pl.Int64,
            "tick": pl.Int64,
            "event_id": pl.UInt32,
            "player_steamid": pl.Int64,
            "player_name": pl.Utf8,
            "player_side": pl.Utf8,
            "player_place": pl.Utf8,
            "player_yaw": pl.Float64,
            "player_zoom_lvl": pl.Float64,
            "weapon": pl.Utf8,
        },
    )


def _tick_rows_with_inventory(
    *,
    steamid: int,
    name: str,
    side: str,
    round_num: int,
    tick_start: int,
    tick_end: int,
    place: str,
    yaw: float,
    zoom_lvl: float = 0.0,
    active_weapon_name: str = "AWP",
    inventory: list[str] | None = None,
) -> list[dict]:
    """Same as ``_tick_rows`` but carries an ``inventory`` column per row."""
    inv = inventory if inventory is not None else ["AWP", "USP-S"]
    return [
        {
            "round_num": round_num,
            "tick": t,
            "steamid": steamid,
            "name": name,
            "side": side,
            "place": place,
            "active_weapon_name": active_weapon_name,
            "zoom_lvl": zoom_lvl,
            "yaw": yaw,
            "inventory": inv,
        }
        for t in range(tick_start, tick_end + 1)
    ]


def _ticks_with_inventory(rows: list[dict]) -> pl.DataFrame:
    """Ticks frame with the ``inventory`` column populated."""
    return pl.DataFrame(
        rows,
        schema={
            "round_num": pl.Int64,
            "tick": pl.Int64,
            "steamid": pl.Int64,
            "name": pl.Utf8,
            "side": pl.Utf8,
            "place": pl.Utf8,
            "active_weapon_name": pl.Utf8,
            "zoom_lvl": pl.Float64,
            "yaw": pl.Float64,
            "inventory": pl.List(pl.Utf8),
        },
    )


# ---------------------------------------------------------------------------
# Hold segmentation
# ---------------------------------------------------------------------------


class TestHoldSegments:
    """Segmentation rules under controlled tick streams."""

    def test_long_stable_run_becomes_a_segment(self):
        """A 200-tick AWP run at one callout/angle produces a single segment."""
        rows = _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=299, place="Heaven", yaw=45.0,
        )
        demo = _FakeDemo(ticks=_ticks(rows))
        segs = awp.awp_hold_segments(demo)
        assert segs.height == 1
        row = segs.row(0, named=True)
        assert row["place"] == "Heaven"
        assert row["duration_ticks"] == 200
        assert row["scoped_share"] == 0.0  # zoom_lvl default 0

    def test_short_pass_through_is_discarded(self):
        """A 30-tick flicker under the default ``min_hold_ticks=64`` vanishes."""
        rows = _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=129, place="Heaven", yaw=45.0,
        )
        demo = _FakeDemo(ticks=_ticks(rows))
        segs = awp.awp_hold_segments(demo)
        assert segs.is_empty()

    def test_place_change_splits_a_segment(self):
        """Different ``place`` values in the middle force a new segment."""
        rows = _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=199, place="Heaven", yaw=45.0,
        ) + _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=200, tick_end=299, place="Ramp", yaw=45.0,
        )
        demo = _FakeDemo(ticks=_ticks(rows))
        segs = awp.awp_hold_segments(demo).sort("start_tick")
        assert segs.height == 2
        assert segs["place"].to_list() == ["Heaven", "Ramp"]

    def test_facing_bucket_change_splits(self):
        """A big yaw swing crosses bucket boundaries and splits the segment."""
        rows = _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=199, place="Heaven", yaw=0.0,
        ) + _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=200, tick_end=299, place="Heaven", yaw=180.0,
        )
        demo = _FakeDemo(ticks=_ticks(rows))
        segs = awp.awp_hold_segments(demo)
        assert segs.height == 2

    def test_scope_change_does_not_split_segment(self):
        """Scope toggling mid-hold does NOT break the segment.

        ``scoped_share`` captures the fraction of the hold that was
        scoped — it must be able to take fractional values, not just 0.0
        or 1.0 (the pre-fix behaviour).
        """
        rows = _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=199, place="Heaven", yaw=45.0,
            zoom_lvl=0.0,
        ) + _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=200, tick_end=299, place="Heaven", yaw=45.0,
            zoom_lvl=1.0,
        )
        demo = _FakeDemo(ticks=_ticks(rows))
        segs = awp.awp_hold_segments(demo).sort("start_tick")
        assert segs.height == 1
        # 100 scoped ticks out of 200 total → fractional share.
        assert abs(segs["scoped_share"].to_list()[0] - 0.5) < 1e-9

    def test_large_tick_gap_splits(self):
        """A tick gap larger than ``tick_gap_threshold`` breaks the segment."""
        rows = _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=199, place="Heaven", yaw=45.0,
        ) + _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            # Gap of 500 ticks — much greater than the default 32.
            tick_start=700, tick_end=799, place="Heaven", yaw=45.0,
        )
        demo = _FakeDemo(ticks=_ticks(rows))
        segs = awp.awp_hold_segments(demo).sort("start_tick")
        assert segs.height == 2

    def test_non_awp_ticks_do_not_contribute(self):
        """A player holding USP does not generate an AWP hold segment."""
        rows = _tick_rows(
            steamid=1, name="pistol_pete", side="ct", round_num=1,
            tick_start=100, tick_end=299, place="Heaven", yaw=45.0,
            active_weapon_name="USP-S",
        )
        demo = _FakeDemo(ticks=_ticks(rows))
        assert awp.awp_hold_segments(demo).is_empty()

    def test_awp_in_inventory_but_not_held_does_not_count(self):
        """Edge case: same player, AWP in inventory but active weapon is pistol."""
        # Ticks where active_weapon is USP but the player *could* be
        # carrying an AWP on their back — the analysis should still
        # ignore those ticks because we measure use, not possession.
        rows = _tick_rows(
            steamid=1, name="carrier", side="ct", round_num=1,
            tick_start=100, tick_end=299, place="Heaven", yaw=45.0,
            active_weapon_name="USP-S",
        )
        demo = _FakeDemo(ticks=_ticks(rows))
        segs = awp.awp_hold_segments(demo)
        assert segs.is_empty()

    def test_round_boundary_splits(self):
        """Same player across two rounds → two separate segments."""
        rows = _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=299, place="Heaven", yaw=45.0,
        ) + _tick_rows(
            steamid=1, name="awper", side="t", round_num=2,
            tick_start=1000, tick_end=1199, place="Banana", yaw=90.0,
        )
        demo = _FakeDemo(ticks=_ticks(rows))
        segs = awp.awp_hold_segments(demo).sort(["round_num", "start_tick"])
        assert segs.height == 2
        assert segs["side"].to_list() == ["ct", "t"]
        assert segs["place"].to_list() == ["Heaven", "Banana"]

    def test_kills_are_attributed_to_enclosing_segment(self):
        """An AWP kill inside the segment's tick range counts toward it."""
        rows = _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=299, place="Heaven", yaw=45.0,
        )
        kills = _kill_rows(
            [
                {
                    "round_num": 1,
                    "tick": 150,
                    "event_id": 0,
                    "attacker_steamid": 1,
                    "victim_steamid": 99,
                    "weapon": "awp",
                }
            ]
        )
        demo = _FakeDemo(ticks=_ticks(rows), kills=kills)
        segs = awp.awp_hold_segments(demo)
        assert segs.row(0, named=True)["kills"] == 1
        # The same kill is the opening kill of the round.
        assert segs.row(0, named=True)["opening_kill"] == 1

    def test_non_awp_kill_does_not_count_as_awp_kill(self):
        """A kill with a non-AWP weapon never increments the segment kill count."""
        rows = _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=299, place="Heaven", yaw=45.0,
        )
        kills = _kill_rows(
            [
                {
                    "round_num": 1,
                    "tick": 150,
                    "event_id": 0,
                    "attacker_steamid": 1,
                    "victim_steamid": 99,
                    "weapon": "ak47",
                }
            ]
        )
        demo = _FakeDemo(ticks=_ticks(rows), kills=kills)
        segs = awp.awp_hold_segments(demo)
        assert segs.row(0, named=True)["kills"] == 0

    def test_death_while_holding_counted_regardless_of_killing_weapon(self):
        """Victim holds AWP → death counts even if killer used ak47."""
        rows = _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=299, place="Heaven", yaw=45.0,
        )
        kills = _kill_rows(
            [
                {
                    "round_num": 1,
                    "tick": 180,
                    "event_id": 0,
                    "attacker_steamid": 77,
                    "victim_steamid": 1,
                    "weapon": "ak47",
                }
            ]
        )
        demo = _FakeDemo(ticks=_ticks(rows), kills=kills)
        segs = awp.awp_hold_segments(demo)
        assert segs.row(0, named=True)["deaths_while_holding"] == 1

    def test_is_deterministic(self):
        """Same input → same output across runs."""
        rows = _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=299, place="Heaven", yaw=45.0,
        )
        demo = _FakeDemo(ticks=_ticks(rows))
        a = awp.awp_hold_segments(demo)
        b = awp.awp_hold_segments(demo)
        assert a.equals(b)

    def test_empty_demo_returns_empty_with_schema(self):
        """No AWP-active ticks → empty frame, schema intact."""
        demo = _FakeDemo(ticks=_ticks([]))
        segs = awp.awp_hold_segments(demo)
        assert segs.is_empty()
        assert "kills" in segs.columns
        assert "place" in segs.columns

    def test_missing_required_column_raises(self):
        """A helpful KeyError is raised when the opt-in props are missing."""
        bare = pl.DataFrame(
            [
                {
                    "round_num": 1,
                    "tick": 100,
                    "steamid": 1,
                    "name": "a",
                    "side": "ct",
                    "place": "Heaven",
                    # Missing active_weapon_name, zoom_lvl, yaw.
                }
            ]
        )
        demo = _FakeDemo(ticks=bare)
        with pytest.raises(KeyError, match="AWP_ANALYSIS_PLAYER_PROPS"):
            awp.awp_hold_segments(demo)


# ---------------------------------------------------------------------------
# Player summary
# ---------------------------------------------------------------------------


class TestPlayerSummary:
    """Per-player summary rollup."""

    def _two_players(self) -> _FakeDemo:
        """Build a demo with a dedicated AWPer and a pistol player."""
        awper_ticks = _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=299, place="Heaven", yaw=45.0,
            zoom_lvl=0.0,
        ) + _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=300, tick_end=399, place="Heaven", yaw=45.0,
            zoom_lvl=1.0,  # Scoped portion
        )
        pistol_ticks = _tick_rows(
            steamid=2, name="pistol_pete", side="ct", round_num=1,
            tick_start=100, tick_end=399, place="Heaven", yaw=0.0,
            active_weapon_name="USP-S",
        )
        return _FakeDemo(ticks=_ticks(awper_ticks + pistol_ticks))

    def test_awp_active_share_is_correct(self):
        """Awper has 300/300 AWP-active; pete has 0/300."""
        demo = self._two_players()
        out = awp.awp_player_summary(demo)
        awper = out.filter(pl.col("name") == "awper").row(0, named=True)
        pete = out.filter(pl.col("name") == "pistol_pete").row(0, named=True)
        assert awper["awp_active_share"] == 1.0
        assert pete["awp_active_share"] == 0.0

    def test_scoped_share_is_correct(self):
        """Only the second half of awper's AWP time is scoped."""
        demo = self._two_players()
        awper = awp.awp_player_summary(demo).filter(pl.col("name") == "awper").row(0, named=True)
        # 100 scoped ticks / 300 AWP-active ticks
        assert abs(awper["scoped_share_of_awp_time"] - (100 / 300)) < 1e-9

    def test_ct_and_t_split_into_separate_rows(self):
        """Same steamid on both sides → two summary rows."""
        rows = _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=299, place="Heaven", yaw=45.0,
        ) + _tick_rows(
            steamid=1, name="awper", side="t", round_num=2,
            tick_start=1000, tick_end=1199, place="Banana", yaw=90.0,
        )
        demo = _FakeDemo(ticks=_ticks(rows))
        out = awp.awp_player_summary(demo)
        sides = set(out.filter(pl.col("steamid") == 1)["side"].to_list())
        assert sides == {"ct", "t"}

    def test_sorted_by_awp_active_share_desc(self):
        """Biggest AWP user comes first — sanity check for a leaderboard view."""
        demo = self._two_players()
        out = awp.awp_player_summary(demo)
        assert out["awp_active_share"].to_list()[0] >= out["awp_active_share"].to_list()[-1]

    def test_awp_kills_reuse_segment_aggregation(self):
        """Kills in player summary match the segment-level rollup."""
        rows = _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=299, place="Heaven", yaw=45.0,
        )
        kills = _kill_rows(
            [
                {
                    "round_num": 1,
                    "tick": 200,
                    "event_id": 0,
                    "attacker_steamid": 1,
                    "victim_steamid": 99,
                    "weapon": "awp",
                }
            ]
        )
        demo = _FakeDemo(ticks=_ticks(rows), kills=kills)
        summary = awp.awp_player_summary(demo)
        awper = summary.filter(pl.col("name") == "awper").row(0, named=True)
        assert awper["awp_kills"] == 1
        assert awper["opening_awp_kills"] == 1


# ---------------------------------------------------------------------------
# Callout breakdown
# ---------------------------------------------------------------------------


class TestCalloutBreakdown:
    """Per-(player, side, place, facing) breakdown."""

    def test_groups_by_place_and_facing_bucket(self):
        """Two different callouts → two distinct breakdown rows."""
        rows = _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=299, place="Heaven", yaw=45.0,
        ) + _tick_rows(
            steamid=1, name="awper", side="ct", round_num=2,
            tick_start=1000, tick_end=1199, place="Ramp", yaw=45.0,
        )
        demo = _FakeDemo(ticks=_ticks(rows))
        out = awp.awp_callout_breakdown(demo)
        assert set(out["place"].to_list()) == {"Heaven", "Ramp"}

    def test_same_place_different_facing_split(self):
        """Same callout, different yaw → different facing buckets → two rows."""
        rows = _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=299, place="Heaven", yaw=0.0,
        ) + _tick_rows(
            steamid=1, name="awper", side="ct", round_num=2,
            tick_start=1000, tick_end=1199, place="Heaven", yaw=180.0,
        )
        demo = _FakeDemo(ticks=_ticks(rows))
        out = awp.awp_callout_breakdown(demo)
        assert out.filter(pl.col("place") == "Heaven").height == 2

    def test_per_side_split(self):
        """CT and T holds at the same place are separate rows."""
        rows = _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=299, place="Heaven", yaw=45.0,
        ) + _tick_rows(
            steamid=1, name="awper", side="t", round_num=2,
            tick_start=1000, tick_end=1199, place="Heaven", yaw=45.0,
        )
        demo = _FakeDemo(ticks=_ticks(rows))
        out = awp.awp_callout_breakdown(demo)
        assert set(out["side"].to_list()) == {"ct", "t"}

    def test_aggregates_duration_and_kills(self):
        """Multiple segments at the same callout sum into one row."""
        rows = _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=299, place="Heaven", yaw=45.0,
        ) + _tick_rows(
            steamid=1, name="awper", side="ct", round_num=2,
            tick_start=1000, tick_end=1199, place="Heaven", yaw=45.0,
        )
        kills = _kill_rows(
            [
                {
                    "round_num": 1, "tick": 200, "event_id": 0,
                    "attacker_steamid": 1, "victim_steamid": 99, "weapon": "awp",
                },
                {
                    "round_num": 2, "tick": 1100, "event_id": 1,
                    "attacker_steamid": 1, "victim_steamid": 99, "weapon": "awp",
                },
            ]
        )
        demo = _FakeDemo(ticks=_ticks(rows), kills=kills)
        out = awp.awp_callout_breakdown(demo)
        heaven = out.filter(pl.col("place") == "Heaven").row(0, named=True)
        assert heaven["n_holds"] == 2
        assert heaven["kills"] == 2
        assert heaven["total_hold_ticks"] == 400
        assert heaven["avg_hold_ticks"] == 200.0
        assert heaven["kills_per_hold"] == 1.0

    def test_empty_input_returns_empty_frame(self):
        """No AWP ticks → empty breakdown with the full schema."""
        demo = _FakeDemo(ticks=_ticks([]))
        out = awp.awp_callout_breakdown(demo)
        assert out.is_empty()
        for col in (
            "steamid", "name", "side", "place", "facing_bucket",
            "n_holds", "kills", "deaths_while_holding",
        ):
            assert col in out.columns

    def test_reuses_precomputed_segments(self):
        """Callout breakdown accepts a pre-computed segments frame."""
        rows = _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=299, place="Heaven", yaw=45.0,
        )
        demo = _FakeDemo(ticks=_ticks(rows))
        segs = awp.awp_hold_segments(demo)
        with_precomputed = awp.awp_callout_breakdown(demo, segments=segs)
        without_precomputed = awp.awp_callout_breakdown(demo)
        assert with_precomputed.equals(without_precomputed)


# ---------------------------------------------------------------------------
# Facing bucket math
# ---------------------------------------------------------------------------


class TestFacingBucket:
    """Yaw→bucket math used by the analysis layer."""

    def test_default_has_16_buckets_of_22_5_degrees(self):
        """Defaults produce buckets 0..15 of 22.5° each."""
        bucket_width = 360.0 / awp.DEFAULT_AWP_CONFIG.n_facing_buckets
        assert bucket_width == 22.5

    def test_yaw_normalization(self):
        """Negative yaw is wrapped into [0, 360) before bucketing."""
        rows = _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=299, place="Heaven", yaw=-90.0,
        ) + _tick_rows(
            steamid=1, name="awper", side="ct", round_num=2,
            tick_start=1000, tick_end=1199, place="Heaven", yaw=270.0,
        )
        demo = _FakeDemo(ticks=_ticks(rows))
        segs = awp.awp_hold_segments(demo)
        # Both yaws map to the same bucket — both rounds in Heaven should
        # roll up into the same callout cell in the breakdown.
        buckets = set(segs["facing_bucket"].to_list())
        assert len(buckets) == 1


# ---------------------------------------------------------------------------
# Integration with the real MM demo
# ---------------------------------------------------------------------------


class TestAwpIntegration:
    """End-to-end smoke on the real MM demo fixture."""

    def test_schema_on_real_demo(self, parsed_mm_demo: awpy.demo.Demo):
        """Re-parse the MM demo with AWP props and verify output shapes."""
        dem = awpy.demo.Demo(path=parsed_mm_demo.path)
        dem.parse(player_props=awp.AWP_ANALYSIS_PLAYER_PROPS)
        segs = awp.awp_hold_segments(dem)
        summary = awp.awp_player_summary(dem, segments=segs)
        breakdown = awp.awp_callout_breakdown(dem, segments=segs)

        # Schemas:
        for col in ("steamid", "place", "facing_bucket", "duration_ticks", "kills"):
            assert col in segs.columns
        for col in (
            "awp_active_share",
            "scoped_share_of_awp_time",
            "awp_kills",
        ):
            assert col in summary.columns
        for col in ("n_holds", "total_hold_ticks", "kills_per_hold"):
            assert col in breakdown.columns

        # Segments must stay within their round.
        if not segs.is_empty():
            joined = segs.join(
                dem.rounds.select(["round_num", "start", "end"]),
                on="round_num",
                how="inner",
            )
            assert (joined["start_tick"] >= joined["start"]).all()
            assert (joined["end_tick"] <= joined["end"]).all()


# ---------------------------------------------------------------------------
# Phase 2: owned / active / scoped separation
# ---------------------------------------------------------------------------


class TestOwnedVsActive:
    """``awp_player_summary`` must separate owned / active / scoped usage."""

    def test_owned_rounds_exceed_active_rounds_when_player_never_draws(self):
        """Player carries AWP but never activates it → active_rounds < owned_rounds."""
        # Round 1: AWP in inventory, active weapon is USP throughout.
        rows = _tick_rows_with_inventory(
            steamid=1, name="saver", side="ct", round_num=1,
            tick_start=100, tick_end=299, place="Heaven", yaw=45.0,
            active_weapon_name="USP-S", inventory=["AWP", "USP-S"],
        )
        demo = _FakeDemo(ticks=_ticks_with_inventory(rows))
        out = awp.awp_player_summary(demo)
        row = out.row(0, named=True)
        assert row["awp_owned_rounds"] == 1
        assert row["awp_rounds"] == 0
        assert row["awp_active_ticks"] == 0
        assert row["awp_active_share_of_owned"] == 0.0

    def test_active_share_of_owned_when_half_the_time_active(self):
        """200 owned ticks, 100 active → active-share-of-owned = 0.5."""
        rows = _tick_rows_with_inventory(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=199, place="Heaven", yaw=45.0,
            active_weapon_name="USP-S", inventory=["AWP", "USP-S"],
        ) + _tick_rows_with_inventory(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=200, tick_end=299, place="Heaven", yaw=45.0,
            active_weapon_name="AWP", inventory=["AWP", "USP-S"],
        )
        demo = _FakeDemo(ticks=_ticks_with_inventory(rows))
        row = awp.awp_player_summary(demo).row(0, named=True)
        assert row["awp_owned_ticks"] == 200
        assert row["awp_active_ticks"] == 100
        assert abs(row["awp_active_share_of_owned"] - 0.5) < 1e-9

    def test_owned_rounds_zero_when_inventory_never_has_awp(self):
        """No AWP in inventory and never active → both metrics are zero."""
        rows = _tick_rows_with_inventory(
            steamid=1, name="pete", side="ct", round_num=1,
            tick_start=100, tick_end=299, place="Heaven", yaw=45.0,
            active_weapon_name="USP-S", inventory=["USP-S"],
        )
        demo = _FakeDemo(ticks=_ticks_with_inventory(rows))
        row = awp.awp_player_summary(demo).row(0, named=True)
        assert row["awp_owned_rounds"] == 0
        assert row["awp_rounds"] == 0


# ---------------------------------------------------------------------------
# Segment-level shot stats
# ---------------------------------------------------------------------------


class TestSegmentShotStats:
    """New segment columns: shots, first_shot_tick, ticks_to_first_shot."""

    def test_segment_counts_shots(self):
        """Two AWP shots in a segment → shots=2 and first_shot_tick is the earlier one."""
        rows = _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=299, place="Heaven", yaw=45.0,
        )
        shots = _shot_rows(
            [
                {
                    "round_num": 1, "tick": 130, "event_id": 0,
                    "player_steamid": 1, "player_name": "awper",
                    "player_side": "ct", "player_place": "Heaven",
                    "player_yaw": 45.0, "player_zoom_lvl": 1.0,
                    "weapon": "weapon_awp",
                },
                {
                    "round_num": 1, "tick": 200, "event_id": 1,
                    "player_steamid": 1, "player_name": "awper",
                    "player_side": "ct", "player_place": "Heaven",
                    "player_yaw": 45.0, "player_zoom_lvl": 1.0,
                    "weapon": "weapon_awp",
                },
            ]
        )
        demo = _FakeDemo(ticks=_ticks(rows), shots=shots)
        seg = awp.awp_hold_segments(demo).row(0, named=True)
        assert seg["shots"] == 2
        assert seg["first_shot_tick"] == 130
        assert seg["ticks_to_first_shot"] == 30

    def test_no_shots_leaves_shot_fields_null_or_zero(self):
        """A segment with no AWP shot has zero count and null first-shot tick."""
        rows = _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=299, place="Heaven", yaw=45.0,
        )
        demo = _FakeDemo(ticks=_ticks(rows))
        seg = awp.awp_hold_segments(demo).row(0, named=True)
        assert seg["shots"] == 0
        assert seg["first_shot_tick"] is None
        assert seg["ticks_to_first_shot"] is None

    def test_non_awp_shot_is_excluded(self):
        """A USP shot in the segment does NOT count toward ``shots``."""
        rows = _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=299, place="Heaven", yaw=45.0,
        )
        shots = _shot_rows(
            [
                {
                    "round_num": 1, "tick": 130, "event_id": 0,
                    "player_steamid": 1, "player_name": "awper",
                    "player_side": "ct", "player_place": "Heaven",
                    "player_yaw": 45.0, "player_zoom_lvl": 0.0,
                    "weapon": "weapon_usp_silencer",
                },
            ]
        )
        demo = _FakeDemo(ticks=_ticks(rows), shots=shots)
        seg = awp.awp_hold_segments(demo).row(0, named=True)
        assert seg["shots"] == 0

    def test_kills_per_1000_ticks_is_normalized(self):
        """1 kill in a 100-tick hold → 10 kills per 1000 hold ticks."""
        rows = _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=199, place="Heaven", yaw=45.0,
        )
        kills = _kill_rows(
            [
                {
                    "round_num": 1, "tick": 150, "event_id": 0,
                    "attacker_steamid": 1, "victim_steamid": 99, "weapon": "awp",
                }
            ]
        )
        demo = _FakeDemo(ticks=_ticks(rows), kills=kills)
        seg = awp.awp_hold_segments(demo).row(0, named=True)
        # 1 kill / 100 ticks * 1000 = 10 kills per 1000 ticks
        assert abs(seg["kills_per_1000_ticks"] - 10.0) < 1e-9


# ---------------------------------------------------------------------------
# First-shot success metric
# ---------------------------------------------------------------------------


class TestFirstShotSuccess:
    """First AWP shot in the hold leading to a kill within the window."""

    def _base_ticks(self) -> pl.DataFrame:
        return _ticks(
            _tick_rows(
                steamid=1, name="awper", side="ct", round_num=1,
                tick_start=100, tick_end=299, place="Heaven", yaw=45.0,
            )
        )

    def test_success_when_kill_follows_shot_quickly(self):
        """Shot at tick 130, AWP kill at tick 160 (within 96-tick window) → success."""
        shots = _shot_rows(
            [
                {
                    "round_num": 1, "tick": 130, "event_id": 0,
                    "player_steamid": 1, "player_name": "awper",
                    "player_side": "ct", "player_place": "Heaven",
                    "player_yaw": 45.0, "player_zoom_lvl": 1.0,
                    "weapon": "weapon_awp",
                }
            ]
        )
        kills = _kill_rows(
            [
                {
                    "round_num": 1, "tick": 160, "event_id": 0,
                    "attacker_steamid": 1, "victim_steamid": 99, "weapon": "awp",
                }
            ]
        )
        demo = _FakeDemo(ticks=self._base_ticks(), kills=kills, shots=shots)
        seg = awp.awp_hold_segments(demo).row(0, named=True)
        assert seg["first_shot_success"] is True

    def test_no_success_when_kill_is_outside_window(self):
        """Kill at tick 240 = 110 ticks after shot → outside default 96-tick window."""
        shots = _shot_rows(
            [
                {
                    "round_num": 1, "tick": 130, "event_id": 0,
                    "player_steamid": 1, "player_name": "awper",
                    "player_side": "ct", "player_place": "Heaven",
                    "player_yaw": 45.0, "player_zoom_lvl": 1.0,
                    "weapon": "weapon_awp",
                }
            ]
        )
        kills = _kill_rows(
            [
                {
                    "round_num": 1, "tick": 240, "event_id": 0,
                    "attacker_steamid": 1, "victim_steamid": 99, "weapon": "awp",
                }
            ]
        )
        demo = _FakeDemo(ticks=self._base_ticks(), kills=kills, shots=shots)
        seg = awp.awp_hold_segments(demo).row(0, named=True)
        assert seg["first_shot_success"] is False

    def test_no_success_when_kill_uses_non_awp(self):
        """A USP kill after the AWP shot does NOT count as first-shot success."""
        shots = _shot_rows(
            [
                {
                    "round_num": 1, "tick": 130, "event_id": 0,
                    "player_steamid": 1, "player_name": "awper",
                    "player_side": "ct", "player_place": "Heaven",
                    "player_yaw": 45.0, "player_zoom_lvl": 1.0,
                    "weapon": "weapon_awp",
                }
            ]
        )
        kills = _kill_rows(
            [
                {
                    "round_num": 1, "tick": 150, "event_id": 0,
                    "attacker_steamid": 1, "victim_steamid": 99, "weapon": "usp_silencer",
                }
            ]
        )
        demo = _FakeDemo(ticks=self._base_ticks(), kills=kills, shots=shots)
        seg = awp.awp_hold_segments(demo).row(0, named=True)
        assert seg["first_shot_success"] is False

    def test_window_is_configurable(self):
        """Shrinking the window makes the previously-successful shot a miss."""
        shots = _shot_rows(
            [
                {
                    "round_num": 1, "tick": 130, "event_id": 0,
                    "player_steamid": 1, "player_name": "awper",
                    "player_side": "ct", "player_place": "Heaven",
                    "player_yaw": 45.0, "player_zoom_lvl": 1.0,
                    "weapon": "weapon_awp",
                }
            ]
        )
        kills = _kill_rows(
            [
                {
                    "round_num": 1, "tick": 180, "event_id": 0,
                    "attacker_steamid": 1, "victim_steamid": 99, "weapon": "awp",
                }
            ]
        )
        demo = _FakeDemo(ticks=self._base_ticks(), kills=kills, shots=shots)
        tight = awp.AwpAnalysisConfig(first_shot_success_window_ticks=30)
        seg = awp.awp_hold_segments(demo, tight).row(0, named=True)
        assert seg["first_shot_success"] is False


class TestDiedBeforeShooting:
    """Hold ends in death without a shot fired."""

    def test_died_without_shooting_is_flagged(self):
        """Player dies in segment without firing any shot → ``died_before_shooting``."""
        rows = _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=299, place="Heaven", yaw=45.0,
        )
        kills = _kill_rows(
            [
                {
                    "round_num": 1, "tick": 200, "event_id": 0,
                    "attacker_steamid": 99, "victim_steamid": 1, "weapon": "ak47",
                }
            ]
        )
        demo = _FakeDemo(ticks=_ticks(rows), kills=kills)
        seg = awp.awp_hold_segments(demo).row(0, named=True)
        assert seg["deaths_while_holding"] == 1
        assert seg["died_before_shooting"] is True

    def test_died_after_shooting_is_not_died_before(self):
        """Player fired before dying → ``died_before_shooting`` stays False."""
        rows = _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=299, place="Heaven", yaw=45.0,
        )
        shots = _shot_rows(
            [
                {
                    "round_num": 1, "tick": 150, "event_id": 0,
                    "player_steamid": 1, "player_name": "awper",
                    "player_side": "ct", "player_place": "Heaven",
                    "player_yaw": 45.0, "player_zoom_lvl": 1.0,
                    "weapon": "weapon_awp",
                }
            ]
        )
        kills = _kill_rows(
            [
                {
                    "round_num": 1, "tick": 200, "event_id": 0,
                    "attacker_steamid": 99, "victim_steamid": 1, "weapon": "ak47",
                }
            ]
        )
        demo = _FakeDemo(ticks=_ticks(rows), kills=kills, shots=shots)
        seg = awp.awp_hold_segments(demo).row(0, named=True)
        assert seg["deaths_while_holding"] == 1
        assert seg["died_before_shooting"] is False


# ---------------------------------------------------------------------------
# Shot-level event table
# ---------------------------------------------------------------------------


class TestShotEvents:
    """Per-AWP-shot table with hold and outcome context."""

    def test_basic_schema(self):
        """``awp_shot_events`` returns the documented columns and hold link."""
        rows = _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=299, place="Heaven", yaw=45.0,
        )
        shots = _shot_rows(
            [
                {
                    "round_num": 1, "tick": 150, "event_id": 0,
                    "player_steamid": 1, "player_name": "awper",
                    "player_side": "ct", "player_place": "Heaven",
                    "player_yaw": 45.0, "player_zoom_lvl": 1.0,
                    "weapon": "weapon_awp",
                }
            ]
        )
        demo = _FakeDemo(ticks=_ticks(rows), shots=shots)
        evts = awp.awp_shot_events(demo)
        assert evts.height == 1
        evt = evts.row(0, named=True)
        for col in (
            "tick", "steamid", "name", "side", "place", "facing_bucket",
            "facing_degrees", "scoped", "hold_start_tick",
            "is_first_shot_in_hold", "led_to_kill", "led_to_awp_kill",
        ):
            assert col in evts.columns
        assert evt["scoped"] is True
        assert evt["hold_start_tick"] == 100
        assert evt["is_first_shot_in_hold"] is True

    def test_shot_outside_any_hold_has_null_hold(self):
        """A short flicker that didn't pass min_hold_ticks → shot has no hold."""
        # Flicker: 10 ticks of AWP-active followed by a shot.
        rows = _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=109, place="Heaven", yaw=45.0,
        )
        shots = _shot_rows(
            [
                {
                    "round_num": 1, "tick": 105, "event_id": 0,
                    "player_steamid": 1, "player_name": "awper",
                    "player_side": "ct", "player_place": "Heaven",
                    "player_yaw": 45.0, "player_zoom_lvl": 0.0,
                    "weapon": "weapon_awp",
                }
            ]
        )
        demo = _FakeDemo(ticks=_ticks(rows), shots=shots)
        evts = awp.awp_shot_events(demo)
        assert evts.height == 1
        assert evts.row(0, named=True)["hold_start_tick"] is None
        assert evts.row(0, named=True)["is_first_shot_in_hold"] is False

    def test_led_to_kill_flag(self):
        """A kill within the success window after the shot sets ``led_to_kill``."""
        rows = _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=299, place="Heaven", yaw=45.0,
        )
        shots = _shot_rows(
            [
                {
                    "round_num": 1, "tick": 150, "event_id": 0,
                    "player_steamid": 1, "player_name": "awper",
                    "player_side": "ct", "player_place": "Heaven",
                    "player_yaw": 45.0, "player_zoom_lvl": 1.0,
                    "weapon": "weapon_awp",
                }
            ]
        )
        kills = _kill_rows(
            [
                {
                    "round_num": 1, "tick": 180, "event_id": 0,
                    "attacker_steamid": 1, "victim_steamid": 99, "weapon": "awp",
                }
            ]
        )
        demo = _FakeDemo(ticks=_ticks(rows), kills=kills, shots=shots)
        evt = awp.awp_shot_events(demo).row(0, named=True)
        assert evt["led_to_kill"] is True
        assert evt["led_to_awp_kill"] is True

    def test_is_deterministic(self):
        """Shot events output is stable across repeated calls."""
        rows = _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=299, place="Heaven", yaw=45.0,
        )
        shots = _shot_rows(
            [
                {
                    "round_num": 1, "tick": 150, "event_id": 0,
                    "player_steamid": 1, "player_name": "awper",
                    "player_side": "ct", "player_place": "Heaven",
                    "player_yaw": 45.0, "player_zoom_lvl": 1.0,
                    "weapon": "weapon_awp",
                }
            ]
        )
        demo = _FakeDemo(ticks=_ticks(rows), shots=shots)
        assert awp.awp_shot_events(demo).equals(awp.awp_shot_events(demo))

    def test_empty_shots_returns_empty_with_schema(self):
        """No shots → empty frame with the full documented schema."""
        rows = _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=299, place="Heaven", yaw=45.0,
        )
        demo = _FakeDemo(ticks=_ticks(rows))
        evts = awp.awp_shot_events(demo)
        assert evts.is_empty()
        assert "led_to_kill" in evts.columns


# ---------------------------------------------------------------------------
# Breakdown extensions: shots columns + min_hold_time filter
# ---------------------------------------------------------------------------


class TestBreakdownExtensions:
    """New shot columns and the ``min_hold_time_for_breakdown`` filter."""

    def test_shots_are_aggregated_per_callout(self):
        """Shots in a callout roll up into the breakdown's ``shots`` column."""
        rows = _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=299, place="Heaven", yaw=45.0,
        )
        shots = _shot_rows(
            [
                {
                    "round_num": 1, "tick": 130, "event_id": 0,
                    "player_steamid": 1, "player_name": "awper",
                    "player_side": "ct", "player_place": "Heaven",
                    "player_yaw": 45.0, "player_zoom_lvl": 1.0,
                    "weapon": "weapon_awp",
                },
                {
                    "round_num": 1, "tick": 200, "event_id": 1,
                    "player_steamid": 1, "player_name": "awper",
                    "player_side": "ct", "player_place": "Heaven",
                    "player_yaw": 45.0, "player_zoom_lvl": 1.0,
                    "weapon": "weapon_awp",
                },
            ]
        )
        demo = _FakeDemo(ticks=_ticks(rows), shots=shots)
        bd = awp.awp_callout_breakdown(demo)
        row = bd.row(0, named=True)
        assert row["shots"] == 2
        assert row["segments_with_shot"] == 1
        for col in ("first_shot_success_count", "first_shot_success_rate", "kills_per_1000_hold_ticks"):
            assert col in bd.columns

    def test_min_hold_time_filter_drops_sparse_cells(self):
        """A callout with only 64 ticks is filtered out by ``min_hold_time_for_breakdown``."""
        rows = _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=163, place="Heaven", yaw=45.0,
        ) + _tick_rows(
            steamid=1, name="awper", side="ct", round_num=2,
            tick_start=1000, tick_end=1199, place="Ramp", yaw=45.0,
        )
        demo = _FakeDemo(ticks=_ticks(rows))
        cfg = awp.AwpAnalysisConfig(min_hold_time_for_breakdown=150)
        bd = awp.awp_callout_breakdown(demo, cfg)
        places = set(bd["place"].to_list())
        assert "Ramp" in places
        assert "Heaven" not in places


# ---------------------------------------------------------------------------
# attach_phase_to_segments (opt-in)
# ---------------------------------------------------------------------------


class TestAttachPhaseToSegments:
    """Opt-in phase tagging for hold segments."""

    def test_phase_tagged_from_start_tick(self):
        """A segment gets the phase whose window contains its start tick."""
        rows = _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=299, place="Heaven", yaw=45.0,
        )
        demo = _FakeDemo(ticks=_ticks(rows))
        segs = awp.awp_hold_segments(demo)
        phases = pl.DataFrame(
            [
                {"round_num": 1, "phase": "default", "start_tick": 50, "end_tick": 150},
                {"round_num": 1, "phase": "contact", "start_tick": 150, "end_tick": 400},
            ],
            schema={
                "round_num": segs.schema["round_num"],
                "phase": pl.Utf8,
                "start_tick": pl.Int64,
                "end_tick": pl.Int64,
            },
        )
        tagged = awp.attach_phase_to_segments(segs, phases)
        # Segment starts at tick 100 → falls in the 'default' phase.
        assert tagged["phase"].to_list() == ["default"]

    def test_empty_phases_gives_null_column(self):
        """Empty phases frame still yields a ``phase`` column filled with nulls."""
        rows = _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=299, place="Heaven", yaw=45.0,
        )
        demo = _FakeDemo(ticks=_ticks(rows))
        segs = awp.awp_hold_segments(demo)
        empty_phases = pl.DataFrame(
            schema={
                "round_num": segs.schema["round_num"],
                "phase": pl.Utf8,
                "start_tick": pl.Int64,
                "end_tick": pl.Int64,
            }
        )
        tagged = awp.attach_phase_to_segments(segs, empty_phases)
        assert "phase" in tagged.columns
        assert tagged["phase"].to_list() == [None]


# ---------------------------------------------------------------------------
# Player style profile
# ---------------------------------------------------------------------------


class TestPlayerStyle:
    """Heuristic style profile — rule-based, transparent, deterministic."""

    def test_static_player_has_high_top_callout_share(self):
        """All holds at one callout → top_callout_share == 1.0."""
        rows = []
        for r in range(1, 4):
            rows += _tick_rows_with_inventory(
                steamid=1, name="static", side="ct", round_num=r,
                tick_start=r * 1000, tick_end=r * 1000 + 199,
                place="Heaven", yaw=45.0,
            )
        demo = _FakeDemo(ticks=_ticks_with_inventory(rows))
        style = awp.awp_player_style(demo).row(0, named=True)
        assert abs(style["top_callout_share"] - 1.0) < 1e-9
        assert style["n_distinct_callouts"] == 1

    def test_rotating_player_has_lower_top_callout_share(self):
        """Three distinct callouts → top_callout_share ≈ 1/3."""
        rows = []
        for r, place in enumerate(["Heaven", "Ramp", "Pit"], start=1):
            rows += _tick_rows_with_inventory(
                steamid=1, name="roamer", side="ct", round_num=r,
                tick_start=r * 1000, tick_end=r * 1000 + 199,
                place=place, yaw=45.0,
            )
        demo = _FakeDemo(ticks=_ticks_with_inventory(rows))
        style = awp.awp_player_style(demo).row(0, named=True)
        assert style["n_distinct_callouts"] == 3
        assert style["top_callout_share"] < 0.5

    def test_save_tendency_between_zero_and_one(self):
        """Save tendency stays within [0, 1] even when player never activates."""
        # Two rounds owned, zero rounds active — save_tendency should be 1.0.
        rows = []
        for r in range(1, 3):
            rows += _tick_rows_with_inventory(
                steamid=1, name="saver", side="ct", round_num=r,
                tick_start=r * 1000, tick_end=r * 1000 + 199,
                place="Heaven", yaw=45.0, active_weapon_name="USP-S",
                inventory=["AWP", "USP-S"],
            )
        demo = _FakeDemo(ticks=_ticks_with_inventory(rows))
        style = awp.awp_player_style(demo).row(0, named=True)
        assert abs(style["save_tendency"] - 1.0) < 1e-9

    def test_passive_hold_score_reflects_scoped_share(self):
        """A fully scoped hold gets passive_hold_score ≈ 1.0."""
        rows = _tick_rows_with_inventory(
            steamid=1, name="passive", side="ct", round_num=1,
            tick_start=100, tick_end=299, place="Heaven", yaw=45.0,
            zoom_lvl=1.0,
        )
        demo = _FakeDemo(ticks=_ticks_with_inventory(rows))
        style = awp.awp_player_style(demo).row(0, named=True)
        assert abs(style["passive_hold_score"] - 1.0) < 1e-9

    def test_is_deterministic(self):
        """Style profile is stable across repeated calls."""
        rows = _tick_rows_with_inventory(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=299, place="Heaven", yaw=45.0,
        )
        demo = _FakeDemo(ticks=_ticks_with_inventory(rows))
        a = awp.awp_player_style(demo)
        b = awp.awp_player_style(demo)
        assert a.equals(b)

    def test_small_sample_does_not_crash(self):
        """A single 64-tick hold still yields a valid row."""
        rows = _tick_rows_with_inventory(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=163, place="Heaven", yaw=45.0,
        )
        demo = _FakeDemo(ticks=_ticks_with_inventory(rows))
        assert awp.awp_player_style(demo).height == 1


# ---------------------------------------------------------------------------
# Leaderboards
# ---------------------------------------------------------------------------


class TestLeaderboards:
    """Aggregate leaderboard helper returns the documented dict of frames."""

    def _two_players(self) -> _FakeDemo:
        """Heavy AWPer plus pistol-only player."""
        rows = _tick_rows_with_inventory(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=299, place="Heaven", yaw=45.0,
        ) + _tick_rows_with_inventory(
            steamid=2, name="pete", side="ct", round_num=1,
            tick_start=100, tick_end=299, place="Heaven", yaw=0.0,
            active_weapon_name="USP-S", inventory=["USP-S"],
        )
        return _FakeDemo(ticks=_ticks_with_inventory(rows))

    def test_expected_keys_present(self):
        """The dict has exactly the documented set of leaderboard keys."""
        boards = awp.awp_leaderboards(self._two_players())
        for key in (
            "by_awp_time_share",
            "by_scoped_share",
            "by_awp_kills",
            "by_opening_awp_kills",
            "top_effective_holds_per_player",
            "top_risky_holds_per_player",
        ):
            assert key in boards

    def test_by_awp_time_share_puts_awper_on_top(self):
        """Player with highest AWP time share appears first in the leaderboard."""
        boards = awp.awp_leaderboards(self._two_players())
        top = boards["by_awp_time_share"].head(1).row(0, named=True)
        assert top["name"] == "awper"

    def test_top_effective_holds_per_player_uses_top_n(self):
        """With top_n=1, each player's effective-holds slice has at most 1 row."""
        demo = self._two_players()
        boards = awp.awp_leaderboards(demo, top_n=1)
        if not boards["top_effective_holds_per_player"].is_empty():
            counts = (
                boards["top_effective_holds_per_player"]
                .group_by("steamid").len()
            )
            assert (counts["len"] <= 1).all()


# ---------------------------------------------------------------------------
# Correctness fixes (audit round)
# ---------------------------------------------------------------------------


class TestScopedShareSemantics:
    """``scoped_share`` reflects the actual fraction of ticks that were scoped."""

    def test_mixed_scope_gives_fractional_share(self):
        """A hold with a 1:3 scoped:unscoped split yields ``scoped_share ≈ 0.25``."""
        rows = _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=149, place="Heaven", yaw=45.0,
            zoom_lvl=1.0,
        ) + _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=150, tick_end=299, place="Heaven", yaw=45.0,
            zoom_lvl=0.0,
        )
        demo = _FakeDemo(ticks=_ticks(rows))
        segs = awp.awp_hold_segments(demo)
        assert segs.height == 1
        # 50 scoped / 200 total = 0.25.
        assert abs(segs["scoped_share"].to_list()[0] - 0.25) < 1e-9

    def test_toggling_back_and_forth_stays_one_segment(self):
        """Multiple scope toggles in a hold do not fragment the segment."""
        block = []
        for start, zoom in [
            (100, 1.0),   # 50 scoped
            (150, 0.0),   # 50 unscoped
            (200, 1.0),   # 50 scoped
            (250, 0.0),   # 50 unscoped
        ]:
            block += _tick_rows(
                steamid=1, name="awper", side="ct", round_num=1,
                tick_start=start, tick_end=start + 49,
                place="Heaven", yaw=45.0, zoom_lvl=zoom,
            )
        demo = _FakeDemo(ticks=_ticks(block))
        segs = awp.awp_hold_segments(demo)
        assert segs.height == 1
        assert abs(segs["scoped_share"].to_list()[0] - 0.5) < 1e-9

    def test_passive_hold_score_is_no_longer_binary(self):
        """``awp_player_style.passive_hold_score`` can now land between 0 and 1."""
        rows = _tick_rows_with_inventory(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=199, place="Heaven", yaw=45.0,
            zoom_lvl=1.0,
        ) + _tick_rows_with_inventory(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=200, tick_end=299, place="Heaven", yaw=45.0,
            zoom_lvl=0.0,
        )
        demo = _FakeDemo(ticks=_ticks_with_inventory(rows))
        style = awp.awp_player_style(demo).row(0, named=True)
        # Duration-weighted mean of scoped_share across segments:
        # one segment of 200 ticks with scoped_share 0.5 → passive ≈ 0.5.
        assert 0.0 < style["passive_hold_score"] < 1.0
        assert abs(style["passive_hold_score"] - 0.5) < 1e-9

    def test_place_change_still_splits(self):
        """Regression guard: removing the scope break must not remove the place break."""
        rows = _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=199, place="Heaven", yaw=45.0,
            zoom_lvl=1.0,
        ) + _tick_rows(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=200, tick_end=299, place="Ramp", yaw=45.0,
            zoom_lvl=1.0,
        )
        demo = _FakeDemo(ticks=_ticks(rows))
        segs = awp.awp_hold_segments(demo)
        assert segs.height == 2


class TestInventoryNormalization:
    """AWP ownership detection uses the same case-insensitive set as active-weapon."""

    @pytest.mark.parametrize("inventory_name", ["AWP", "awp", "weapon_awp"])
    def test_inventory_variants_all_detected(self, inventory_name: str):
        """Every known string form of the AWP in inventory flags the tick as owned."""
        rows = _tick_rows_with_inventory(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=299, place="Heaven", yaw=45.0,
            active_weapon_name="USP-S",
            inventory=[inventory_name, "USP-S"],
        )
        demo = _FakeDemo(ticks=_ticks_with_inventory(rows))
        row = awp.awp_player_summary(demo).row(0, named=True)
        assert row["awp_owned_ticks"] == 200
        assert row["awp_owned_rounds"] == 1

    def test_owned_and_active_share_agree_across_formats(self):
        """``awp_active_share_of_owned`` is stable across inventory string formats.

        Half of the ticks have the AWP out ("AWP" in ``active_weapon_name``);
        all ticks have the AWP in inventory as ``"weapon_awp"``. The metric
        must be 0.5 regardless of the inventory-string casing.
        """
        rows = _tick_rows_with_inventory(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=199, place="Heaven", yaw=45.0,
            active_weapon_name="USP-S",
            inventory=["weapon_awp", "USP-S"],
        ) + _tick_rows_with_inventory(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=200, tick_end=299, place="Heaven", yaw=45.0,
            active_weapon_name="AWP",
            inventory=["weapon_awp", "USP-S"],
        )
        demo = _FakeDemo(ticks=_ticks_with_inventory(rows))
        row = awp.awp_player_summary(demo).row(0, named=True)
        assert row["awp_owned_ticks"] == 200
        assert row["awp_active_ticks"] == 100
        assert abs(row["awp_active_share_of_owned"] - 0.5) < 1e-9

    def test_inventory_without_awp_stays_unowned(self):
        """A non-AWP inventory never flips the owned metrics."""
        rows = _tick_rows_with_inventory(
            steamid=1, name="awper", side="ct", round_num=1,
            tick_start=100, tick_end=299, place="Heaven", yaw=45.0,
            active_weapon_name="USP-S",
            inventory=["AK-47", "USP-S"],
        )
        demo = _FakeDemo(ticks=_ticks_with_inventory(rows))
        row = awp.awp_player_summary(demo).row(0, named=True)
        assert row["awp_owned_ticks"] == 0
        assert row["awp_owned_rounds"] == 0
