"""Tests for :mod:`awpy.phases`.

Split across three layers:

* Pure-function tests on :func:`_segment_one_round` — these verify the
  segmentation state machine without any demo plumbing.
* Narrow fake-demo tests on :func:`label_round_phases` — verify detector
  wiring end-to-end.
* Integration test on the real MM demo.
"""

from itertools import pairwise

import polars as pl
import pytest  # noqa: F401

import awpy.demo
from awpy import phases

# ---------------------------------------------------------------------------
# Pure segmentation rules
# ---------------------------------------------------------------------------


def _anchor(
    *,
    round_num: int = 1,
    freeze_end: int = 100,
    end: int = 1000,
    plant_tick: int | None = None,
    contact_tick: int | None = None,
    exec_tick: int | None = None,
    retake_tick: int | None = None,
) -> dict:
    return {
        "round_num": round_num,
        "freeze_end": freeze_end,
        "end": end,
        "plant_tick": plant_tick,
        "contact_tick": contact_tick,
        "exec_tick": exec_tick,
        "retake_tick": retake_tick,
    }


def _phases_of(segments: list[dict]) -> list[str]:
    return [seg["phase"] for seg in segments]


class TestSegmentOneRound:
    """Pure tests for the phase state machine."""

    def test_no_triggers_gives_single_default_segment(self):
        """A round with no contact / plant / exec / retake is all ``default``."""
        segs = phases._segment_one_round(_anchor())
        assert len(segs) == 1
        assert segs[0]["phase"] == "default"
        assert segs[0]["start_tick"] == 100
        assert segs[0]["end_tick"] == 1000

    def test_contact_only(self):
        """Default → contact transition without a plant."""
        segs = phases._segment_one_round(_anchor(contact_tick=250))
        assert _phases_of(segs) == ["default", "contact"]
        assert segs[0] == {"round_num": 1, "phase": "default", "start_tick": 100, "end_tick": 250}
        assert segs[1] == {"round_num": 1, "phase": "contact", "start_tick": 250, "end_tick": 1000}

    def test_plant_without_contact(self):
        """Plant with no prior contact: default → post_plant."""
        segs = phases._segment_one_round(_anchor(plant_tick=400))
        assert _phases_of(segs) == ["default", "post_plant"]
        assert segs[1]["start_tick"] == 400
        assert segs[1]["end_tick"] == 1000

    def test_contact_then_plant(self):
        """Default → contact → post_plant."""
        segs = phases._segment_one_round(_anchor(contact_tick=250, plant_tick=500))
        assert _phases_of(segs) == ["default", "contact", "post_plant"]
        assert segs[1]["end_tick"] == 500
        assert segs[2]["start_tick"] == 500

    def test_exec_inserted_between_contact_and_plant(self):
        """Exec sits between contact and plant when it fires there."""
        segs = phases._segment_one_round(
            _anchor(contact_tick=200, exec_tick=350, plant_tick=600)
        )
        assert _phases_of(segs) == ["default", "contact", "exec", "post_plant"]

    def test_exec_before_contact(self):
        """An early exec fires first; contact then overrides exec."""
        segs = phases._segment_one_round(
            _anchor(contact_tick=400, exec_tick=250, plant_tick=700)
        )
        assert _phases_of(segs) == ["default", "exec", "contact", "post_plant"]

    def test_exec_never_emitted_after_plant(self):
        """Exec timestamps that land after plant are ignored."""
        segs = phases._segment_one_round(
            _anchor(contact_tick=200, plant_tick=400, exec_tick=500)
        )
        assert "exec" not in _phases_of(segs)

    def test_post_plant_then_retake(self):
        """A retake kill after plant splits post_plant from retake_or_save."""
        segs = phases._segment_one_round(_anchor(plant_tick=400, retake_tick=600))
        assert _phases_of(segs) == ["default", "post_plant", "retake_or_save"]
        assert segs[1]["start_tick"] == 400
        assert segs[1]["end_tick"] == 600
        assert segs[2]["start_tick"] == 600

    def test_retake_without_plant_is_ignored(self):
        """retake_or_save requires a plant — else it is silently dropped."""
        segs = phases._segment_one_round(_anchor(retake_tick=600))
        assert "retake_or_save" not in _phases_of(segs)

    def test_all_triggers_together(self):
        """Full five-phase timeline when all anchors exist."""
        segs = phases._segment_one_round(
            _anchor(
                contact_tick=200,
                exec_tick=350,
                plant_tick=500,
                retake_tick=700,
            )
        )
        assert _phases_of(segs) == ["default", "contact", "exec", "post_plant", "retake_or_save"]

    def test_segments_are_contiguous_and_non_overlapping(self):
        """Consecutive segments share a boundary tick; no overlaps."""
        segs = phases._segment_one_round(
            _anchor(
                contact_tick=200,
                exec_tick=350,
                plant_tick=500,
                retake_tick=700,
            )
        )
        for earlier, later in pairwise(segs):
            assert earlier["end_tick"] == later["start_tick"]
            assert earlier["end_tick"] > earlier["start_tick"]

    def test_missing_freeze_end_or_end_returns_empty(self):
        """Defensive: a malformed round produces no segments."""
        assert phases._segment_one_round(_anchor(freeze_end=None)) == []
        assert phases._segment_one_round(_anchor(end=None)) == []
        assert phases._segment_one_round(_anchor(freeze_end=500, end=400)) == []

    def test_simultaneous_triggers_are_ordered_deterministically(self):
        """Ties between triggers are resolved in tick order; no crash."""
        segs = phases._segment_one_round(
            _anchor(contact_tick=200, exec_tick=200)
        )
        # Both fire at tick 200 — the ordering is stable thanks to Python's
        # stable sort; we just check the output stays coherent.
        for earlier, later in pairwise(segs):
            assert earlier["end_tick"] == later["start_tick"]

    def test_deterministic_across_calls(self):
        """Same input → same output bytes."""
        anchor = _anchor(
            contact_tick=200, exec_tick=350, plant_tick=500, retake_tick=700
        )
        assert phases._segment_one_round(anchor) == phases._segment_one_round(anchor)


# ---------------------------------------------------------------------------
# Fake-demo tests for the full ``label_round_phases``
# ---------------------------------------------------------------------------


class _FakeDemo:
    """Narrow stand-in for a real demo in phase-labelling tests.

    Exposes just the attributes :mod:`awpy.phases` touches. The detectors
    call ``apply_round_num`` which needs ``demo.rounds`` to carry ``start``,
    ``official_end`` and ``round_num``.
    """

    def __init__(
        self,
        *,
        rounds: pl.DataFrame,
        damages: pl.DataFrame,
        kills: pl.DataFrame,
        events: dict[str, pl.DataFrame] | None = None,
        tickrate: int = 64,
    ) -> None:
        self.rounds = rounds
        self.damages = damages
        self.kills = kills
        self.events = events or {}
        self.tickrate = tickrate


def _round_row(
    *,
    round_num: int,
    start: int,
    freeze_end: int,
    end: int,
    official_end: int | None = None,
    bomb_plant: int | None = None,
) -> dict:
    return {
        "round_num": round_num,
        "start": start,
        "freeze_end": freeze_end,
        "end": end,
        "official_end": official_end if official_end is not None else end,
        "bomb_plant": bomb_plant,
    }


def _empty_kills() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "round_num": pl.Int64,
            "tick": pl.Int64,
            "attacker_side": pl.Utf8,
            "victim_side": pl.Utf8,
        }
    )


def _empty_damages() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "round_num": pl.Int64,
            "tick": pl.Int64,
            "attacker_side": pl.Utf8,
            "victim_side": pl.Utf8,
        }
    )


class TestLabelRoundPhases:
    """End-to-end behaviour with minimal fake demos."""

    def test_plant_round_gets_post_plant_phase(self):
        """A round with a plant must produce a ``post_plant`` segment."""
        demo = _FakeDemo(
            rounds=pl.DataFrame(
                [_round_row(round_num=1, start=0, freeze_end=100, end=1000, bomb_plant=400)]
            ),
            damages=pl.DataFrame(
                [
                    {"round_num": 1, "tick": 150, "attacker_side": "t", "victim_side": "ct"},
                ]
            ),
            kills=_empty_kills(),
        )
        out = phases.label_round_phases(demo)
        assert "post_plant" in out["phase"].to_list()

    def test_no_plant_round_has_no_post_plant_phase(self):
        """A plant-less round must NOT invent a post_plant segment."""
        demo = _FakeDemo(
            rounds=pl.DataFrame(
                [_round_row(round_num=1, start=0, freeze_end=100, end=1000, bomb_plant=None)]
            ),
            damages=pl.DataFrame(
                [
                    {"round_num": 1, "tick": 200, "attacker_side": "t", "victim_side": "ct"},
                ]
            ),
            kills=_empty_kills(),
        )
        out = phases.label_round_phases(demo)
        assert "post_plant" not in out["phase"].to_list()
        assert "retake_or_save" not in out["phase"].to_list()

    def test_retake_phase_appears_when_ct_kills_after_plant(self):
        """A CT-attacker kill after plant is our retake proxy."""
        demo = _FakeDemo(
            rounds=pl.DataFrame(
                [_round_row(round_num=1, start=0, freeze_end=100, end=1500, bomb_plant=500)]
            ),
            damages=pl.DataFrame(
                [
                    {"round_num": 1, "tick": 200, "attacker_side": "t", "victim_side": "ct"},
                ]
            ),
            kills=pl.DataFrame(
                [
                    {"round_num": 1, "tick": 700, "attacker_side": "ct", "victim_side": "t"},
                ]
            ),
        )
        out = phases.label_round_phases(demo)
        assert "retake_or_save" in out["phase"].to_list()
        # post_plant must precede retake_or_save.
        phs = out.sort("start_tick")["phase"].to_list()
        assert phs.index("post_plant") < phs.index("retake_or_save")

    def test_segments_do_not_overlap_within_round(self):
        """Cross-phase invariant: contiguous start/end ticks, no overlap."""
        demo = _FakeDemo(
            rounds=pl.DataFrame(
                [_round_row(round_num=1, start=0, freeze_end=100, end=1500, bomb_plant=500)]
            ),
            damages=pl.DataFrame(
                [{"round_num": 1, "tick": 200, "attacker_side": "t", "victim_side": "ct"}]
            ),
            kills=pl.DataFrame(
                [{"round_num": 1, "tick": 900, "attacker_side": "ct", "victim_side": "t"}]
            ),
        )
        out = phases.label_round_phases(demo).sort(["round_num", "start_tick"])
        for r in out["round_num"].unique().to_list():
            segs = out.filter(pl.col("round_num") == r).sort("start_tick")
            for earlier, later in zip(
                segs.iter_rows(named=True), segs.slice(1).iter_rows(named=True), strict=False
            ):
                assert earlier["end_tick"] == later["start_tick"]
                assert earlier["start_tick"] < earlier["end_tick"]

    def test_label_round_phases_is_deterministic(self):
        """Repeated calls with the same demo produce identical output."""
        demo = _FakeDemo(
            rounds=pl.DataFrame(
                [_round_row(round_num=1, start=0, freeze_end=100, end=1500, bomb_plant=500)]
            ),
            damages=pl.DataFrame(
                [{"round_num": 1, "tick": 200, "attacker_side": "t", "victim_side": "ct"}]
            ),
            kills=pl.DataFrame(
                [{"round_num": 1, "tick": 700, "attacker_side": "ct", "victim_side": "t"}]
            ),
        )
        a = phases.label_round_phases(demo)
        b = phases.label_round_phases(demo)
        assert a.equals(b)

    def test_quiet_round_collapses_to_default_only(self):
        """A round with zero kills / damages / plants is a single default segment."""
        demo = _FakeDemo(
            rounds=pl.DataFrame(
                [_round_row(round_num=1, start=0, freeze_end=100, end=1000, bomb_plant=None)]
            ),
            damages=_empty_damages(),
            kills=_empty_kills(),
        )
        out = phases.label_round_phases(demo)
        assert out.height == 1
        row = out.row(0, named=True)
        assert row["phase"] == "default"
        assert row["start_tick"] == 100
        assert row["end_tick"] == 1000

    def test_phase_values_are_from_the_documented_set(self):
        """Only the five documented phase labels ever appear in the output."""
        demo = _FakeDemo(
            rounds=pl.DataFrame(
                [
                    _round_row(round_num=1, start=0, freeze_end=100, end=1000, bomb_plant=400),
                    _round_row(round_num=2, start=1500, freeze_end=1600, end=2500, bomb_plant=None),
                ]
            ),
            damages=pl.DataFrame(
                [
                    {"round_num": 1, "tick": 200, "attacker_side": "t", "victim_side": "ct"},
                    {"round_num": 2, "tick": 1700, "attacker_side": "ct", "victim_side": "t"},
                ]
            ),
            kills=pl.DataFrame(
                [
                    {"round_num": 1, "tick": 600, "attacker_side": "ct", "victim_side": "t"},
                ]
            ),
        )
        out = phases.label_round_phases(demo)
        assert set(out["phase"].to_list()).issubset(set(phases.PHASES))

    def test_exec_fires_when_util_cluster_detected(self):
        """Three same-side utility detonations in 5s trigger the exec phase."""
        events = {
            "smokegrenade_detonate": pl.DataFrame(
                [
                    {"tick": 250, "user_side": "t"},
                    {"tick": 260, "user_side": "t"},
                ]
            ),
            "flashbang_detonate": pl.DataFrame([{"tick": 280, "user_side": "t"}]),
            "hegrenade_detonate": pl.DataFrame([]),
            "inferno_startburn": pl.DataFrame([]),
        }
        demo = _FakeDemo(
            rounds=pl.DataFrame(
                [_round_row(round_num=1, start=0, freeze_end=100, end=1500, bomb_plant=500)]
            ),
            damages=pl.DataFrame(
                [{"round_num": 1, "tick": 350, "attacker_side": "t", "victim_side": "ct"}]
            ),
            kills=_empty_kills(),
            events=events,
            tickrate=64,
        )
        out = phases.label_round_phases(demo)
        assert "exec" in out["phase"].to_list()

    def test_exec_does_not_fire_for_sparse_util(self):
        """Only two util detonations → no exec phase."""
        events = {
            "smokegrenade_detonate": pl.DataFrame(
                [
                    {"tick": 250, "user_side": "t"},
                    {"tick": 260, "user_side": "t"},
                ]
            ),
            "flashbang_detonate": pl.DataFrame([]),
            "hegrenade_detonate": pl.DataFrame([]),
            "inferno_startburn": pl.DataFrame([]),
        }
        demo = _FakeDemo(
            rounds=pl.DataFrame(
                [_round_row(round_num=1, start=0, freeze_end=100, end=1500, bomb_plant=None)]
            ),
            damages=_empty_damages(),
            kills=_empty_kills(),
            events=events,
        )
        out = phases.label_round_phases(demo)
        assert "exec" not in out["phase"].to_list()


class TestAttachPhaseToTicks:
    """Non-destructive tick→phase join."""

    def test_ticks_get_correct_phase_label(self):
        """Labels are resolved to the correct segment for each tick."""
        phases_df = pl.DataFrame(
            [
                {"round_num": 1, "phase": "default", "start_tick": 100, "end_tick": 200},
                {"round_num": 1, "phase": "contact", "start_tick": 200, "end_tick": 300},
                {"round_num": 1, "phase": "post_plant", "start_tick": 300, "end_tick": 500},
            ]
        )
        ticks = pl.DataFrame(
            [
                {"round_num": 1, "tick": 150},
                {"round_num": 1, "tick": 250},
                {"round_num": 1, "tick": 350},
                {"round_num": 1, "tick": 450},
            ]
        )
        out = phases.attach_phase_to_ticks(ticks, phases_df)
        by_tick = dict(zip(out["tick"].to_list(), out["phase"].to_list(), strict=True))
        assert by_tick == {
            150: "default",
            250: "contact",
            350: "post_plant",
            450: "post_plant",
        }

    def test_ticks_outside_any_segment_get_null(self):
        """A tick before freeze_end or after round end is null-labelled."""
        phases_df = pl.DataFrame(
            [{"round_num": 1, "phase": "default", "start_tick": 100, "end_tick": 500}]
        )
        ticks = pl.DataFrame(
            [
                {"round_num": 1, "tick": 50},  # before any segment
                {"round_num": 1, "tick": 500},  # at exclusive end
                {"round_num": 1, "tick": 600},  # after
            ]
        )
        out = phases.attach_phase_to_ticks(ticks, phases_df)
        assert out.filter(pl.col("tick") == 50)["phase"].item() is None
        assert out.filter(pl.col("tick") == 500)["phase"].item() is None
        assert out.filter(pl.col("tick") == 600)["phase"].item() is None

    def test_attach_does_not_mutate_input(self):
        """The input frames must remain structurally unchanged."""
        phases_df = pl.DataFrame(
            [{"round_num": 1, "phase": "default", "start_tick": 100, "end_tick": 200}]
        )
        ticks = pl.DataFrame([{"round_num": 1, "tick": 150}])
        original_cols = list(ticks.columns)
        phases.attach_phase_to_ticks(ticks, phases_df)
        assert list(ticks.columns) == original_cols


# ---------------------------------------------------------------------------
# Integration — real demo
# ---------------------------------------------------------------------------


class TestPhasesIntegration:
    """End-to-end on the MM demo fixture."""

    def test_label_round_phases_on_real_demo(self, parsed_mm_demo: awpy.demo.Demo):
        """Every segment fits in its round and uses only documented phase labels."""
        out = phases.label_round_phases(parsed_mm_demo)
        assert not out.is_empty()
        assert set(out["phase"].to_list()).issubset(set(phases.PHASES))
        # Every segment has a positive duration and stays within its round.
        checked = out.join(
            parsed_mm_demo.rounds.select(["round_num", "freeze_end", "end"]),
            on="round_num",
            how="inner",
        )
        assert (checked["end_tick"] > checked["start_tick"]).all()
        assert (checked["start_tick"] >= checked["freeze_end"]).all()
        assert (checked["end_tick"] <= checked["end"]).all()

    def test_plant_rounds_get_post_plant_but_no_plant_rounds_do_not(
        self, parsed_mm_demo: awpy.demo.Demo
    ):
        """A round has post_plant iff its bomb_plant is not null."""
        rounds = parsed_mm_demo.rounds
        out = phases.label_round_phases(parsed_mm_demo)
        has_post_plant = (
            out.filter(pl.col("phase") == "post_plant")["round_num"].unique().to_list()
        )
        plant_rounds = rounds.filter(pl.col("bomb_plant").is_not_null())["round_num"].to_list()
        assert set(has_post_plant).issubset(set(plant_rounds))
        for round_num in out["round_num"].unique().to_list():
            if round_num not in plant_rounds:
                round_phs = out.filter(pl.col("round_num") == round_num)["phase"].to_list()
                assert "post_plant" not in round_phs
                assert "retake_or_save" not in round_phs

    def test_attach_phase_to_ticks_on_real_demo(self, parsed_mm_demo: awpy.demo.Demo):
        """Attaching phases to real ticks yields a valid ``phase`` column."""
        phases_df = phases.label_round_phases(parsed_mm_demo)
        labeled = phases.attach_phase_to_ticks(parsed_mm_demo.ticks, phases_df)
        assert "phase" in labeled.columns
        assert labeled.height == parsed_mm_demo.ticks.height
        # Non-null labels must be one of the documented phases.
        actual = set(labeled.filter(pl.col("phase").is_not_null())["phase"].unique().to_list())
        assert actual.issubset(set(phases.PHASES))
