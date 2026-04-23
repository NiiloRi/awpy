"""Test the Demo object."""

import contextlib
import json
import os
import pathlib
import zipfile
from unittest import mock

import polars as pl
import pytest

import awpy.demo
import awpy.parsers.utils
import awpy.stats


class TestDemo:
    """Tests the Demo object."""

    def test_invalid_filepath(self):
        """Test the Demo object with an invalid filepath."""
        with pytest.raises(FileNotFoundError):
            awpy.demo.Demo("xyz.dem")

    def test_hltv_demo(self, parsed_hltv_demo: awpy.demo.Demo):
        """Test the Demo object with an HLTV demo."""
        assert parsed_hltv_demo.header["map_name"] == "de_nuke"

    def test_faceit_demo(self, parsed_faceit_demo: awpy.demo.Demo):
        """Test the Demo object with a FACEIT demo."""
        assert parsed_faceit_demo.header["map_name"] == "de_mirage"

    def test_mm_demo(self, parsed_mm_demo: awpy.demo.Demo):
        """Test the Demo object with an MM demo."""
        assert parsed_mm_demo.header["map_name"] == "de_ancient"

    def test_compress(self, parsed_hltv_demo: awpy.demo.Demo):
        """Test that the demo is zipped."""
        parsed_hltv_demo.compress()

        zip_name = "vitality-vs-spirit-m2-nuke.zip"
        assert os.path.exists(zip_name)

        with zipfile.ZipFile(zip_name, "r") as zipf:
            # Check if all expected files are in the zip
            expected_files = [
                "kills.parquet",
                "damages.parquet",
                "footsteps.parquet",
                "shots.parquet",
                "grenades.parquet",
                "smokes.parquet",
                "infernos.parquet",
                "bomb.parquet",
                "ticks.parquet",
                "rounds.parquet",
                "header.json",
            ]
            zipped_files = [pathlib.Path(file).name for file in zipf.namelist()]
            assert all(pathlib.Path(file).name in zipped_files for file in expected_files)

            # Check if there is an events/ folder and it contains files
            events_files = [file for file in zipf.namelist() if file.endswith(".parquet")]
            assert len(events_files) > 0

            # Check content of header as an example
            with zipf.open("header.json") as f:
                header = json.load(f)
                assert header["map_name"] == "de_nuke"

    def test_hltv_ticks_end_official_end(self, parsed_hltv_demo: awpy.demo.Demo):
        """Test the ticks DataFrame for an HLTV demo (end to official end)."""
        for end, official_end in zip(
            # Do not parse the last element, which is the last round
            parsed_hltv_demo.rounds["end"].to_list()[:-1],
            parsed_hltv_demo.rounds["official_end"].to_list()[:-1],
            strict=False,
        ):
            assert not parsed_hltv_demo.ticks.filter(
                pl.col("tick") >= end,
                pl.col("tick") <= official_end,
            ).is_empty()

    def test_hltv_ticks_start_freeze(self, parsed_hltv_demo: awpy.demo.Demo):
        """Test the ticks DataFrame for an HLTV demo (start to freeze end)."""
        for start, freeze_end in zip(
            parsed_hltv_demo.rounds["start"].to_list(),
            parsed_hltv_demo.rounds["freeze_end"].to_list(),
            strict=False,
        ):
            assert not parsed_hltv_demo.ticks.filter(pl.col("tick") >= start, pl.col("tick") < freeze_end).is_empty()

    def test_hltv_ticks_freeze_end(self, parsed_hltv_demo: awpy.demo.Demo):
        """Test the ticks DataFrame for an HLTV demo (freeze end to end)."""
        for freeze_end, end in zip(
            parsed_hltv_demo.rounds["freeze_end"].to_list(),
            parsed_hltv_demo.rounds["end"].to_list(),
            strict=False,
        ):
            assert not parsed_hltv_demo.ticks.filter(pl.col("tick") >= freeze_end, pl.col("tick") < end).is_empty()

    def test_hltv_rounds(self, parsed_hltv_demo: awpy.demo.Demo):
        """Test the rounds DataFrame for an HLTV demo."""
        assert parsed_hltv_demo.rounds["reason"].to_list() == [
            "ct_killed",
            "ct_killed",
            "ct_killed",
            "t_killed",
            "ct_killed",
            "bomb_exploded",
            "t_killed",
            "time_ran_out",
            "bomb_exploded",
            "ct_killed",
            "ct_killed",
            "t_killed",
            "t_killed",
            "t_killed",
            "bomb_exploded",
            "t_killed",
            "t_killed",
            "t_killed",
        ]

    def test_hltv_kills(self, parsed_hltv_demo: awpy.demo.Demo):
        """Test the kills DataFrame for an HLTV demo."""
        # Total kills
        assert len(parsed_hltv_demo.kills) == 111

    def test_hltv_damages(self, parsed_hltv_demo: awpy.demo.Demo):
        """Test the damages DataFrame for an HLTV demo."""
        assert not parsed_hltv_demo.damages.is_empty()

    def test_faceit_rounds(self, parsed_faceit_demo: awpy.demo.Demo):
        """Test the rounds DataFrame for a FACEIT demo."""
        assert len(parsed_faceit_demo.rounds) == 24

    def test_faceit_kills(self, parsed_faceit_demo: awpy.demo.Demo):
        """Test the kills DataFrame for a FACEIT demo."""
        assert len(parsed_faceit_demo.kills.filter(pl.col("attacker_side") != pl.col("victim_side"))) == 165

    def test_mm_rounds(self, parsed_mm_demo: awpy.demo.Demo):
        """Test the rounds DataFrame for an MM demo."""
        assert parsed_mm_demo.rounds["reason"].to_list() == [
            "ct_killed",
            "t_killed",
            "t_killed",
            "t_killed",
            "t_killed",
            "t_killed",
            "ct_killed",
            "t_surrender",
        ]

    def test_mm_kills(self, parsed_mm_demo: awpy.demo.Demo):
        """Test the kills DataFrame for an MM demo."""
        assert len(parsed_mm_demo.kills.filter(pl.col("attacker_side") != pl.col("victim_side"))) == 42

    def test_mm_default_events_matches_shared_defaults(self, parsed_mm_demo: awpy.demo.Demo):
        """The ``default_events`` property on a real Demo must track ``DEFAULT_PARSE_DEFAULTS``."""
        assert parsed_mm_demo.default_events == list(awpy.demo.DEFAULT_PARSE_DEFAULTS.events)

    def test_mm_parse_events_contains_defaults(self, parsed_mm_demo: awpy.demo.Demo):
        """A default parse should populate events from the shared defaults plus round_start/round_end."""
        expected = set(awpy.demo.DEFAULT_PARSE_DEFAULTS.events) | {"round_start", "round_end"}
        assert expected.issubset(parsed_mm_demo.events.keys())

    def test_mm_parse_custom_events_override(self, parsed_mm_demo: awpy.demo.Demo):
        """Calling ``parse`` with a narrow events list must restrict the parsed output."""
        dem = awpy.demo.Demo(path=parsed_mm_demo.path)
        dem.parse(events=["player_death"])
        # Only the override event (plus round_start / round_end which parse_events
        # always requests separately) should be present.
        assert set(dem.events.keys()) == {"player_death", "round_start", "round_end"}

    def test_mm_parse_custom_player_props_override(self, parsed_mm_demo: awpy.demo.Demo):
        """Custom ``player_props`` should appear as tick columns alongside the core defaults."""
        dem = awpy.demo.Demo(path=parsed_mm_demo.path)
        dem.parse(player_props=["pitch", "yaw"])
        tick_columns = set(dem.ticks.columns)
        for prop in ("pitch", "yaw"):
            assert prop in tick_columns
        # Core defaults survive — spot-check a couple. Note: ``fix_common_names``
        # renames ``last_place_name`` -> ``place`` and ``team_name`` -> ``side``.
        for prop in ("X", "Y", "Z", "health", "side", "place"):
            assert prop in tick_columns

    def test_mm_parse_calls_parse_ticks_once(self, parsed_mm_demo: awpy.demo.Demo):
        """Regression guard: ``Demo.parse`` must do only a single tick parse.

        Prior to this phase, ``Demo.parse`` invoked ``parse_ticks`` twice — once
        with world props to find valid in-play ticks and once with player props
        for ``self.ticks``. The refactor collapses these into a single call.
        """
        dem = awpy.demo.Demo(path=parsed_mm_demo.path)
        with mock.patch.object(
            awpy.demo.Demo,
            "parse_ticks",
            autospec=True,
            side_effect=awpy.demo.Demo.parse_ticks,
        ) as parse_ticks_spy:
            dem.parse()
        assert parse_ticks_spy.call_count == 1

    def test_mm_in_play_ticks_and_self_ticks_still_populated(self, parsed_mm_demo: awpy.demo.Demo):
        """``self.in_play_ticks`` and ``self.ticks`` must still be produced correctly."""
        assert parsed_mm_demo.in_play_ticks is not None
        assert len(parsed_mm_demo.in_play_ticks) > 0
        # Every tick in ``self.ticks`` must be an in-play tick.
        in_play_set = set(parsed_mm_demo.in_play_ticks.to_list())
        tick_set = set(parsed_mm_demo.ticks["tick"].to_list())
        assert tick_set.issubset(in_play_set)
        # Every row in ``self.ticks`` must carry a non-null round number.
        assert parsed_mm_demo.ticks.filter(pl.col("round_num").is_null()).is_empty()

    def test_mm_ticks_columns_exclude_world_helpers(self, parsed_mm_demo: awpy.demo.Demo):
        """``self.ticks`` should not leak the world-state helper columns."""
        tick_columns = set(parsed_mm_demo.ticks.columns)
        for world_col in awpy.demo.DEFAULT_PARSE_DEFAULTS.world_props:
            assert world_col not in tick_columns

    @pytest.mark.parametrize(
        "table_attr",
        ["kills", "damages", "shots", "footsteps", "grenades", "bomb", "infernos", "smokes"],
    )
    def test_mm_event_id_present_and_unique(self, parsed_mm_demo: awpy.demo.Demo, table_attr: str):
        """Every event-like parsed table must carry a unique ``event_id`` column."""
        table: pl.DataFrame = getattr(parsed_mm_demo, table_attr)
        assert "event_id" in table.columns, f"{table_attr} is missing event_id"
        if table.is_empty():
            return
        n_unique = table.select(pl.col("event_id").n_unique()).item()
        assert n_unique == table.height, f"{table_attr} has duplicate event_id values"
        # event_id must not be null on non-empty tables.
        assert table.filter(pl.col("event_id").is_null()).is_empty()

    @pytest.mark.parametrize(
        "table_attr",
        ["kills", "damages", "shots", "footsteps", "bomb", "infernos", "smokes"],
    )
    def test_mm_event_id_is_deterministic_across_reparses(
        self, parsed_mm_demo: awpy.demo.Demo, table_attr: str
    ):
        """Re-parsing the same demo must produce identical ``event_id`` ordering.

        Determinism is what makes ``event_id`` safe to use as a join key across
        separate parse runs — e.g., comparing a cached analytics snapshot against
        a fresh parse, or linking rows across tables in follow-up phases.
        """
        fresh = awpy.demo.Demo(path=parsed_mm_demo.path)
        fresh.parse()
        reference: pl.DataFrame = getattr(parsed_mm_demo, table_attr)
        repeat: pl.DataFrame = getattr(fresh, table_attr)
        assert reference.height == repeat.height
        assert reference["event_id"].to_list() == repeat["event_id"].to_list()

    def test_mm_grenades_event_id_is_dense_range(self, parsed_mm_demo: awpy.demo.Demo):
        """``grenades.event_id`` should be the contiguous range [0, n)."""
        grenades = parsed_mm_demo.grenades
        if grenades.is_empty():
            pytest.skip("no grenades in demo")
        assert grenades["event_id"].to_list() == list(range(grenades.height))

    def test_mm_stats_still_work_with_event_id(self, parsed_mm_demo: awpy.demo.Demo):
        """Existing stats entrypoints must keep working now that ``event_id`` is added.

        This is a light smoke test — the HLTV-based tests in ``test_stats.py``
        still cover the numeric correctness.
        """
        trades = awpy.stats.calculate_trades(parsed_mm_demo)
        assert "event_id" in trades.columns
        assert "was_traded" in trades.columns
        adr_df = awpy.stats.adr(parsed_mm_demo)
        assert not adr_df.is_empty()
        kast_df = awpy.stats.kast(parsed_mm_demo)
        assert not kast_df.is_empty()


class TestAssignEventId:
    """Unit tests for :func:`awpy.parsers.utils.assign_event_id`."""

    def test_adds_column_with_default_name(self):
        """Helper adds the default ``event_id`` column."""
        df = pl.DataFrame({"tick": [3, 1, 2], "steamid": [10, 10, 10]})
        tagged = awpy.parsers.utils.assign_event_id(df, sort_by=["tick"])
        assert "event_id" in tagged.columns

    def test_ids_are_unique_and_dense(self):
        """Every row gets a unique id drawn from ``[0, n)``."""
        df = pl.DataFrame({"tick": [5, 2, 8, 2, 4], "steamid": [1, 2, 3, 1, 2]})
        tagged = awpy.parsers.utils.assign_event_id(df, sort_by=["tick", "steamid"])
        assert tagged["event_id"].to_list() == [0, 1, 2, 3, 4]
        assert tagged.select(pl.col("event_id").n_unique()).item() == tagged.height

    def test_ids_reflect_sort_order(self):
        """ID 0 belongs to the row that sorts first under the supplied keys."""
        df = pl.DataFrame({"tick": [30, 10, 20], "name": ["c", "a", "b"]})
        tagged = awpy.parsers.utils.assign_event_id(df, sort_by=["tick"])
        # After sort-by-tick, id 0 must belong to the lowest-tick row.
        first = tagged.filter(pl.col("event_id") == 0).to_dicts()[0]
        assert first["tick"] == 10
        assert first["name"] == "a"

    def test_deterministic_across_runs(self):
        """Same input + same sort keys must produce the same id assignment."""
        payload = {"tick": [1, 2, 1, 3, 2], "steamid": [10, 20, 20, 10, 10]}
        a = awpy.parsers.utils.assign_event_id(pl.DataFrame(payload), sort_by=["tick", "steamid"])
        b = awpy.parsers.utils.assign_event_id(pl.DataFrame(payload), sort_by=["tick", "steamid"])
        assert a.equals(b)

    def test_empty_frame_gets_empty_id_column(self):
        """An empty DataFrame still gets the id column for schema stability."""
        empty = pl.DataFrame(schema={"tick": pl.Int64})
        tagged = awpy.parsers.utils.assign_event_id(empty, sort_by=["tick"])
        assert "event_id" in tagged.columns
        assert tagged.height == 0

    def test_missing_sort_keys_are_silently_ignored(self):
        """A caller may pass keys that don't exist on this schema; that's fine."""
        df = pl.DataFrame({"tick": [2, 1]})
        tagged = awpy.parsers.utils.assign_event_id(df, sort_by=["tick", "nonexistent_col"])
        # Row ordering still respects the present key.
        assert tagged["tick"].to_list() == [1, 2]
        assert tagged["event_id"].to_list() == [0, 1]

    def test_custom_id_column_name(self):
        """Callers can override the id column name via ``id_col``."""
        df = pl.DataFrame({"tick": [1, 2]})
        tagged = awpy.parsers.utils.assign_event_id(df, sort_by=["tick"], id_col="kill_id")
        assert "kill_id" in tagged.columns
        assert "event_id" not in tagged.columns


class TestDemoParseDefaults:
    """Tests for the centralized :class:`DemoParseDefaults` and backward-compat aliases."""

    def test_parse_defaults_is_frozen(self):
        """The shared defaults instance should be immutable."""
        with pytest.raises(Exception):  # noqa: B017, PT011  (FrozenInstanceError)
            awpy.demo.DEFAULT_PARSE_DEFAULTS.events = ()  # type: ignore[misc]

    def test_parse_defaults_fields_are_tuples(self):
        """Each field on the defaults dataclass must be a tuple of strings."""
        defaults = awpy.demo.DEFAULT_PARSE_DEFAULTS
        for field in (defaults.events, defaults.player_props, defaults.world_props):
            assert isinstance(field, tuple)
            assert all(isinstance(item, str) for item in field)
            assert len(field) > 0

    def test_module_constants_match_defaults(self):
        """Module-level aliases must be exact derivations of ``DEFAULT_PARSE_DEFAULTS``."""
        defaults = awpy.demo.DEFAULT_PARSE_DEFAULTS
        assert list(defaults.events) == awpy.demo.DEFAULT_EVENT_LIST
        assert list(defaults.player_props) == awpy.demo.DEFAULT_PLAYER_PROPS
        assert list(defaults.world_props) == awpy.demo.DEFAULT_WORLD_PROPS

    def test_default_events_property_uses_shared_defaults(self, tmp_path: pathlib.Path):
        """``Demo.default_events`` must return a copy of the shared defaults."""
        dem_path = tmp_path / "fake.dem"
        dem_path.write_bytes(b"")  # existence only — we patch the parser below
        with mock.patch("awpy.demo.DemoParser") as parser_cls:
            parser_cls.return_value.parse_header.return_value = {}
            demo = awpy.demo.Demo(path=dem_path)

        assert demo.default_events == list(awpy.demo.DEFAULT_PARSE_DEFAULTS.events)
        # Returned list must be a copy so mutation cannot corrupt the shared defaults.
        demo.default_events.append("spoofed_event")
        assert "spoofed_event" not in awpy.demo.DEFAULT_PARSE_DEFAULTS.events

    def test_defaults_contain_expected_core_entries(self):
        """Spot-check a few entries that downstream code relies on."""
        defaults = awpy.demo.DEFAULT_PARSE_DEFAULTS
        # Events drive grenades, bomb, kills, damages, etc. in Demo.
        for event in (
            "player_death",
            "player_hurt",
            "weapon_fire",
            "bomb_planted",
            "smokegrenade_detonate",
            "inferno_startburn",
        ):
            assert event in defaults.events
        # round_start / round_end are requested separately in parse_events.
        assert "round_start" not in defaults.events
        assert "round_end" not in defaults.events
        # Core player columns required by downstream parsers/analytics.
        for prop in ("X", "Y", "Z", "health", "team_name"):
            assert prop in defaults.player_props
        # World state columns required by get_valid_ticks.
        for prop in ("game_time", "is_freeze_period", "is_match_started", "game_phase"):
            assert prop in defaults.world_props


class TestDemoParseOverrides:
    """Tests that ``Demo.parse`` honours caller-supplied overrides.

    These tests stub the underlying :class:`demoparser2.DemoParser` so they
    can run without downloading any real demo files.
    """

    def _make_stub_demo(self, tmp_path: pathlib.Path) -> tuple[awpy.demo.Demo, mock.MagicMock]:
        """Build a ``Demo`` with a mocked parser wired through ``parse_events``."""
        dem_path = tmp_path / "fake.dem"
        dem_path.write_bytes(b"")
        with mock.patch("awpy.demo.DemoParser") as parser_cls:
            parser_mock = parser_cls.return_value
            parser_mock.parse_header.return_value = {"map_name": "de_test"}
            demo = awpy.demo.Demo(path=dem_path)
        return demo, parser_mock

    @staticmethod
    def _empty_round_end_df():  # noqa: ANN205
        """A pandas DataFrame shaped like ``round_end`` for the downstream filter."""
        return pl.DataFrame({"winner": []}, schema={"winner": pl.Utf8}).to_pandas()

    def test_parse_events_uses_default_events_when_none(self, tmp_path: pathlib.Path):
        """``parse_events`` called with defaults routes through the shared defaults."""
        demo, parser_mock = self._make_stub_demo(tmp_path)
        parser_mock.parse_events.return_value = []
        parser_mock.parse_event.return_value = self._empty_round_end_df()

        demo.parse_events(
            events_to_parse=demo.default_events,
            player_props=list(awpy.demo.DEFAULT_PARSE_DEFAULTS.player_props),
            other_props=None,
        )

        called_events = parser_mock.parse_events.call_args.args[0]
        assert called_events == list(awpy.demo.DEFAULT_PARSE_DEFAULTS.events)

    def test_parse_events_forwards_override_events(self, tmp_path: pathlib.Path):
        """Custom events passed to ``parse_events`` must reach the underlying parser."""
        demo, parser_mock = self._make_stub_demo(tmp_path)
        parser_mock.parse_events.return_value = []
        parser_mock.parse_event.return_value = self._empty_round_end_df()

        custom_events = ["player_death", "bomb_planted"]
        demo.parse_events(events_to_parse=custom_events, player_props=[], other_props=None)

        called_events = parser_mock.parse_events.call_args.args[0]
        assert called_events == custom_events

    def test_parse_ticks_merges_player_and_other_props(self, tmp_path: pathlib.Path):
        """Caller-supplied props get concatenated when requesting tick data."""
        demo, parser_mock = self._make_stub_demo(tmp_path)
        parser_mock.parse_ticks.return_value = pl.DataFrame().to_pandas()

        demo.parse_ticks(player_props=["pitch", "yaw"], other_props=["game_time"])

        wanted = parser_mock.parse_ticks.call_args.kwargs["wanted_props"]
        assert wanted == ["pitch", "yaw", "game_time"]

    def test_parse_defaults_are_not_mutated_between_calls(self, tmp_path: pathlib.Path):
        """Invoking ``Demo.parse`` must never mutate the shared defaults tuple."""
        demo, parser_mock = self._make_stub_demo(tmp_path)
        parser_mock.parse_events.return_value = []
        parser_mock.parse_event.return_value = pl.DataFrame().to_pandas()
        parser_mock.parse_ticks.return_value = pl.DataFrame().to_pandas()

        events_before = tuple(awpy.demo.DEFAULT_PARSE_DEFAULTS.events)
        player_before = tuple(awpy.demo.DEFAULT_PARSE_DEFAULTS.player_props)
        world_before = tuple(awpy.demo.DEFAULT_PARSE_DEFAULTS.world_props)

        # Sanity call — no real demo, so we only exercise the defaults branch
        # up to the first parser call. Downstream transforms need real event
        # data, which is fine — the defaults plumbing is all we're exercising.
        with contextlib.suppress(Exception):
            demo.parse_events(
                events_to_parse=None,
                player_props=None,
                other_props=["extra"],
            )

        assert awpy.demo.DEFAULT_PARSE_DEFAULTS.events == events_before
        assert awpy.demo.DEFAULT_PARSE_DEFAULTS.player_props == player_before
        assert awpy.demo.DEFAULT_PARSE_DEFAULTS.world_props == world_before
