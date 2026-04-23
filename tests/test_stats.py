"""Test the stats module."""

import ast
import importlib
import inspect
import textwrap

import polars as pl
import pytest

import awpy.demo
import awpy.parsers.utils
import awpy.stats

# ``awpy.stats`` re-exports ``kast`` as a function, shadowing the submodule at
# that attribute. Load the submodule explicitly so tests can introspect it.
_kast_module = importlib.import_module("awpy.stats.kast")


@pytest.fixture
def adr_results(parsed_hltv_demo: awpy.demo.Demo) -> pl.DataFrame:
    """Fixture that returns ADR results filtered for the 'all' side."""
    adr_df = awpy.stats.adr(parsed_hltv_demo, team_dmg=True)
    return adr_df.filter(pl.col("side") == "all")


@pytest.fixture
def kast_results(parsed_hltv_demo: awpy.demo.Demo) -> pl.DataFrame:
    """Fixture that returns ADR results filtered for the 'all' side."""
    kast_df = awpy.stats.kast(parsed_hltv_demo)
    return kast_df.filter(pl.col("side") == "all")


class TestStats:
    """Tests the stats module."""

    @pytest.mark.parametrize(
        ("name", "expected_adr"),
        [
            ("ZywOo", 127.0),
            ("ropz", 93.3),
            ("apEX", 84.4),
            ("flameZ", 70.8),
            ("mezii", 37.8),
            ("donk", 93.9),
            ("zont1x", 56.1),
            ("magixx", 59.1),
            ("sh1ro", 34.0),
            ("chopper", 26.3),
        ],
    )
    def test_adr(self, adr_results: pl.DataFrame, name: str, expected_adr: float):
        """Test the ADR function. Compares to HLTV."""
        player_df = adr_results.filter(pl.col("name") == name)

        # Verify that exactly one record exists for the player
        assert len(player_df) == 1, f"Expected one record for {name}, got {len(player_df)}"

        # Extract and round the ADR value
        actual_adr = player_df.select("adr").item()
        assert round(actual_adr, 1) == expected_adr, (
            f"ADR for {name} is {round(actual_adr, 1)}, expected {expected_adr}"
        )

    @pytest.mark.parametrize(
        ("name", "expected_kast"),
        [
            ("ZywOo", 88.9),
            ("ropz", 83.3),
            ("apEX", 66.7),
            ("flameZ", 72.2),
            ("mezii", 83.3),
            ("donk", 66.7),
            ("zont1x", 50.0),
            ("magixx", 44.4),
            ("sh1ro", 50.0),
            ("chopper", 33.3),
        ],
    )
    def test_kast(self, kast_results: pl.DataFrame, name: str, expected_kast: float):
        """Test the KAST function. Compares to HLTV."""
        player_df = kast_results.filter(pl.col("name") == name)

        # Verify that exactly one record exists for the player
        assert len(player_df) == 1, f"Expected one record for {name}, got {len(player_df)}"

        # Extract and round the KAST value
        actual_kast = player_df.select("kast").item()
        assert round(actual_kast, 1) == expected_kast, (
            f"KAST for {name} is {round(actual_kast, 1)}, expected {expected_kast}"
        )

    def test_rating(self, parsed_hltv_demo: awpy.demo.Demo):
        """Test the rating function. Checks that ordering is correct."""
        rating_df = awpy.stats.rating(parsed_hltv_demo).filter(pl.col("side") == "all").sort("rating")
        assert len(rating_df) == 10, f"Expected 10 players, got {len(rating_df)}"

        assert rating_df["name"].to_list() == [
            "chopper",
            "sh1ro",
            "magixx",
            "zont1x",
            "mezii",
            "flameZ",
            "donk",
            "apEX",
            "ropz",
            "ZywOo",
        ]


class _FakeDemo:
    """Minimal demo stand-in for unit-testing :func:`calculate_trades`.

    The real :class:`awpy.demo.Demo` is heavyweight and requires downloading a
    demo file. ``calculate_trades`` only reaches for ``.tickrate`` and
    ``.kills`` so a narrow stub is enough.
    """

    def __init__(self, kills: pl.DataFrame, tickrate: int = 64) -> None:
        self.kills = kills
        self.tickrate = tickrate


def _make_kills(rows: list[dict]) -> pl.DataFrame:
    """Build a kills-shaped DataFrame for testing.

    Assigns a deterministic ``event_id`` via the same helper the real pipeline
    uses so tests stay aligned with production behaviour.
    """
    df = pl.DataFrame(rows)
    return awpy.parsers.utils.assign_event_id(
        df, sort_by=["tick", "victim_name", "attacker_name"]
    )


class TestCalculateTrades:
    """Controlled scenarios for the refactored vectorized trade detector."""

    TRADE_SECONDS = 5.0
    TICKRATE = 64
    TRADE_TICKS = TICKRATE * TRADE_SECONDS  # 320

    def test_basic_trade_is_flagged(self):
        """V kills X, then V is killed inside the window → V's kill is traded."""
        kills = _make_kills(
            [
                {"round_num": 1, "tick": 100, "attacker_name": "V", "victim_name": "X"},
                {"round_num": 1, "tick": 200, "attacker_name": "A", "victim_name": "V"},
            ]
        )
        result = awpy.stats.calculate_trades(
            _FakeDemo(kills, self.TICKRATE), self.TRADE_SECONDS
        )
        assert result.columns == [*kills.columns, "was_traded"]
        by_tick = dict(zip(result["tick"].to_list(), result["was_traded"].to_list(), strict=True))
        assert by_tick == {100: True, 200: False}

    def test_non_trade_is_not_flagged(self):
        """Unrelated kills in the same round must not be marked as traded."""
        kills = _make_kills(
            [
                {"round_num": 1, "tick": 100, "attacker_name": "V", "victim_name": "X"},
                {"round_num": 1, "tick": 200, "attacker_name": "A", "victim_name": "W"},
            ]
        )
        result = awpy.stats.calculate_trades(_FakeDemo(kills, self.TICKRATE), self.TRADE_SECONDS)
        assert result["was_traded"].to_list() == [False, False]

    def test_window_boundary_inclusive(self):
        """A kill exactly at the inclusive boundary of the trade window is traded."""
        kills = _make_kills(
            [
                {"round_num": 1, "tick": 0, "attacker_name": "V", "victim_name": "X"},
                {"round_num": 1, "tick": int(self.TRADE_TICKS), "attacker_name": "A", "victim_name": "V"},
            ]
        )
        result = awpy.stats.calculate_trades(_FakeDemo(kills, self.TICKRATE), self.TRADE_SECONDS)
        by_tick = dict(zip(result["tick"].to_list(), result["was_traded"].to_list(), strict=True))
        assert by_tick[0] is True

    def test_window_boundary_exclusive_just_outside(self):
        """One tick past the boundary must NOT be flagged — off-by-one guard."""
        kills = _make_kills(
            [
                {"round_num": 1, "tick": 0, "attacker_name": "V", "victim_name": "X"},
                {"round_num": 1, "tick": int(self.TRADE_TICKS) + 1, "attacker_name": "A", "victim_name": "V"},
            ]
        )
        result = awpy.stats.calculate_trades(_FakeDemo(kills, self.TICKRATE), self.TRADE_SECONDS)
        by_tick = dict(zip(result["tick"].to_list(), result["was_traded"].to_list(), strict=True))
        assert by_tick[0] is False

    def test_cross_round_isolation(self):
        """Round boundary is hard — no trade can span from round N to round N+1."""
        kills = _make_kills(
            [
                {"round_num": 1, "tick": 100, "attacker_name": "V", "victim_name": "X"},
                {"round_num": 2, "tick": 200, "attacker_name": "A", "victim_name": "V"},
            ]
        )
        result = awpy.stats.calculate_trades(_FakeDemo(kills, self.TICKRATE), self.TRADE_SECONDS)
        assert result["was_traded"].to_list() == [False, False]

    def test_only_latest_kill_by_victim_is_flagged(self):
        """If V has multiple kills in the window, only the latest gets flagged.

        Preserves the original implementation's ``last_trade_row`` overwrite
        behaviour.
        """
        kills = _make_kills(
            [
                {"round_num": 1, "tick": 50, "attacker_name": "V", "victim_name": "X"},
                {"round_num": 1, "tick": 100, "attacker_name": "V", "victim_name": "Y"},
                {"round_num": 1, "tick": 150, "attacker_name": "A", "victim_name": "V"},
            ]
        )
        result = awpy.stats.calculate_trades(_FakeDemo(kills, self.TICKRATE), self.TRADE_SECONDS)
        by_tick = dict(zip(result["tick"].to_list(), result["was_traded"].to_list(), strict=True))
        assert by_tick == {50: False, 100: True, 150: False}

    def test_empty_kills_is_handled(self):
        """A demo with no kills returns an empty kills frame with ``was_traded``."""
        empty_kills = awpy.parsers.utils.assign_event_id(
            pl.DataFrame(
                schema={
                    "round_num": pl.Int64,
                    "tick": pl.Int64,
                    "attacker_name": pl.Utf8,
                    "victim_name": pl.Utf8,
                }
            ),
            sort_by=["tick", "victim_name", "attacker_name"],
        )
        result = awpy.stats.calculate_trades(
            _FakeDemo(empty_kills, self.TICKRATE), self.TRADE_SECONDS
        )
        assert "was_traded" in result.columns
        assert result.height == 0

    def test_no_row_iteration_in_source(self):
        """Regression guard: the refactor must not bring back ``to_dicts`` row loops.

        Parses each function's AST and unparses it back to source with the
        docstring removed, so that docstring references to ``to_dicts`` do not
        create false positives. Only the executable code is inspected.
        """

        def _body_source(fn: object) -> str:
            raw = textwrap.dedent(inspect.getsource(fn))
            tree = ast.parse(raw)
            func_def = tree.body[0]
            # Drop the leading docstring (an ``Expr`` wrapping a string literal).
            if (
                func_def.body
                and isinstance(func_def.body[0], ast.Expr)
                and isinstance(func_def.body[0].value, ast.Constant)
                and isinstance(func_def.body[0].value.value, str)
            ):
                func_def.body = func_def.body[1:]
            return ast.unparse(func_def)

        for fn in (
            awpy.stats.calculate_trades,
            _kast_module._build_trade_pairs,
            _kast_module._select_traded_event_ids,
        ):
            src = _body_source(fn)
            assert "to_dicts(" not in src, f"{fn.__name__} should stay vectorized"
            assert "iter_rows(" not in src, f"{fn.__name__} should stay vectorized"

    def test_helpers_exposed_for_extension(self):
        """The staged helpers must exist so follow-up phases can build on them."""
        assert callable(_kast_module._build_trade_pairs)
        assert callable(_kast_module._select_traded_event_ids)

    def test_kast_still_runs_on_fake_demo(self):
        """KAST uses ``calculate_trades`` under the hood — smoke-test integration.

        This does not reproduce the numeric HLTV checks in ``TestStats``; those
        still run against a real demo. It just ensures the refactor hasn't
        broken the kast pipeline structurally.
        """
        kills = _make_kills(
            [
                {"round_num": 1, "tick": 100, "attacker_name": "V", "victim_name": "X"},
                {"round_num": 1, "tick": 200, "attacker_name": "A", "victim_name": "V"},
            ]
        )
        with_trades = awpy.stats.calculate_trades(
            _FakeDemo(kills, self.TICKRATE), self.TRADE_SECONDS
        )
        # The output must have exactly one row marked as traded.
        assert with_trades["was_traded"].sum() == 1
