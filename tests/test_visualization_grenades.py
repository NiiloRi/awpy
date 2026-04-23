"""Tests for :mod:`awpy.visualization.grenades`.

Two layers of tests:

* Prepare-helper tests use synthetic Polars frames to verify the data
  layer (filtering, top-N collapse, setup-signature narrowing, player
  fingerprint selection) deterministically — no matplotlib, no map
  images required.
* Plot-function smoke tests require map images to be installed (via
  ``awpy get maps``). They're gated with :func:`pytest.importorskip`
  / a ``pytest.mark.skipif`` so the suite still runs in hermetic
  environments.
"""

from __future__ import annotations

import matplotlib as mpl

mpl.use("Agg")  # non-interactive backend for tests

import polars as pl
import pytest
from matplotlib.axes import Axes
from matplotlib.figure import Figure

import awpy.data
from awpy.visualization import grenades as gv

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _enriched_rows(rows: list[dict]) -> pl.DataFrame:
    """Build a grenade_events_enriched-shaped frame."""
    schema = {
        "entity_id": pl.Int64,
        "map_name": pl.Utf8,
        "round_num": pl.UInt32,
        "thrower_steamid": pl.UInt64,
        "thrower_name": pl.Utf8,
        "thrower_side": pl.Utf8,
        "grenade_type": pl.Utf8,
        "start_tick": pl.Int64,
        "end_tick": pl.Int64,
        "start_X": pl.Float64,
        "start_Y": pl.Float64,
        "start_Z": pl.Float64,
        "end_X": pl.Float64,
        "end_Y": pl.Float64,
        "end_Z": pl.Float64,
        "throw_X": pl.Float64,
        "throw_Y": pl.Float64,
        "throw_Z": pl.Float64,
        "landing_X": pl.Float64,
        "landing_Y": pl.Float64,
        "landing_Z": pl.Float64,
        "thrower_place": pl.Utf8,
        "landing_place": pl.Utf8,
        "phase": pl.Utf8,
    }
    return pl.DataFrame(rows, schema=schema)


def _enriched_row(
    *,
    entity_id: int,
    round_num: int,
    thrower_steamid: int,
    thrower_name: str,
    thrower_side: str,
    grenade_type: str = "CSmokeGrenade",
    start_tick: int = 100,
    end_tick: int = 200,
    throw_xy: tuple[float, float] = (0.0, 0.0),
    landing_xy: tuple[float, float] = (500.0, 0.0),
    thrower_place: str = "Banana",
    landing_place: str = "A Site",
    phase: str | None = None,
    map_name: str = "de_ancient",
) -> dict:
    tx, ty = throw_xy
    lx, ly = landing_xy
    return {
        "entity_id": entity_id,
        "map_name": map_name,
        "round_num": round_num,
        "thrower_steamid": thrower_steamid,
        "thrower_name": thrower_name,
        "thrower_side": thrower_side,
        "grenade_type": grenade_type,
        "start_tick": start_tick,
        "end_tick": end_tick,
        "start_X": tx,
        "start_Y": ty,
        "start_Z": 0.0,
        "end_X": lx,
        "end_Y": ly,
        "end_Z": 0.0,
        "throw_X": tx,
        "throw_Y": ty,
        "throw_Z": 0.0,
        "landing_X": lx,
        "landing_Y": ly,
        "landing_Z": 0.0,
        "thrower_place": thrower_place,
        "landing_place": landing_place,
        "phase": phase,
    }


@pytest.fixture
def small_enriched() -> pl.DataFrame:
    """Three smokes + one flash across two sides, two players."""
    return _enriched_rows(
        [
            _enriched_row(
                entity_id=1, round_num=1, thrower_steamid=10,
                thrower_name="taco", thrower_side="t",
                throw_xy=(100.0, 200.0), landing_xy=(800.0, 200.0),
                thrower_place="Banana", landing_place="A Site",
            ),
            _enriched_row(
                entity_id=2, round_num=1, thrower_steamid=10,
                thrower_name="taco", thrower_side="t",
                throw_xy=(120.0, 210.0), landing_xy=(820.0, 210.0),
                thrower_place="Banana", landing_place="A Site",
            ),
            _enriched_row(
                entity_id=3, round_num=2, thrower_steamid=20,
                thrower_name="cold", thrower_side="ct",
                throw_xy=(5000.0, 5000.0), landing_xy=(2000.0, 2000.0),
                thrower_place="CT Spawn", landing_place="Mid",
            ),
            _enriched_row(
                entity_id=4, round_num=1, thrower_steamid=10,
                thrower_name="taco", thrower_side="t",
                grenade_type="CFlashbang",
                throw_xy=(300.0, 300.0), landing_xy=(400.0, 400.0),
                thrower_place="Banana", landing_place="A Main",
            ),
        ]
    )


# ---------------------------------------------------------------------------
# prepare_grenade_source_points
# ---------------------------------------------------------------------------


class TestPrepareSourcePoints:
    """Filtering for the source heatmap data path."""

    def test_default_picks_only_smokes(self, small_enriched: pl.DataFrame):
        """The default ``grenade_type_filter='smoke'`` drops flashes."""
        pts = gv.prepare_grenade_source_points(small_enriched)
        # 3 smokes out of 4 total.
        assert len(pts) == 3

    def test_side_filter(self, small_enriched: pl.DataFrame):
        """Only T-side rows pass when ``side='t'``."""
        pts = gv.prepare_grenade_source_points(small_enriched, side="t")
        assert len(pts) == 2  # both T-side smokes

    def test_player_name_filter(self, small_enriched: pl.DataFrame):
        """Only rows matching ``player_name`` are kept."""
        pts = gv.prepare_grenade_source_points(small_enriched, player_name="cold")
        # ``cold`` threw one smoke on CT.
        assert len(pts) == 1
        assert pts[0][0] == 5000.0

    def test_grenade_type_flash(self, small_enriched: pl.DataFrame):
        """Passing ``grenade_type_filter='flash'`` picks only the flashbang."""
        pts = gv.prepare_grenade_source_points(small_enriched, grenade_type_filter="flash")
        assert len(pts) == 1
        assert pts[0][0] == 300.0

    def test_grenade_type_none_returns_all(self, small_enriched: pl.DataFrame):
        """``grenade_type_filter=None`` disables the filter and returns every row."""
        pts = gv.prepare_grenade_source_points(small_enriched, grenade_type_filter=None)
        assert len(pts) == 4

    def test_unknown_grenade_type_raises(self, small_enriched: pl.DataFrame):
        """Unknown filter names raise a clear ``ValueError``."""
        with pytest.raises(ValueError, match="Unknown grenade_type_filter"):
            gv.prepare_grenade_source_points(small_enriched, grenade_type_filter="bazooka")

    def test_empty_input_returns_empty_list(self):
        """No rows → empty list (no crash)."""
        empty = _enriched_rows([])
        assert gv.prepare_grenade_source_points(empty) == []

    def test_uses_throw_columns_not_landing(self, small_enriched: pl.DataFrame):
        """Confirm the returned points are from ``throw_*`` not ``landing_*``."""
        pts = gv.prepare_grenade_source_points(small_enriched, player_name="taco", side="t")
        # Taco throws from (100, 200) and (120, 210).
        xs = {int(p[0]) for p in pts}
        assert xs == {100, 120}

    def test_is_deterministic(self, small_enriched: pl.DataFrame):
        """Repeated calls on the same input produce the same output."""
        a = gv.prepare_grenade_source_points(small_enriched)
        b = gv.prepare_grenade_source_points(small_enriched)
        assert a == b


# ---------------------------------------------------------------------------
# prepare_grenade_landing_points
# ---------------------------------------------------------------------------


class TestPrepareLandingPoints:
    """Filtering for the landing heatmap data path."""

    def test_uses_landing_columns(self, small_enriched: pl.DataFrame):
        """Confirm the returned points are from ``landing_*`` not ``throw_*``."""
        pts = gv.prepare_grenade_landing_points(small_enriched, player_name="taco", side="t")
        xs = {int(p[0]) for p in pts}
        assert xs == {800, 820}

    def test_landing_place_filter(self, small_enriched: pl.DataFrame):
        """Only rows with matching ``landing_place`` pass."""
        pts = gv.prepare_grenade_landing_points(
            small_enriched, landing_place="Mid"
        )
        assert len(pts) == 1

    def test_empty_input_returns_empty_list(self):
        """No rows → empty list."""
        assert gv.prepare_grenade_landing_points(_enriched_rows([])) == []


# ---------------------------------------------------------------------------
# prepare_source_landing_arrows
# ---------------------------------------------------------------------------


class TestPrepareArrows:
    """Arrow-frame assembly for the source → landing view."""

    def test_basic_one_row_per_grenade(self, small_enriched: pl.DataFrame):
        """Without ``top_n``, we get one row per filtered grenade."""
        arrows = gv.prepare_source_landing_arrows(small_enriched)
        assert arrows.height == 3  # 3 smokes
        assert arrows["usage_count"].to_list() == [1, 1, 1]

    def test_top_n_collapses_duplicates(self, small_enriched: pl.DataFrame):
        """Two smokes in the same (source, landing) pair collapse with top_n."""
        arrows = gv.prepare_source_landing_arrows(small_enriched, top_n=5)
        # Taco's two Banana→A Site smokes merge into one cell.
        cell = arrows.filter(
            (pl.col("thrower_place") == "Banana") & (pl.col("landing_place") == "A Site")
        )
        assert cell.row(0, named=True)["usage_count"] == 2

    def test_top_n_is_truncated(self, small_enriched: pl.DataFrame):
        """``top_n=1`` keeps only the single most-used cell."""
        arrows = gv.prepare_source_landing_arrows(small_enriched, top_n=1)
        assert arrows.height == 1
        # The busiest cell is Banana → A Site with count=2.
        row = arrows.row(0, named=True)
        assert row["thrower_place"] == "Banana"
        assert row["landing_place"] == "A Site"
        assert row["usage_count"] == 2

    def test_setup_signature_narrows(self, small_enriched: pl.DataFrame):
        """Passing a ``setup_signature`` narrows to grenades in that setup."""
        # Build a tiny setups frame that covers taco's round-1 smokes.
        setups = pl.DataFrame(
            [
                {
                    "round_num": pl.Series([1], dtype=pl.UInt32)[0],
                    "side": "t",
                    "start_tick": 50,
                    "end_tick": 300,
                    "setup_signature": "sig_banana_asite",
                },
            ],
            schema={
                "round_num": pl.UInt32,
                "side": pl.Utf8,
                "start_tick": pl.Int64,
                "end_tick": pl.Int64,
                "setup_signature": pl.Utf8,
            },
        )
        arrows = gv.prepare_source_landing_arrows(
            small_enriched,
            setup_signature="sig_banana_asite",
            setups=setups,
        )
        # Only the two smokes in round 1 T-side fall into the setup
        # window; the flashbang is filtered by default ``grenade_type_filter='smoke'``.
        assert arrows.height == 2

    def test_empty_frame_returns_empty_schema(self):
        """No rows → empty arrow frame with the documented columns."""
        arrows = gv.prepare_source_landing_arrows(_enriched_rows([]))
        assert arrows.is_empty()
        for col in ("throw_X", "landing_X", "usage_count"):
            assert col in arrows.columns


# ---------------------------------------------------------------------------
# prepare_smoke_setup_frequency
# ---------------------------------------------------------------------------


class TestPrepareSetupFrequency:
    """Top-N / single-signature selection from a setup summary frame."""

    def _summary_row(self, *, sig: str, usage: int, map_name: str = "de_ancient",
                      side: str = "t", phase: str | None = None) -> dict:
        return {
            "map_name": map_name,
            "side": side,
            "phase": phase,
            "setup_signature": sig,
            "usage_count": usage,
            "smoke_count": 2,
            "source_places": ["Banana"],
            "landing_places": ["A Site"],
            "rounds_won": None,
            "rounds_played": None,
        }

    def _summary_df(self, rows: list[dict]) -> pl.DataFrame:
        schema = {
            "map_name": pl.Utf8,
            "side": pl.Utf8,
            "phase": pl.Utf8,
            "setup_signature": pl.Utf8,
            "usage_count": pl.UInt32,
            "smoke_count": pl.UInt32,
            "source_places": pl.List(pl.Utf8),
            "landing_places": pl.List(pl.Utf8),
            "rounds_won": pl.Int64,
            "rounds_played": pl.UInt32,
        }
        return pl.DataFrame(rows, schema=schema)

    def test_top_n_returns_top_signatures(self):
        """``top_n`` keeps the highest-usage signatures."""
        summary = self._summary_df(
            [
                self._summary_row(sig="a", usage=5),
                self._summary_row(sig="b", usage=3),
                self._summary_row(sig="c", usage=1),
            ]
        )
        top = gv.prepare_smoke_setup_frequency(summary, top_n=2)
        assert top["setup_signature"].to_list() == ["a", "b"]

    def test_setup_signature_filters_to_that_sig(self):
        """Passing a specific signature narrows to that one row."""
        summary = self._summary_df(
            [
                self._summary_row(sig="a", usage=5),
                self._summary_row(sig="b", usage=3),
            ]
        )
        out = gv.prepare_smoke_setup_frequency(summary, setup_signature="b")
        assert out.height == 1
        assert out.row(0, named=True)["setup_signature"] == "b"

    def test_side_and_phase_filters(self):
        """Combined ``side`` + ``phase`` filters are applied together."""
        summary = self._summary_df(
            [
                self._summary_row(sig="a", usage=5, side="t", phase="default"),
                self._summary_row(sig="b", usage=3, side="ct", phase="default"),
                self._summary_row(sig="c", usage=2, side="t", phase="contact"),
            ]
        )
        t_default = gv.prepare_smoke_setup_frequency(summary, side="t", phase="default")
        assert t_default["setup_signature"].to_list() == ["a"]

    def test_empty_summary_returns_empty(self):
        """An empty summary yields an empty frequency view."""
        summary = self._summary_df([])
        out = gv.prepare_smoke_setup_frequency(summary)
        assert out.is_empty()


# ---------------------------------------------------------------------------
# prepare_smoke_player_fingerprint
# ---------------------------------------------------------------------------


class TestPreparePlayerFingerprint:
    """Single-player smoke selection."""

    def test_by_name(self, small_enriched: pl.DataFrame):
        """Selecting by ``name`` returns only that player's smokes."""
        out = gv.prepare_smoke_player_fingerprint(small_enriched, name="taco")
        # Taco has 2 smokes (+ 1 flash) — fingerprint only keeps smokes.
        assert out.height == 2
        assert set(out["thrower_name"].to_list()) == {"taco"}

    def test_by_steamid(self, small_enriched: pl.DataFrame):
        """Selecting by ``steamid`` returns only that player's smokes."""
        out = gv.prepare_smoke_player_fingerprint(small_enriched, steamid=20)
        assert out.height == 1
        assert out.row(0, named=True)["thrower_name"] == "cold"

    def test_missing_identifier_raises(self, small_enriched: pl.DataFrame):
        """Neither ``steamid`` nor ``name`` → ``ValueError``."""
        with pytest.raises(ValueError, match="steamid"):
            gv.prepare_smoke_player_fingerprint(small_enriched)

    def test_both_identifiers_raises(self, small_enriched: pl.DataFrame):
        """Both ``steamid`` and ``name`` → ``ValueError``."""
        with pytest.raises(ValueError, match="steamid"):
            gv.prepare_smoke_player_fingerprint(small_enriched, steamid=1, name="taco")


# ---------------------------------------------------------------------------
# Plot functions — smoke tests (require map images)
# ---------------------------------------------------------------------------


def _map_image_available(map_name: str) -> bool:
    return (awpy.data.MAPS_DIR / f"{map_name}.png").exists()


MAP_AVAILABLE = _map_image_available("de_ancient")


@pytest.mark.skipif(
    not MAP_AVAILABLE,
    reason="de_ancient.png not installed (run `awpy get maps`).",
)
class TestPlotFunctions:
    """Smoke-tests for the actual matplotlib output."""

    def test_grenade_source_heatmap_returns_figure_axes(self, small_enriched: pl.DataFrame):
        """Source heatmap returns a ``(Figure, Axes)`` tuple."""
        fig, ax = gv.grenade_source_heatmap(small_enriched, method="hex")
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)

    def test_grenade_landing_heatmap_returns_figure_axes(self, small_enriched: pl.DataFrame):
        """Landing heatmap returns a ``(Figure, Axes)`` tuple."""
        fig, ax = gv.grenade_landing_heatmap(small_enriched, method="hex")
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)

    def test_source_landing_arrows_returns_figure_axes(self, small_enriched: pl.DataFrame):
        """Arrow plot returns a ``(Figure, Axes)`` tuple."""
        fig, ax = gv.grenade_source_landing_arrows(small_enriched)
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)

    def test_source_landing_arrows_handles_empty(self, small_enriched: pl.DataFrame):
        """Filtering to zero rows still returns a valid map figure."""
        fig, _ax = gv.grenade_source_landing_arrows(
            small_enriched, player_name="nonexistent"
        )
        # No crash, figure still created.
        assert fig is not None

    def test_player_fingerprint_returns_figure_axes(self, small_enriched: pl.DataFrame):
        """Player fingerprint plot returns a ``Figure`` (Axes second)."""
        fig, _ax = gv.smoke_player_fingerprint(small_enriched, name="taco")
        assert isinstance(fig, Figure)


# ---------------------------------------------------------------------------
# Map-name resolution
# ---------------------------------------------------------------------------


class TestMapNameResolution:
    """Resolving which map to draw on — explicit override > frame > demo header."""

    def test_explicit_override_wins(self, small_enriched: pl.DataFrame):
        """Passing ``map_name`` explicitly overrides the frame's column."""
        # The enriched frame has map_name="de_ancient", override with de_mirage.
        pts = gv.prepare_grenade_source_points(small_enriched, map_name="de_mirage")
        # Override means we filter by map_name=de_mirage → no rows match.
        assert pts == []

    def test_frame_map_name_is_used_when_no_override(self, small_enriched: pl.DataFrame):
        """Default: use the frame's ``map_name`` column to filter."""
        pts = gv.prepare_grenade_source_points(small_enriched)
        # All four rows are ``de_ancient``, so they all pass.
        assert len(pts) >= 1
