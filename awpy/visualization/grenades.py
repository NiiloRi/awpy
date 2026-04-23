"""Grenade-focused visualization helpers on top of :mod:`awpy.analytics`.

Responsibilities
----------------

This module **only renders**. It does not recompute any setup logic,
landing place heuristic, or player pattern — those live in
:mod:`awpy.analytics`. Every public function here accepts either a
parsed :class:`awpy.demo.Demo` or a pre-computed analytics DataFrame,
filters it, and produces a matplotlib figure.

Five public views
-----------------

* :func:`grenade_source_heatmap` — "where does utility come from"
* :func:`grenade_landing_heatmap` — "where does utility end up"
* :func:`grenade_source_landing_arrows` — source → landing arrows on
  the map, with optional top-N / setup-signature / player filtering
* :func:`smoke_setup_frequency_view` — the most common smoke setups
  on the map (via :func:`awpy.analytics.smoke_setup_summary`)
* :func:`smoke_player_fingerprint` — single-player utility role view

Each plotting function has a paired ``prepare_*`` helper that returns
the filtered points / frames without drawing anything. This keeps the
data layer testable without needing matplotlib or map-image files.

Grenade-type semantics
----------------------

The meaning of "source" and "landing" varies by grenade type:

* ``smoke`` — source = throw position, landing = pop / settled position.
* ``molotov`` / ``incendiary`` — source = throw position, landing =
  burn-start position.
* ``flash`` / ``hegrenade`` — source = throw position, landing =
  detonation position.

Each visualization function accepts a ``grenade_type_filter`` argument
matching one of the canonical keys; the default is ``"smoke"``.

Known limits
------------

* Map image files must be installed on disk (``awpy get maps``).
  Without them, the plot functions raise ``FileNotFoundError``; the
  ``prepare_*`` functions still work.
* Arrow density can get heavy on busy demos — use ``top_n`` /
  ``setup_signature`` / ``player_*`` filters to trim.
* Empty filters silently return empty frames / empty plots rather than
  raising.
* Landing accuracy inherits the nearest-player-callout heuristic from
  :func:`awpy.analytics.grenade_events_enriched`; see that docstring
  for the caveats.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import polars as pl

import awpy.analytics
import awpy.demo
import awpy.plot
import awpy.plot.utils

if TYPE_CHECKING:
    from collections.abc import Callable

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


# Canonical grenade-type filter values → the analytics expression that
# matches them. Centralised so every visualization uses the same filter
# definitions. We reach into ``awpy.analytics`` internals on purpose
# here: the visualization layer is meant to sit directly on top of the
# analytics layer within the same package.
_GRENADE_TYPE_FILTERS: dict[str, Callable[[], pl.Expr]] = {
    "smoke": awpy.analytics._is_smoke_grenade_expr,  # noqa: SLF001
    "molotov": awpy.analytics._is_molotov_or_inc_expr,  # noqa: SLF001
    "flash": awpy.analytics._is_flash_expr,  # noqa: SLF001
    "he": awpy.analytics._is_he_grenade_expr,  # noqa: SLF001
}


# ---------------------------------------------------------------------------
# Input resolution
# ---------------------------------------------------------------------------


def _resolve_enriched(source: awpy.demo.Demo | pl.DataFrame) -> pl.DataFrame:
    """Accept either a Demo or a pre-computed enriched grenade frame."""
    if isinstance(source, pl.DataFrame):
        return source
    # Duck-typed Demo: has a ``grenades`` attribute.
    return awpy.analytics.grenade_events_enriched(source)


def _resolve_setups(source: awpy.demo.Demo | pl.DataFrame) -> pl.DataFrame:
    """Accept either a Demo or a pre-computed setups frame."""
    if isinstance(source, pl.DataFrame) and "setup_signature" in source.columns:
        return source
    return awpy.analytics.smoke_setups(source)


def _resolve_setup_summary(
    source: awpy.demo.Demo | pl.DataFrame,
) -> pl.DataFrame:
    """Accept a Demo, a setups frame, or a pre-computed summary."""
    if isinstance(source, pl.DataFrame):
        # A ``usage_count`` column marks it as the summary; the setups
        # frame has ``smoke_count`` instead.
        if "usage_count" in source.columns:
            return source
        if "setup_signature" in source.columns:
            return awpy.analytics.smoke_setup_summary(source, setups=source)
    return awpy.analytics.smoke_setup_summary(source)


def _resolve_map_name(
    enriched: pl.DataFrame | None,
    source: awpy.demo.Demo | pl.DataFrame | None,
    override: str | None,
) -> str | None:
    """Decide which map name to draw on.

    Priority: explicit override, then the ``map_name`` column of the
    enriched frame, then the demo header.
    """
    if override is not None:
        return override
    if enriched is not None and "map_name" in enriched.columns and not enriched.is_empty():
        name = enriched["map_name"].drop_nulls().unique().to_list()
        if len(name) == 1:
            return name[0]
    # ``source`` may be a Demo with a header.
    header = getattr(source, "header", None)
    if isinstance(header, dict):
        return header.get("map_name")
    return None


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------


def _apply_common_filters(
    frame: pl.DataFrame,
    *,
    side: str | None,
    player_steamid: int | None,
    player_name: str | None,
    phase: str | None,
    grenade_type_filter: str | None,
    map_name: str | None,
    landing_place: str | None = None,
) -> pl.DataFrame:
    """Apply the set of filters common to every grenade visualization."""
    out = frame
    if side is not None and "thrower_side" in out.columns:
        out = out.filter(pl.col("thrower_side") == side)
    if player_steamid is not None and "thrower_steamid" in out.columns:
        out = out.filter(pl.col("thrower_steamid") == player_steamid)
    if player_name is not None and "thrower_name" in out.columns:
        out = out.filter(pl.col("thrower_name") == player_name)
    if phase is not None and "phase" in out.columns:
        out = out.filter(pl.col("phase") == phase)
    if map_name is not None and "map_name" in out.columns:
        out = out.filter(pl.col("map_name") == map_name)
    if grenade_type_filter is not None and "grenade_type" in out.columns:
        if grenade_type_filter not in _GRENADE_TYPE_FILTERS:
            valid = sorted(_GRENADE_TYPE_FILTERS)
            err_msg = f"Unknown grenade_type_filter={grenade_type_filter!r}; expected one of {valid}."
            raise ValueError(err_msg)
        out = out.filter(_GRENADE_TYPE_FILTERS[grenade_type_filter]())
    if landing_place is not None and "landing_place" in out.columns:
        out = out.filter(pl.col("landing_place") == landing_place)
    return out


# ---------------------------------------------------------------------------
# Heatmap data preparation
# ---------------------------------------------------------------------------


def prepare_grenade_source_points(
    source: awpy.demo.Demo | pl.DataFrame,
    *,
    side: str | None = None,
    player_steamid: int | None = None,
    player_name: str | None = None,
    phase: str | None = None,
    grenade_type_filter: str | None = "smoke",
    map_name: str | None = None,
) -> list[tuple[float, float, float]]:
    """Return the filtered list of ``(throw_X, throw_Y, throw_Z)`` points.

    This is the data half of :func:`grenade_source_heatmap` — unit-test
    it directly without instantiating matplotlib.
    """
    enriched = _resolve_enriched(source)
    resolved_map = _resolve_map_name(enriched, source, map_name)
    filtered = _apply_common_filters(
        enriched,
        side=side,
        player_steamid=player_steamid,
        player_name=player_name,
        phase=phase,
        grenade_type_filter=grenade_type_filter,
        map_name=resolved_map,
    )
    if filtered.is_empty():
        return []
    # Drop rows with any null coordinate — ``awpy.plot.heatmap`` dereferences
    # ``point[2]`` to decide upper / lower level and can't handle null Z.
    filtered = filtered.filter(
        pl.col("throw_X").is_not_null()
        & pl.col("throw_Y").is_not_null()
        & pl.col("throw_Z").is_not_null()
    )
    return list(
        zip(
            filtered["throw_X"].to_list(),
            filtered["throw_Y"].to_list(),
            filtered["throw_Z"].to_list(),
            strict=True,
        )
    )


def prepare_grenade_landing_points(
    source: awpy.demo.Demo | pl.DataFrame,
    *,
    side: str | None = None,
    player_steamid: int | None = None,
    player_name: str | None = None,
    phase: str | None = None,
    grenade_type_filter: str | None = "smoke",
    landing_place: str | None = None,
    map_name: str | None = None,
) -> list[tuple[float, float, float]]:
    """Return the filtered list of ``(landing_X, landing_Y, landing_Z)`` points."""
    enriched = _resolve_enriched(source)
    resolved_map = _resolve_map_name(enriched, source, map_name)
    filtered = _apply_common_filters(
        enriched,
        side=side,
        player_steamid=player_steamid,
        player_name=player_name,
        phase=phase,
        grenade_type_filter=grenade_type_filter,
        map_name=resolved_map,
        landing_place=landing_place,
    )
    if filtered.is_empty():
        return []
    # Drop rows with any null coordinate — see note in
    # :func:`prepare_grenade_source_points`.
    filtered = filtered.filter(
        pl.col("landing_X").is_not_null()
        & pl.col("landing_Y").is_not_null()
        & pl.col("landing_Z").is_not_null()
    )
    return list(
        zip(
            filtered["landing_X"].to_list(),
            filtered["landing_Y"].to_list(),
            filtered["landing_Z"].to_list(),
            strict=True,
        )
    )


def prepare_source_landing_arrows(
    source: awpy.demo.Demo | pl.DataFrame,
    *,
    side: str | None = None,
    player_steamid: int | None = None,
    player_name: str | None = None,
    phase: str | None = None,
    grenade_type_filter: str | None = "smoke",
    map_name: str | None = None,
    top_n: int | None = None,
    setup_signature: str | None = None,
    setups: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Build the data rows for a source → landing arrow plot.

    Columns returned: ``throw_X, throw_Y, throw_Z, landing_X, landing_Y,
    landing_Z, thrower_place, landing_place, thrower_side, thrower_name,
    phase, grenade_type, usage_count``. ``usage_count`` is 1 for
    individual grenades and only populated when grouping happens via
    ``top_n``.

    Filtering order: the common filters (side / player / phase /
    grenade_type / map_name) are applied first. Then if
    ``setup_signature`` is given, the frame is narrowed to grenades that
    participate in a matching setup. Finally, if ``top_n`` is given, the
    output is collapsed to one row per ``(thrower_place, landing_place)``
    cell sorted by frequency and truncated.
    """
    enriched = _resolve_enriched(source)
    resolved_map = _resolve_map_name(enriched, source, map_name)

    filtered = _apply_common_filters(
        enriched,
        side=side,
        player_steamid=player_steamid,
        player_name=player_name,
        phase=phase,
        grenade_type_filter=grenade_type_filter,
        map_name=resolved_map,
    )

    if setup_signature is not None:
        setups_frame = setups if setups is not None else _resolve_setups(source)
        matching = setups_frame.filter(pl.col("setup_signature") == setup_signature)
        if matching.is_empty():
            return _empty_arrow_frame()
        tick_rounds = matching.select(["round_num", "side", "start_tick", "end_tick"])
        # Keep grenades that sit in at least one matching setup's tick window.
        joined = filtered.join(
            tick_rounds.rename(
                {
                    "side": "_match_side",
                    "start_tick": "_match_start",
                    "end_tick": "_match_end",
                }
            ),
            on="round_num",
            how="inner",
        )
        filtered = joined.filter(
            (pl.col("thrower_side") == pl.col("_match_side"))
            & (pl.col("start_tick") >= pl.col("_match_start"))
            & (pl.col("end_tick") <= pl.col("_match_end"))
        ).drop(["_match_side", "_match_start", "_match_end"])

    if filtered.is_empty():
        return _empty_arrow_frame()

    # Drop rows with null coordinates — the plotting layer can't render
    # a half-specified arrow.
    filtered = filtered.filter(
        pl.col("throw_X").is_not_null()
        & pl.col("throw_Y").is_not_null()
        & pl.col("landing_X").is_not_null()
        & pl.col("landing_Y").is_not_null()
    )
    if filtered.is_empty():
        return _empty_arrow_frame()

    base_cols = [
        "throw_X", "throw_Y", "throw_Z",
        "landing_X", "landing_Y", "landing_Z",
        "thrower_place", "landing_place",
        "thrower_side", "thrower_name",
        "phase", "grenade_type",
    ]
    base_cols = [c for c in base_cols if c in filtered.columns]

    if top_n is None:
        return (
            filtered.select(base_cols)
            .with_columns(pl.lit(1, dtype=pl.UInt32).alias("usage_count"))
        )

    # Collapse to top-N (thrower_place, landing_place) cells by frequency,
    # keeping representative rows.
    grouped = (
        filtered.group_by(["thrower_place", "landing_place"])
        .agg(
            pl.len().cast(pl.UInt32).alias("usage_count"),
            *[pl.col(c).first().alias(c) for c in base_cols if c not in ("thrower_place", "landing_place")],
        )
        .sort(["usage_count", "thrower_place", "landing_place"], descending=[True, False, False])
        .head(top_n)
    )
    return grouped.select([*base_cols, "usage_count"])


def _empty_arrow_frame() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "throw_X": pl.Float64,
            "throw_Y": pl.Float64,
            "throw_Z": pl.Float64,
            "landing_X": pl.Float64,
            "landing_Y": pl.Float64,
            "landing_Z": pl.Float64,
            "thrower_place": pl.Utf8,
            "landing_place": pl.Utf8,
            "thrower_side": pl.Utf8,
            "thrower_name": pl.Utf8,
            "phase": pl.Utf8,
            "grenade_type": pl.Utf8,
            "usage_count": pl.UInt32,
        }
    )


def prepare_smoke_setup_frequency(
    source: awpy.demo.Demo | pl.DataFrame,
    *,
    side: str | None = None,
    phase: str | None = None,
    map_name: str | None = None,
    top_n: int = 10,
    setup_signature: str | None = None,
) -> pl.DataFrame:
    """Return the smoke-setup rows that a frequency view would display.

    When ``setup_signature`` is given, returns the matching rows (up to
    ``top_n``). Otherwise returns the top ``top_n`` by ``usage_count``.
    """
    summary = _resolve_setup_summary(source)
    if summary.is_empty():
        return summary

    if side is not None:
        summary = summary.filter(pl.col("side") == side)
    if phase is not None:
        summary = summary.filter(pl.col("phase") == phase)
    if map_name is not None:
        summary = summary.filter(pl.col("map_name") == map_name)
    if setup_signature is not None:
        summary = summary.filter(pl.col("setup_signature") == setup_signature)

    return summary.sort(["usage_count", "setup_signature"], descending=[True, False]).head(top_n)


def prepare_smoke_player_fingerprint(
    source: awpy.demo.Demo | pl.DataFrame,
    *,
    steamid: int | None = None,
    name: str | None = None,
    side: str | None = None,
    map_name: str | None = None,
) -> pl.DataFrame:
    """Return the smoke rows for a single player's utility fingerprint.

    Exactly one of ``steamid`` / ``name`` must be supplied.
    """
    if (steamid is None) == (name is None):
        err_msg = "smoke_player_fingerprint requires exactly one of `steamid` or `name`."
        raise ValueError(err_msg)

    enriched = _resolve_enriched(source)
    resolved_map = _resolve_map_name(enriched, source, map_name)
    return _apply_common_filters(
        enriched,
        side=side,
        player_steamid=steamid,
        player_name=name,
        phase=None,
        grenade_type_filter="smoke",
        map_name=resolved_map,
    )


# ---------------------------------------------------------------------------
# Plotting functions
# ---------------------------------------------------------------------------


def grenade_source_heatmap(
    source: awpy.demo.Demo | pl.DataFrame,
    *,
    map_name: str | None = None,
    side: str | None = None,
    player_steamid: int | None = None,
    player_name: str | None = None,
    phase: str | None = None,
    grenade_type_filter: str | None = "smoke",
    method: Literal["hex", "hist", "kde"] = "hex",
    cmap: str = "RdYlGn",
    alpha: float = 0.5,
) -> tuple[Figure, Axes]:
    """Heatmap of grenade *throw* positions.

    Uses :func:`awpy.plot.heatmap` under the hood. The "source" side of
    utility — where utility comes from.

    Args:
        source: A parsed :class:`awpy.demo.Demo` or a pre-computed
            :func:`awpy.analytics.grenade_events_enriched` frame.
        map_name: Override the demo's map name. When ``None``, the name
            is read from the enriched frame or the demo header.
        side: Optional side filter (``"ct"`` / ``"t"``).
        player_steamid: Optional thrower steamid filter.
        player_name: Optional thrower name filter.
        phase: Optional round-phase filter.
        grenade_type_filter: One of ``"smoke"``, ``"molotov"``,
            ``"flash"``, ``"he"``, or ``None`` for no filter. Defaults
            to ``"smoke"``.
        method: Forwarded to :func:`awpy.plot.heatmap`.
        cmap: Forwarded to :func:`awpy.plot.heatmap`.
        alpha: Forwarded to :func:`awpy.plot.heatmap`.

    Returns:
        ``(Figure, Axes)``.

    Raises:
        FileNotFoundError: Raised by :func:`awpy.plot.heatmap` when the
            map image is missing.
        ValueError: For an unknown ``grenade_type_filter``.
    """
    points = prepare_grenade_source_points(
        source,
        side=side,
        player_steamid=player_steamid,
        player_name=player_name,
        phase=phase,
        grenade_type_filter=grenade_type_filter,
        map_name=map_name,
    )
    resolved_map = _resolve_map_name(_resolve_enriched(source), source, map_name)
    if resolved_map is None:
        err_msg = "Cannot resolve map_name — pass it explicitly or include it on the input frame."
        raise ValueError(err_msg)
    return awpy.plot.heatmap(
        resolved_map, points, method=method, cmap=cmap, alpha=alpha
    )


def grenade_landing_heatmap(
    source: awpy.demo.Demo | pl.DataFrame,
    *,
    map_name: str | None = None,
    side: str | None = None,
    player_steamid: int | None = None,
    player_name: str | None = None,
    phase: str | None = None,
    grenade_type_filter: str | None = "smoke",
    landing_place: str | None = None,
    method: Literal["hex", "hist", "kde"] = "hex",
    cmap: str = "RdYlGn",
    alpha: float = 0.5,
) -> tuple[Figure, Axes]:
    """Heatmap of grenade *landing* positions.

    "Landing" means different things per grenade type:

    * ``smoke`` — pop / settled-cloud position.
    * ``molotov`` / ``incendiary`` — burn-start position.
    * ``flash`` / ``hegrenade`` — detonation position.

    Otherwise identical to :func:`grenade_source_heatmap`.
    """
    points = prepare_grenade_landing_points(
        source,
        side=side,
        player_steamid=player_steamid,
        player_name=player_name,
        phase=phase,
        grenade_type_filter=grenade_type_filter,
        landing_place=landing_place,
        map_name=map_name,
    )
    resolved_map = _resolve_map_name(_resolve_enriched(source), source, map_name)
    if resolved_map is None:
        err_msg = "Cannot resolve map_name — pass it explicitly or include it on the input frame."
        raise ValueError(err_msg)
    return awpy.plot.heatmap(
        resolved_map, points, method=method, cmap=cmap, alpha=alpha
    )


def grenade_source_landing_arrows(
    source: awpy.demo.Demo | pl.DataFrame,
    *,
    map_name: str | None = None,
    side: str | None = None,
    player_steamid: int | None = None,
    player_name: str | None = None,
    phase: str | None = None,
    grenade_type_filter: str | None = "smoke",
    top_n: int | None = None,
    setup_signature: str | None = None,
    setups: pl.DataFrame | None = None,
    source_color: str = "tab:green",
    landing_color: str = "tab:red",
    arrow_color: str = "white",
    arrow_alpha: float = 0.7,
    point_size: int = 8,
) -> tuple[Figure, Axes]:
    """Draw arrows from throw positions to landing positions on a map.

    This is the visual analogue of a source → landing flow diagram — an
    at-a-glance look at utility shape.

    When ``top_n`` is set, arrows collapse to one representative per
    ``(thrower_place, landing_place)`` pair and the line width reflects
    usage frequency. When ``setup_signature`` is given, only grenades
    inside a matching setup window are drawn.
    """
    arrows = prepare_source_landing_arrows(
        source,
        side=side,
        player_steamid=player_steamid,
        player_name=player_name,
        phase=phase,
        grenade_type_filter=grenade_type_filter,
        map_name=map_name,
        top_n=top_n,
        setup_signature=setup_signature,
        setups=setups,
    )
    resolved_map = _resolve_map_name(_resolve_enriched(source), source, map_name)
    if resolved_map is None:
        err_msg = "Cannot resolve map_name — pass it explicitly or include it on the input frame."
        raise ValueError(err_msg)

    fig, ax = awpy.plot.plot(resolved_map)
    if arrows.is_empty():
        return fig, ax

    max_count = max(1, int(arrows["usage_count"].max() or 1))

    for row in arrows.iter_rows(named=True):
        src_x = awpy.plot.utils.game_to_pixel_axis(resolved_map, row["throw_X"], "x")
        src_y = awpy.plot.utils.game_to_pixel_axis(resolved_map, row["throw_Y"], "y")
        land_x = awpy.plot.utils.game_to_pixel_axis(resolved_map, row["landing_X"], "x")
        land_y = awpy.plot.utils.game_to_pixel_axis(resolved_map, row["landing_Y"], "y")

        weight = max(0.5, 2.5 * (row["usage_count"] / max_count))
        ax.annotate(
            "",
            xy=(land_x, land_y),
            xytext=(src_x, src_y),
            arrowprops={
                "arrowstyle": "->",
                "color": arrow_color,
                "alpha": arrow_alpha,
                "lw": weight,
            },
        )
        ax.scatter([src_x], [src_y], c=source_color, s=point_size, zorder=5)
        ax.scatter([land_x], [land_y], c=landing_color, s=point_size, zorder=5)

    return fig, ax


def smoke_setup_frequency_view(
    source: awpy.demo.Demo | pl.DataFrame,
    *,
    map_name: str | None = None,
    side: str | None = None,
    phase: str | None = None,
    top_n: int = 10,
    setup_signature: str | None = None,
    enriched: pl.DataFrame | None = None,
) -> tuple[Figure, Axes]:
    """Map view of the most common smoke setups.

    When ``setup_signature`` is None, the function reads the top
    ``top_n`` rows from :func:`awpy.analytics.smoke_setup_summary` and
    draws their landing points on the map — size weighted by
    ``usage_count``. When ``setup_signature`` is given, it draws every
    individual smoke that belongs to the matching setups
    (source → landing arrows).

    The analytics stay on the :mod:`awpy.analytics` side; this function
    only decides what to draw.
    """
    top_setups = prepare_smoke_setup_frequency(
        source,
        side=side,
        phase=phase,
        map_name=map_name,
        top_n=top_n,
        setup_signature=setup_signature,
    )
    resolved_map = _resolve_map_name(None, source, map_name)
    if resolved_map is None and not top_setups.is_empty() and "map_name" in top_setups.columns:
        names = top_setups["map_name"].drop_nulls().unique().to_list()
        if len(names) == 1:
            resolved_map = names[0]
    if resolved_map is None:
        err_msg = "Cannot resolve map_name — pass it explicitly or ensure the source frame carries it."
        raise ValueError(err_msg)

    if setup_signature is not None:
        # Render the individual grenades for that setup via arrows.
        enriched_frame = enriched if enriched is not None else _resolve_enriched(source)
        return grenade_source_landing_arrows(
            enriched_frame,
            map_name=resolved_map,
            side=side,
            phase=phase,
            grenade_type_filter="smoke",
            setup_signature=setup_signature,
            setups=_resolve_setups(source),
        )

    # Top-N map view — each setup drawn as a ring of landing points at
    # its canonical places. We only have place names on the summary,
    # not xyz, so we fall back to the enriched frame to recover landing
    # coords for the matching setups.
    enriched_frame = enriched if enriched is not None else _resolve_enriched(source)
    setups_frame = _resolve_setups(source)
    signatures = top_setups["setup_signature"].to_list()
    matching_setups = setups_frame.filter(pl.col("setup_signature").is_in(signatures))
    tick_rounds = matching_setups.select(["round_num", "side", "start_tick", "end_tick", "setup_signature"])

    arrows = enriched_frame.join(
        tick_rounds.rename(
            {
                "side": "_match_side",
                "start_tick": "_match_start",
                "end_tick": "_match_end",
            }
        ),
        on="round_num",
        how="inner",
    )
    arrows = arrows.filter(
        (pl.col("thrower_side") == pl.col("_match_side"))
        & (pl.col("start_tick") >= pl.col("_match_start"))
        & (pl.col("end_tick") <= pl.col("_match_end"))
        & awpy.analytics._is_smoke_grenade_expr()  # noqa: SLF001
        & pl.col("landing_X").is_not_null()
        & pl.col("landing_Y").is_not_null()
    )

    fig, ax = awpy.plot.plot(resolved_map)
    if arrows.is_empty():
        return fig, ax

    # Weight each landing dot by the setup's usage_count (carried via
    # a per-signature join).
    weight_map = dict(zip(top_setups["setup_signature"].to_list(), top_setups["usage_count"].to_list(), strict=True))
    for row in arrows.iter_rows(named=True):
        count = weight_map.get(row["setup_signature"], 1)
        land_x = awpy.plot.utils.game_to_pixel_axis(resolved_map, row["landing_X"], "x")
        land_y = awpy.plot.utils.game_to_pixel_axis(resolved_map, row["landing_Y"], "y")
        ax.scatter([land_x], [land_y], s=20 + 6 * count, alpha=0.7, c="tab:gray", edgecolors="black", zorder=5)

    return fig, ax


def smoke_player_fingerprint(
    source: awpy.demo.Demo | pl.DataFrame,
    *,
    steamid: int | None = None,
    name: str | None = None,
    map_name: str | None = None,
    side: str | None = None,
    source_color: str = "tab:green",
    landing_color: str = "tab:red",
    arrow_color: str = "white",
    arrow_alpha: float = 0.6,
) -> tuple[Figure, Axes]:
    """Map view of one player's smoke utility fingerprint.

    Draws throw → landing arrows for every smoke the player throws on
    the selected ``side`` (or both sides). Coaching use case:
    "show me Ddenz's T-side utility signature on this map".
    """
    player_frame = prepare_smoke_player_fingerprint(
        source, steamid=steamid, name=name, side=side, map_name=map_name
    )
    resolved_map = _resolve_map_name(player_frame, source, map_name)
    if resolved_map is None:
        err_msg = "Cannot resolve map_name — pass it explicitly or ensure the source frame carries it."
        raise ValueError(err_msg)

    # Drop rows without full 2-D coordinates — can't draw an arrow.
    player_frame = player_frame.filter(
        pl.col("throw_X").is_not_null()
        & pl.col("throw_Y").is_not_null()
        & pl.col("landing_X").is_not_null()
        & pl.col("landing_Y").is_not_null()
    )

    fig, ax = awpy.plot.plot(resolved_map)
    if player_frame.is_empty():
        return fig, ax

    for row in player_frame.iter_rows(named=True):
        src_x = awpy.plot.utils.game_to_pixel_axis(resolved_map, row["throw_X"], "x")
        src_y = awpy.plot.utils.game_to_pixel_axis(resolved_map, row["throw_Y"], "y")
        land_x = awpy.plot.utils.game_to_pixel_axis(resolved_map, row["landing_X"], "x")
        land_y = awpy.plot.utils.game_to_pixel_axis(resolved_map, row["landing_Y"], "y")
        ax.annotate(
            "",
            xy=(land_x, land_y),
            xytext=(src_x, src_y),
            arrowprops={
                "arrowstyle": "->",
                "color": arrow_color,
                "alpha": arrow_alpha,
                "lw": 1.2,
            },
        )
        ax.scatter([src_x], [src_y], c=source_color, s=8, zorder=5)
        ax.scatter([land_x], [land_y], c=landing_color, s=8, zorder=5)

    return fig, ax
