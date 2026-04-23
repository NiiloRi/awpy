"""Awpy visualization layer.

Built on top of :mod:`awpy.analytics`. This layer does not compute any
new analytics — every visualization function takes either a parsed
:class:`awpy.demo.Demo` or a pre-computed analytics DataFrame and turns
it into a matplotlib figure ready for notebooks, scripts, or a future
UI backend.

The grenade-specific helpers live in :mod:`awpy.visualization.grenades`
and are re-exported from this package root for convenience.
"""

from awpy.visualization.grenades import (
    grenade_landing_heatmap,
    grenade_source_heatmap,
    grenade_source_landing_arrows,
    prepare_grenade_landing_points,
    prepare_grenade_source_points,
    prepare_smoke_player_fingerprint,
    prepare_smoke_setup_frequency,
    prepare_source_landing_arrows,
    smoke_player_fingerprint,
    smoke_setup_frequency_view,
)

__all__ = [
    "grenade_landing_heatmap",
    "grenade_source_heatmap",
    "grenade_source_landing_arrows",
    "prepare_grenade_landing_points",
    "prepare_grenade_source_points",
    "prepare_smoke_player_fingerprint",
    "prepare_smoke_setup_frequency",
    "prepare_source_landing_arrows",
    "smoke_player_fingerprint",
    "smoke_setup_frequency_view",
]
