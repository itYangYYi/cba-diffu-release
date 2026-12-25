"""Canonical non-uniform 0--10 km depth grid for 20x64 MT networks."""

from __future__ import annotations

import numpy as np


NETWORK_ROWS = 20
NETWORK_COLUMNS = 64
NETWORK_DEPTH_M = 10_000.0
LAYER_GROWTH = 1.20


def nonuniform_depth_edges_m() -> np.ndarray:
    """Return 21 edges whose 20 layer thicknesses grow geometrically."""
    powers = LAYER_GROWTH ** np.arange(NETWORK_ROWS, dtype=np.float64)
    thicknesses = NETWORK_DEPTH_M * powers / powers.sum()
    edges = np.concatenate(([0.0], np.cumsum(thicknesses)))
    edges[-1] = NETWORK_DEPTH_M
    return edges


def uniform_0_40km_source_edges_m() -> np.ndarray:
    """Depth semantics of the legacy 20-row checkpoints and dataset."""
    return np.linspace(0.0, 40_000.0, NETWORK_ROWS + 1, dtype=np.float64)


def grid_metadata() -> dict:
    edges = nonuniform_depth_edges_m()
    return {
        "shape": [NETWORK_ROWS, NETWORK_COLUMNS],
        "depth_range_m": [0.0, NETWORK_DEPTH_M],
        "depth_edges_m": edges.tolist(),
        "layer_thickness_m": np.diff(edges).tolist(),
        "layer_growth": LAYER_GROWTH,
        "mapping_quantity": "log10_resistivity",
        "mapping_method": "thickness_weighted_overlap",
    }

