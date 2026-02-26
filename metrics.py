"""
BreezePath AI — Metrics
Aggregated analytics derived from heat grid and wind field.
"""

import numpy as np


def compute_metrics(grid: list[list[dict]], wind_field: np.ndarray) -> dict:
    """
    Return a dict with:
        avg_temp         – mean temperature across the grid (°C)
        max_temp         – hottest cell (°C)
        wind_efficiency  – percentage of initial wind retained at the right edge
        cooling_score    – composite 0-100 score (higher = cooler city)
    """
    rows = len(grid)
    cols = len(grid[0])

    # ── Temperature stats ───────────────────────────────────────────
    temps = [grid[r][c]["heat"] for r in range(rows) for c in range(cols)]
    avg_temp = float(np.mean(temps))
    max_temp = float(np.max(temps))

    # ── Wind efficiency (right-edge average / initial wind) ─────────
    right_edge = wind_field[:, -1]
    wind_efficiency = float(np.mean(right_edge)) * 100.0  # as percentage

    # ── Cooling score ───────────────────────────────────────────────
    # Blend of temperature and wind: lower temp & higher wind → better
    # Normalise temp component: 20 °C = perfect (100), 45 °C = worst (0)
    temp_score = max(0.0, min(100.0, (45.0 - avg_temp) / 25.0 * 100.0))
    cooling_score = round(0.6 * temp_score + 0.4 * wind_efficiency, 1)

    return {
        "avg_temp": round(avg_temp, 2),
        "max_temp": round(max_temp, 2),
        "wind_efficiency": round(wind_efficiency, 2),
        "cooling_score": cooling_score,
    }
