"""
BreezePath AI — Wind Simulation
Models a left-to-right sea-breeze flow across the city grid.
Buildings obstruct wind; vegetation provides a slight cooling bonus.
"""

import numpy as np


_INITIAL_WIND = 1.0   # normalised full-strength wind at left edge


def simulate_wind(grid: list[list[dict]]) -> np.ndarray:
    """
    Simulate wind flowing **left → right** (column 0 → last column).

    Returns a 2D NumPy array of the same shape as *grid* where each value
    is the remaining wind magnitude (0.0 – 1.0).

    Rules per column step:
    • Buildings reduce wind by ``height / 5`` (tall buildings block more).
    • Vegetation adds a tiny recovery of ``+0.05`` (evapotranspiration).
    • Water has no additional blocking.
    • Wind never goes below 0 or above 1.
    """
    rows = len(grid)
    cols = len(grid[0])
    wind = np.full((rows, cols), _INITIAL_WIND, dtype=float)

    for r in range(rows):
        for c in range(1, cols):
            prev = wind[r, c - 1]
            cell = grid[r][c]

            if cell["type"] == "building":
                reduction = cell["height"] / 5.0
                prev -= reduction
            elif cell["type"] == "vegetation":
                prev += 0.05  # slight recovery

            wind[r, c] = float(np.clip(prev, 0.0, 1.0))

            # also store wind_block on the cell for downstream use
            grid[r][c]["wind_block"] = round(1.0 - wind[r, c], 3)

    return wind
