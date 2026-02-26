"""
BreezePath AI — Heat Model
Computes per-cell temperature based on cell type / height, then smooths
with a simple neighbour-diffusion pass.
"""

import copy

# ── Base temperatures by cell type ──────────────────────────────────
_BASE_TEMP = {
    "empty": 30.0,       # ambient urban baseline (°C)
    "building": 35.0,    # concrete / glass — warmer
    "vegetation": 24.0,  # parks cool the area
    "water": 20.0,       # water bodies strongly cool
}

_BUILDING_HEIGHT_FACTOR = 1.5   # extra °C per floor of height
_DIFFUSION_WEIGHT = 0.15        # how much neighbours pull each cell


def compute_heat(grid: list[list[dict]]) -> list[list[dict]]:
    """
    Return a *new* grid with updated ``heat`` values.

    1. Assign base heat per cell type.
    2. Add height contribution for buildings.
    3. Run one diffusion pass so heat bleeds between neighbours.
    """
    grid = copy.deepcopy(grid)
    rows = len(grid)
    cols = len(grid[0])

    # ── Step 1 & 2: base heat + height bonus ────────────────────────
    for r in range(rows):
        for c in range(cols):
            cell = grid[r][c]
            base = _BASE_TEMP.get(cell["type"], 30.0)
            if cell["type"] == "building":
                base += cell["height"] * _BUILDING_HEIGHT_FACTOR
            cell["heat"] = base

    # ── Step 3: neighbour diffusion ─────────────────────────────────
    original_heat = [[grid[r][c]["heat"] for c in range(cols)] for r in range(rows)]

    for r in range(rows):
        for c in range(cols):
            neighbours = []
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    neighbours.append(original_heat[nr][nc])
            if neighbours:
                avg_neighbour = sum(neighbours) / len(neighbours)
                grid[r][c]["heat"] = (
                    original_heat[r][c] * (1 - _DIFFUSION_WEIGHT)
                    + avg_neighbour * _DIFFUSION_WEIGHT
                )

    return grid
