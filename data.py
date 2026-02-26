"""
BreezePath AI — City Grid Generator
Generates a synthetic 20×20 urban grid with buildings, vegetation, and water.
"""

import random
import numpy as np


def _empty_cell():
    return {"type": "empty", "height": 0, "heat": 0.0, "wind_block": 0.0}


def generate_city(rows: int = 20, cols: int = 20, seed: int | None = None) -> list[list[dict]]:
    """
    Create a randomised city grid.

    Distribution (approximate):
        30 % buildings  (height 1-5)
        15 % vegetation (height 0-1)
        10 % water      (height 0)
        45 % empty      (height 0)
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    grid: list[list[dict]] = []

    for r in range(rows):
        row = []
        for c in range(cols):
            roll = random.random()
            if roll < 0.30:
                cell = {
                    "type": "building",
                    "height": random.randint(1, 5),
                    "heat": 0.0,
                    "wind_block": 0.0,
                }
            elif roll < 0.45:
                cell = {
                    "type": "vegetation",
                    "height": random.choice([0, 1]),
                    "heat": 0.0,
                    "wind_block": 0.0,
                }
            elif roll < 0.55:
                cell = {
                    "type": "water",
                    "height": 0,
                    "heat": 0.0,
                    "wind_block": 0.0,
                }
            else:
                cell = _empty_cell()
            row.append(cell)
        grid.append(row)

    return grid
