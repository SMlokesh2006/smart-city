"""
BreezePath AI — Decision Intelligence Engine
Evaluates urban changes and provides approval/rejection with AI recommendations.
"""

import copy
import numpy as np
from model import compute_heat
from simulation import simulate_wind


# ═══════════════════════════════════════════════════════════════════
# THRESHOLDS
# ═══════════════════════════════════════════════════════════════════
_TEMP_WARN = 1.5       # °C increase → warning
_TEMP_REJECT = 3.0     # °C increase → reject
_WIND_WARN = 15.0      # % reduction → warning
_WIND_REJECT = 30.0    # % reduction → reject
_HEAT_ACCUM_WARN = 5.0
_HEAT_ACCUM_REJECT = 10.0
_COOL_LOSS_WARN = 3.0
_COOL_LOSS_REJECT = 6.0

# Impact radius (how many neighbouring cells to consider)
_IMPACT_RADIUS = 2


def _get_neighbourhood(grid, row, col, radius=_IMPACT_RADIUS):
    """Return list of (r, c) within Manhattan-distance radius of (row, col)."""
    rows, cols = len(grid), len(grid[0])
    cells = []
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            nr, nc = row + dr, col + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                cells.append((nr, nc))
    return cells


def _local_avg_heat(grid, cells):
    """Average heat across a cell neighbourhood."""
    if not cells:
        return 0.0
    return sum(grid[r][c]["heat"] for r, c in cells) / len(cells)


def _local_wind_avg(wind_field, cells):
    """Average wind in neighbourhood."""
    if not cells:
        return 0.0
    return float(np.mean([wind_field[r, c] for r, c in cells]))


# ═══════════════════════════════════════════════════════════════════
# CORE: ANALYSE IMPACT
# ═══════════════════════════════════════════════════════════════════
def analyse_impact(
    prev_grid: list[list[dict]],
    new_grid: list[list[dict]],
    row: int,
    col: int,
) -> dict:
    """
    Compare before/after grids around (row, col) and return an impact report.

    Returns dict with:
        delta_temp          – temperature change in local area (°C)
        wind_reduction      – wind flow reduction in local area (%)
        heat_accum_score    – cumulative extra heat in neighbourhood
        cooling_loss_index  – how much cooling capacity was lost
        decision            – "APPROVE" | "CONDITIONAL" | "REJECT"
        decision_color      – hex colour for UI badge
        decision_emoji      – ✅ / ⚠️ / ❌
        reasons             – list of reason strings
        suggestions         – list of actionable suggestions
        impact_cells        – list of (r, c, impact_severity 0-1)
        cell_type           – what was placed
        cell_height         – height of placed object
    """
    # ── Simulate both states ────────────────────────────────────────
    before_grid = compute_heat(prev_grid)
    before_wind = simulate_wind(before_grid)

    after_grid = compute_heat(new_grid)
    after_wind = simulate_wind(after_grid)

    neighbourhood = _get_neighbourhood(after_grid, row, col)

    # ── Metrics ─────────────────────────────────────────────────────
    before_local_heat = _local_avg_heat(before_grid, neighbourhood)
    after_local_heat = _local_avg_heat(after_grid, neighbourhood)
    delta_temp = round(after_local_heat - before_local_heat, 2)

    before_local_wind = _local_wind_avg(before_wind, neighbourhood)
    after_local_wind = _local_wind_avg(after_wind, neighbourhood)
    wind_reduction = round(
        max(0, (before_local_wind - after_local_wind) / max(before_local_wind, 0.001)) * 100, 2
    )

    # Heat accumulation: total extra heat in neighbourhood
    heat_accum = round(
        sum(
            max(0, after_grid[r][c]["heat"] - before_grid[r][c]["heat"])
            for r, c in neighbourhood
        ),
        2,
    )

    # Cooling loss: how much cooling potential was displaced
    cooling_types = {"vegetation", "water"}
    before_cooling = sum(1 for r, c in neighbourhood if before_grid[r][c]["type"] in cooling_types)
    after_cooling = sum(1 for r, c in neighbourhood if after_grid[r][c]["type"] in cooling_types)
    cooling_loss = round(max(0, before_cooling - after_cooling) * 2.5, 2)  # scale factor

    # ── Per-cell impact severity (for heatmap) ──────────────────────
    impact_cells = []
    rows_g, cols_g = len(after_grid), len(after_grid[0])
    max_delta = max(
        abs(after_grid[r][c]["heat"] - before_grid[r][c]["heat"])
        for r, c in neighbourhood
    ) or 1.0
    for r, c in neighbourhood:
        cell_delta = after_grid[r][c]["heat"] - before_grid[r][c]["heat"]
        severity = min(1.0, max(0.0, cell_delta / max_delta)) if max_delta > 0 else 0.0
        impact_cells.append((r, c, round(severity, 3)))

    # ── Decision logic ──────────────────────────────────────────────
    reasons = []
    reject_flags = 0
    warn_flags = 0

    # Temperature check
    if delta_temp >= _TEMP_REJECT:
        reasons.append(f"Increases local temperature by {delta_temp:+.1f} °C (critical)")
        reject_flags += 1
    elif delta_temp >= _TEMP_WARN:
        reasons.append(f"Increases local temperature by {delta_temp:+.1f} °C (moderate)")
        warn_flags += 1
    elif delta_temp > 0.1:
        reasons.append(f"Minor temperature increase of {delta_temp:+.1f} °C")

    # Wind check
    if wind_reduction >= _WIND_REJECT:
        reasons.append(f"Blocks {wind_reduction:.0f}% of local airflow (severe)")
        reject_flags += 1
    elif wind_reduction >= _WIND_WARN:
        reasons.append(f"Reduces local airflow by {wind_reduction:.0f}% (moderate)")
        warn_flags += 1
    elif wind_reduction > 2:
        reasons.append(f"Minor wind reduction of {wind_reduction:.0f}%")

    # Heat accumulation
    if heat_accum >= _HEAT_ACCUM_REJECT:
        reasons.append(f"Heat accumulation score: {heat_accum:.1f} (high density)")
        reject_flags += 1
    elif heat_accum >= _HEAT_ACCUM_WARN:
        reasons.append(f"Heat accumulation score: {heat_accum:.1f} (elevated)")
        warn_flags += 1

    # Cooling loss
    if cooling_loss >= _COOL_LOSS_REJECT:
        reasons.append(f"Cooling loss index: {cooling_loss:.1f} (significant green/water removal)")
        reject_flags += 1
    elif cooling_loss >= _COOL_LOSS_WARN:
        reasons.append(f"Cooling loss index: {cooling_loss:.1f} (moderate)")
        warn_flags += 1

    # Negative delta_temp (improvement) is always good
    if delta_temp <= -0.5:
        reasons.append(f"Reduced local temperature by {abs(delta_temp):.1f} °C — positive impact!")

    # Classify
    cell_type = new_grid[row][col]["type"]
    cell_height = new_grid[row][col]["height"]

    if cell_type in ("vegetation", "water"):
        # Greening / water is almost always approved
        decision = "APPROVE"
        decision_color = "#10b981"
        decision_emoji = "✅"
        if not reasons:
            reasons.append("Adding green/water infrastructure improves microclimate")
    elif reject_flags >= 2 or (reject_flags >= 1 and warn_flags >= 1):
        decision = "REJECT"
        decision_color = "#ef4444"
        decision_emoji = "❌"
    elif reject_flags >= 1 or warn_flags >= 2:
        decision = "CONDITIONAL"
        decision_color = "#f59e0b"
        decision_emoji = "⚠️"
    elif warn_flags >= 1:
        decision = "CONDITIONAL"
        decision_color = "#f59e0b"
        decision_emoji = "⚠️"
    else:
        decision = "APPROVE"
        decision_color = "#10b981"
        decision_emoji = "✅"
        if not reasons:
            reasons.append("Minimal impact on microclimate — change is safe")

    # ── Suggestions (for CONDITIONAL / REJECT) ──────────────────────
    suggestions = _generate_suggestions(
        decision, cell_type, cell_height, delta_temp,
        wind_reduction, heat_accum, cooling_loss, row, col,
        rows_g, cols_g,
    )

    return {
        "delta_temp": delta_temp,
        "wind_reduction": wind_reduction,
        "heat_accum_score": heat_accum,
        "cooling_loss_index": cooling_loss,
        "decision": decision,
        "decision_color": decision_color,
        "decision_emoji": decision_emoji,
        "reasons": reasons,
        "suggestions": suggestions,
        "impact_cells": impact_cells,
        "cell_type": cell_type,
        "cell_height": cell_height,
    }


# ═══════════════════════════════════════════════════════════════════
# SUGGESTION GENERATOR
# ═══════════════════════════════════════════════════════════════════
def _generate_suggestions(
    decision, cell_type, cell_height, delta_temp,
    wind_reduction, heat_accum, cooling_loss,
    row, col, rows_g, cols_g,
):
    """Generate actionable, specific suggestions based on impact analysis."""
    suggestions = []

    if decision == "APPROVE":
        return suggestions  # no mitigation needed

    # ── Height reduction ────────────────────────────────────────────
    if cell_type == "building" and cell_height >= 3:
        reduced = max(1, cell_height - 2)
        est_temp_save = (cell_height - reduced) * 1.5 * 0.15  # rough estimate
        suggestions.append({
            "icon": "📐",
            "text": f"Reduce building height from {cell_height} to {reduced} floors",
            "detail": f"Estimated temp reduction: ~{est_temp_save:.1f} °C, improved wind passage",
            "priority": "high" if cell_height >= 4 else "medium",
        })

    # ── Vegetation buffer ───────────────────────────────────────────
    if delta_temp > 0.5 or heat_accum > 3:
        veg_pct = min(60, int(delta_temp * 15 + 10))
        suggestions.append({
            "icon": "🌳",
            "text": f"Add ~{veg_pct}% vegetation cover around this building",
            "detail": f"Plant trees in adjacent cells to offset {delta_temp:+.1f} °C heat gain",
            "priority": "high",
        })

    # ── Cool roof ──────────────────────────────────────────────────
    if cell_type == "building" and delta_temp > 1.0:
        suggestions.append({
            "icon": "🏗️",
            "text": "Apply cool-roof coating or green-roof design",
            "detail": "Can reduce surface temperature by ~2–3 °C through reflective materials",
            "priority": "medium",
        })

    # ── Airflow corridor ────────────────────────────────────────────
    if wind_reduction > 15:
        direction = "east-west" if col < cols_g // 2 else "along the sea-breeze axis"
        suggestions.append({
            "icon": "💨",
            "text": f"Create an airflow corridor {direction}",
            "detail": f"Remove or lower buildings in row {row} to restore {wind_reduction:.0f}% blocked wind",
            "priority": "high" if wind_reduction > 30 else "medium",
        })

    # ── Water feature ───────────────────────────────────────────────
    if heat_accum > 5 and cooling_loss > 2:
        suggestions.append({
            "icon": "💧",
            "text": "Introduce a water feature in the adjacent area",
            "detail": "Water bodies provide strong evaporative cooling, reducing temps by 3–5 °C",
            "priority": "medium",
        })

    # ── Building setback ────────────────────────────────────────────
    if cell_type == "building" and wind_reduction > 20:
        suggestions.append({
            "icon": "↔️",
            "text": "Increase building setback (spacing from neighbours)",
            "detail": "Wider gaps between buildings allow wind to flow through, reducing stagnant heat zones",
            "priority": "medium",
        })

    # Always at least one suggestion for non-approve
    if not suggestions:
        suggestions.append({
            "icon": "ℹ️",
            "text": "Monitor this area after development",
            "detail": "Current impact is borderline — track temperature and wind changes over time",
            "priority": "low",
        })

    return suggestions


# ═══════════════════════════════════════════════════════════════════
# IMPACT HEATMAP DATA (for Plotly overlay)
# ═══════════════════════════════════════════════════════════════════
def build_impact_matrix(grid, impact_cells):
    """
    Return a 2D array (same shape as grid) with impact severity values.
    0 = no impact, 0-1 = impact severity. Non-impacted cells are NaN.
    """
    rows, cols = len(grid), len(grid[0])
    matrix = np.full((rows, cols), np.nan)
    for r, c, severity in impact_cells:
        matrix[r, c] = severity
    return matrix
