"""
BreezePath AI — Advanced Visualization Helpers
Split-view, hotspot detection, wind impact, story mode, and comparison charts.
"""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

_CELL_EMOJI = {"empty": "⬜", "building": "🏢", "vegetation": "🌳", "water": "💧"}

# ═══════════════════════════════════════════════════════════════════
# HOTSPOT DETECTION
# ═══════════════════════════════════════════════════════════════════
def detect_hotspots(grid, wind_field, top_n=3):
    """Return top-N hottest cells and top-N worst-airflow cells."""
    rows, cols = len(grid), len(grid[0])
    heat_list, wind_list = [], []
    for r in range(rows):
        for c in range(cols):
            heat_list.append((grid[r][c]["heat"], r, c))
            wind_list.append((float(wind_field[r, c]), r, c))
    heat_list.sort(key=lambda x: -x[0])
    wind_list.sort(key=lambda x: x[0])
    return {
        "hot_zones": [(r, c, t) for t, r, c in heat_list[:top_n]],
        "dead_wind": [(r, c, w) for w, r, c in wind_list[:top_n]],
    }


# ═══════════════════════════════════════════════════════════════════
# STORY MODE — NARRATIVE GENERATOR
# ═══════════════════════════════════════════════════════════════════
def generate_story(grid, prev_grid, wind_field, prev_wind, mets, prev_mets, edit_pos):
    """Generate narrative sentences describing the impact of the last change."""
    if prev_grid is None or prev_mets is None:
        return []
    stories = []
    r, c = edit_pos or (0, 0)
    cell = grid[r][c]
    prev_cell = prev_grid[r][c]
    dt = mets["avg_temp"] - prev_mets["avg_temp"]
    dw = mets["wind_efficiency"] - prev_mets["wind_efficiency"]
    dc = mets["cooling_score"] - prev_mets["cooling_score"]

    # What was placed
    if cell["type"] != prev_cell["type"]:
        action = f"Replacing {_CELL_EMOJI.get(prev_cell['type'],'')} {prev_cell['type']} with {_CELL_EMOJI.get(cell['type'],'')} {cell['type']}"
        stories.append(f"**{action}** at ({r}, {c}).")

    # Temperature narrative
    if abs(dt) >= 0.05:
        verb = "increased" if dt > 0 else "reduced"
        stories.append(f"🌡️ Average city temperature **{verb} by {abs(dt):.2f} °C**.")

    # Wind narrative
    if abs(dw) >= 0.5:
        verb = "improved" if dw > 0 else "decreased"
        stories.append(f"🌬️ Wind efficiency **{verb} by {abs(dw):.1f}%**.")

    # Local impact
    rows, cols = len(grid), len(grid[0])
    affected = 0
    for dr in range(-2, 3):
        for dc2 in range(-2, 3):
            nr, nc = r + dr, c + dc2
            if 0 <= nr < rows and 0 <= nc < cols:
                cell_dt = grid[nr][nc]["heat"] - prev_grid[nr][nc]["heat"]
                if abs(cell_dt) > 0.3:
                    affected += 1
    if affected > 1:
        stories.append(f"📍 Change affected **{affected} nearby cells** in the surrounding area.")

    # Wind shadow
    if cell["type"] == "building" and dw < -0.5:
        shadow_cells = 0
        for cc in range(c + 1, min(c + cell["height"] + 2, cols)):
            if float(wind_field[r, cc]) < 0.3:
                shadow_cells += 1
        if shadow_cells > 0:
            stories.append(f"💨 New building created a **wind shadow affecting {shadow_cells} downwind cells**.")

    # Cooling
    if dc > 0.5:
        stories.append(f"❄️ Cooling score **improved by {dc:.1f} points** — positive impact!")
    elif dc < -0.5:
        stories.append(f"⚠️ Cooling score **dropped by {abs(dc):.1f} points** — consider mitigation.")

    # Energy savings estimate
    if dt < -0.1:
        savings = min(25, abs(dt) * 5)
        stories.append(f"⚡ Estimated energy savings: **~{savings:.0f}%** reduction in cooling demand.")
    elif dt > 0.3:
        extra = min(30, dt * 6)
        stories.append(f"⚡ Estimated energy cost increase: **~{extra:.0f}%** additional cooling needed.")

    if not stories:
        stories.append("ℹ️ Minimal measurable impact from this change.")
    return stories


# ═══════════════════════════════════════════════════════════════════
# ENERGY SAVINGS ESTIMATE
# ═══════════════════════════════════════════════════════════════════
def estimate_energy_savings(mets, prev_mets):
    if prev_mets is None:
        return None
    dt = mets["avg_temp"] - prev_mets["avg_temp"]
    if dt < 0:
        return round(min(25, abs(dt) * 5), 1)
    elif dt > 0:
        return round(-min(30, dt * 6), 1)
    return 0.0


# ═══════════════════════════════════════════════════════════════════
# SPLIT-VIEW: SIDE-BY-SIDE BEFORE/AFTER HEATMAPS
# ═══════════════════════════════════════════════════════════════════
def build_split_view(grid, prev_grid, wind_field, prev_wind):
    rows, cols = len(grid), len(grid[0])
    heat_before = [[prev_grid[r][c]["heat"] for c in range(cols)] for r in range(rows)]
    heat_after = [[grid[r][c]["heat"] for c in range(cols)] for r in range(rows)]
    cs = [[0,"#064e3b"],[0.2,"#059669"],[0.4,"#84cc16"],[0.6,"#facc15"],[0.8,"#f97316"],[1,"#dc2626"]]

    all_vals = [v for row in heat_before for v in row] + [v for row in heat_after for v in row]
    zmin, zmax = min(all_vals), max(all_vals)

    fig = make_subplots(rows=1, cols=2, subplot_titles=["⬅️ Before", "After ➡️"], horizontal_spacing=0.06)
    fig.add_trace(go.Heatmap(z=heat_before, colorscale=cs, zmin=zmin, zmax=zmax, showscale=False,
        hovertemplate="Row %{y}, Col %{x}<br>Temp: %{z:.1f} °C<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Heatmap(z=heat_after, colorscale=cs, zmin=zmin, zmax=zmax,
        colorbar=dict(title=dict(text="°C", font=dict(color="#94a3b8")), tickfont=dict(color="#94a3b8"), x=1.02),
        hovertemplate="Row %{y}, Col %{x}<br>Temp: %{z:.1f} °C<extra></extra>"), row=1, col=2)
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#94a3b8", family="Inter"), height=520,
        margin=dict(l=30, r=30, t=40, b=30),
    )
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False)
    return fig


# ═══════════════════════════════════════════════════════════════════
# WIND IMPACT ARROWS (green = improved, red = blocked)
# ═══════════════════════════════════════════════════════════════════
def build_wind_impact_fig(wind_field, prev_wind):
    rows, cols = wind_field.shape
    diff = wind_field - prev_wind
    fig = go.Figure()
    fig.add_trace(go.Heatmap(
        z=diff.tolist(), colorscale=[[0,"#ef4444"],[0.5,"#1e293b"],[1,"#22c55e"]],
        zmid=0, colorbar=dict(title=dict(text="Δ Wind", font=dict(color="#94a3b8")), tickfont=dict(color="#94a3b8")),
        hovertemplate="Row %{y}, Col %{x}<br>ΔWind: %{z:+.2f}<extra></extra>",
    ))
    step = 2
    for r in range(0, rows, step):
        for c in range(0, cols, step):
            d = float(diff[r, c])
            if abs(d) < 0.01:
                continue
            color = "rgba(34,197,94,0.8)" if d > 0 else "rgba(239,68,68,0.8)"
            mag = min(abs(d) * 2, 0.8)
            fig.add_annotation(
                x=c + mag * (1 if d > 0 else -1) * 0.5, y=r, ax=c, ay=r,
                xref="x", yref="y", axref="x", ayref="y",
                showarrow=True, arrowhead=2, arrowsize=1.3, arrowwidth=2, arrowcolor=color,
            )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#94a3b8", family="Inter"), height=520,
        margin=dict(l=30, r=30, t=30, b=30),
        yaxis=dict(autorange="reversed", showgrid=False), xaxis=dict(showgrid=False),
    )
    return fig


# ═══════════════════════════════════════════════════════════════════
# HOTSPOT MAP
# ═══════════════════════════════════════════════════════════════════
def build_hotspot_fig(grid, wind_field, hotspots):
    rows, cols = len(grid), len(grid[0])
    heat_z = [[grid[r][c]["heat"] for c in range(cols)] for r in range(rows)]
    fig = go.Figure()
    fig.add_trace(go.Heatmap(
        z=heat_z, colorscale=[[0,"#064e3b"],[0.2,"#059669"],[0.4,"#84cc16"],[0.6,"#facc15"],[0.8,"#f97316"],[1,"#dc2626"]],
        colorbar=dict(title=dict(text="°C", font=dict(color="#94a3b8")), tickfont=dict(color="#94a3b8")),
        hovertemplate="Row %{y}, Col %{x}<br>Temp: %{z:.1f} °C<extra></extra>",
    ))
    # Hot zone markers
    hr = [h[0] for h in hotspots["hot_zones"]]
    hc = [h[1] for h in hotspots["hot_zones"]]
    ht = [f"🔥 {h[2]:.1f}°C" for h in hotspots["hot_zones"]]
    fig.add_trace(go.Scatter(x=hc, y=hr, mode="markers+text", text=ht, textposition="top center",
        textfont=dict(color="#fbbf24", size=11, family="Inter"),
        marker=dict(size=16, color="rgba(239,68,68,0.7)", symbol="circle", line=dict(width=2, color="#fbbf24")),
        hovertemplate="%{text}<extra>Hot Zone</extra>", showlegend=False))
    # Dead wind markers
    wr = [w[0] for w in hotspots["dead_wind"]]
    wc = [w[1] for w in hotspots["dead_wind"]]
    wt = [f"💨 {w[2]:.2f}" for w in hotspots["dead_wind"]]
    fig.add_trace(go.Scatter(x=wc, y=wr, mode="markers+text", text=wt, textposition="bottom center",
        textfont=dict(color="#38bdf8", size=11, family="Inter"),
        marker=dict(size=14, color="rgba(56,189,248,0.6)", symbol="diamond", line=dict(width=2, color="#38bdf8")),
        hovertemplate="%{text}<extra>Dead Wind</extra>", showlegend=False))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#94a3b8", family="Inter"), height=560,
        margin=dict(l=30, r=30, t=30, b=30),
        yaxis=dict(autorange="reversed", showgrid=False), xaxis=dict(showgrid=False),
    )
    return fig


# ═══════════════════════════════════════════════════════════════════
# MINI COMPARISON CHARTS
# ═══════════════════════════════════════════════════════════════════
def build_comparison_charts(mets, prev_mets):
    labels = ["Avg Temp", "Max Temp", "Wind Eff.", "Cool Score"]
    before = [prev_mets["avg_temp"], prev_mets["max_temp"], prev_mets["wind_efficiency"], prev_mets["cooling_score"]]
    after = [mets["avg_temp"], mets["max_temp"], mets["wind_efficiency"], mets["cooling_score"]]

    fig = make_subplots(rows=1, cols=2, subplot_titles=["Temperature (°C)", "Wind & Cooling"],
                        horizontal_spacing=0.15)
    # Temp bars
    fig.add_trace(go.Bar(name="Before", x=labels[:2], y=before[:2],
        marker_color="rgba(99,102,241,0.6)", text=[f"{v:.1f}" for v in before[:2]], textposition="outside",
        textfont=dict(color="#94a3b8", size=10)), row=1, col=1)
    fig.add_trace(go.Bar(name="After", x=labels[:2], y=after[:2],
        marker_color="rgba(244,63,94,0.7)", text=[f"{v:.1f}" for v in after[:2]], textposition="outside",
        textfont=dict(color="#94a3b8", size=10)), row=1, col=1)
    # Wind & Cooling bars
    fig.add_trace(go.Bar(name="Before", x=labels[2:], y=before[2:],
        marker_color="rgba(99,102,241,0.6)", text=[f"{v:.1f}" for v in before[2:]], textposition="outside",
        textfont=dict(color="#94a3b8", size=10), showlegend=False), row=1, col=2)
    fig.add_trace(go.Bar(name="After", x=labels[2:], y=after[2:],
        marker_color="rgba(34,197,94,0.7)", text=[f"{v:.1f}" for v in after[2:]], textposition="outside",
        textfont=dict(color="#94a3b8", size=10), showlegend=False), row=1, col=2)

    fig.update_layout(
        barmode="group", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#94a3b8", family="Inter", size=11), height=280,
        margin=dict(l=30, r=30, t=40, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.08, font=dict(size=10)),
    )
    fig.update_yaxes(showgrid=True, gridcolor="rgba(99,102,241,0.08)")
    fig.update_xaxes(showgrid=False)
    return fig
