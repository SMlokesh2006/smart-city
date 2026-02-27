"""
BreezePath AI — Premium Streamlit Dashboard
Hackathon-grade interactive urban heat & airflow simulator
with Decision Intelligence Engine.
"""

import json
import copy
import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from data import generate_city
from model import compute_heat
from simulation import simulate_wind
from metrics import compute_metrics
from decision import analyse_impact, build_impact_matrix
from viz_helpers import (
    detect_hotspots, generate_story, estimate_energy_savings,
    build_split_view, build_wind_impact_fig, build_hotspot_fig, build_comparison_charts,
)
from threejs_view import render_3d_city
from future_sim import predict_future_state, detect_risk_zones, generate_future_story
from optimizer import optimize_cooling, compute_optimization_impact, generate_optimizer_story
import streamlit.components.v1 as components

# ════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="BreezePath AI",
    page_icon="🌬️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ════════════════════════════════════════════════════════════════════
# PREMIUM CSS
# ════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
* { font-family: 'Inter', sans-serif; }
.stApp {
    background: linear-gradient(145deg, #080b1a 0%, #0d1231 40%, #151c44 70%, #0a0f2e 100%);
}
header[data-testid="stHeader"] {
    background: transparent !important;
}
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0c1029 0%, #111738 100%);
    border-right: 1px solid rgba(99,102,241,0.15);
}
section[data-testid="stSidebar"] .stMarkdown h1,
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h3,
section[data-testid="stSidebar"] .stMarkdown h4 { color: #c7d2fe !important; }
section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] .stMarkdown span,
section[data-testid="stSidebar"] .stMarkdown li { color: #94a3b8 !important; }
h1 { color: #e0e7ff !important; font-weight: 800 !important; letter-spacing: -0.5px; }
h2 { color: #c7d2fe !important; font-weight: 700 !important; }
h3, h4 { color: #a5b4fc !important; font-weight: 600 !important; }
p, span, li { color: #cbd5e1 !important; }

div[data-testid="stMetric"] {
    background: linear-gradient(135deg, rgba(99,102,241,0.08), rgba(139,92,246,0.06));
    border: 1px solid rgba(99,102,241,0.18);
    border-radius: 14px;
    padding: 16px 20px;
    backdrop-filter: blur(12px);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
div[data-testid="stMetric"]:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 30px rgba(99,102,241,0.25);
}
div[data-testid="stMetric"] label { color: #a5b4fc !important; font-size: 0.8rem; }
div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
    color: #ffffff !important; font-weight: 700; font-size: 1.5rem;
}

.stButton > button {
    background: linear-gradient(135deg, #6366f1, #8b5cf6);
    color: white !important; border: none; border-radius: 10px;
    font-weight: 600; padding: 10px 20px; letter-spacing: 0.3px;
    transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1);
    box-shadow: 0 2px 10px rgba(99,102,241,0.3);
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 25px rgba(99,102,241,0.5);
    background: linear-gradient(135deg, #818cf8, #a78bfa);
}

.stTabs [data-baseweb="tab-list"] {
    gap: 8px; background: rgba(15,23,42,0.5); border-radius: 12px; padding: 4px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px; color: #94a3b8 !important; font-weight: 500; padding: 8px 16px;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important; color: white !important;
}

.streamlit-expanderHeader {
    color: #a5b4fc !important; font-weight: 600;
    background: rgba(99,102,241,0.05); border-radius: 10px;
}

/* INSIGHT BOXES */
.insight-box {
    background: linear-gradient(135deg, rgba(99,102,241,0.08), rgba(6,182,212,0.06));
    border: 1px solid rgba(99,102,241,0.2); border-left: 4px solid #6366f1;
    border-radius: 12px; padding: 18px 22px; margin: 8px 0; backdrop-filter: blur(8px);
}
.insight-box-warn {
    background: linear-gradient(135deg, rgba(245,158,11,0.08), rgba(239,68,68,0.05));
    border: 1px solid rgba(245,158,11,0.2); border-left: 4px solid #f59e0b;
}
.insight-box-good {
    background: linear-gradient(135deg, rgba(16,185,129,0.08), rgba(6,182,212,0.05));
    border: 1px solid rgba(16,185,129,0.2); border-left: 4px solid #10b981;
}
.insight-box-bad {
    background: linear-gradient(135deg, rgba(239,68,68,0.08), rgba(244,63,94,0.05));
    border: 1px solid rgba(239,68,68,0.2); border-left: 4px solid #ef4444;
}
.insight-box p { margin: 0; }

/* DECISION BADGE */
.decision-badge {
    display: inline-block; padding: 10px 24px; border-radius: 12px;
    font-size: 1.3rem; font-weight: 800; letter-spacing: 1px;
    text-align: center; width: 100%; margin: 8px 0;
}
.decision-approve {
    background: linear-gradient(135deg, rgba(16,185,129,0.15), rgba(6,182,212,0.1));
    border: 2px solid #10b981; color: #10b981 !important;
}
.decision-conditional {
    background: linear-gradient(135deg, rgba(245,158,11,0.15), rgba(251,191,36,0.1));
    border: 2px solid #f59e0b; color: #f59e0b !important;
}
.decision-reject {
    background: linear-gradient(135deg, rgba(239,68,68,0.15), rgba(244,63,94,0.1));
    border: 2px solid #ef4444; color: #ef4444 !important;
}

/* SUGGESTION CARD */
.suggestion-card {
    background: linear-gradient(135deg, rgba(99,102,241,0.06), rgba(139,92,246,0.04));
    border: 1px solid rgba(99,102,241,0.15); border-radius: 10px;
    padding: 12px 16px; margin: 6px 0;
}
.suggestion-card-high {
    border-left: 3px solid #ef4444;
}
.suggestion-card-medium {
    border-left: 3px solid #f59e0b;
}
.suggestion-card-low {
    border-left: 3px solid #6366f1;
}
.suggestion-card p { margin: 0; font-size: 0.85rem; }

/* IMPACT METRIC MINI */
.impact-metric {
    background: rgba(15,23,42,0.5); border: 1px solid rgba(99,102,241,0.12);
    border-radius: 10px; padding: 10px 14px; text-align: center; margin: 4px 0;
}
.impact-metric .value { font-size: 1.2rem; font-weight: 700; color: #e0e7ff !important; }
.impact-metric .label { font-size: 0.7rem; color: #64748b !important; }

/* HEADER BANNER */
.header-banner {
    background: linear-gradient(135deg, rgba(99,102,241,0.12), rgba(139,92,246,0.08), rgba(6,182,212,0.06));
    border: 1px solid rgba(99,102,241,0.15); border-radius: 20px;
    padding: 28px 36px; margin-bottom: 24px; position: relative; overflow: hidden;
}
.header-banner::before {
    content: ''; position: absolute; top: -50%; right: -20%;
    width: 300px; height: 300px;
    background: radial-gradient(circle, rgba(99,102,241,0.15) 0%, transparent 70%);
    border-radius: 50%;
}
.header-banner h1 { margin: 0 0 4px 0; font-size: 2.2rem; }
.header-banner p { color: #94a3b8 !important; font-size: 1.05rem; margin: 0; }

/* DELTA COLORS */
.delta-pos { color: #ef4444 !important; font-weight: 700; }
.delta-neg { color: #10b981 !important; font-weight: 700; }

div[data-baseweb="select"] > div {
    background: rgba(15,23,42,0.6) !important;
    border-color: rgba(99,102,241,0.2) !important;
}
</style>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════
# SESSION STATE
# ════════════════════════════════════════════════════════════════════
if "grid" not in st.session_state:
    st.session_state.grid = generate_city()
if "prev_grid" not in st.session_state:
    st.session_state.prev_grid = None
if "prev_metrics" not in st.session_state:
    st.session_state.prev_metrics = None
if "tool" not in st.session_state:
    st.session_state.tool = "building"
if "building_height" not in st.session_state:
    st.session_state.building_height = 3
if "decision_report" not in st.session_state:
    st.session_state.decision_report = None
if "last_edit_pos" not in st.session_state:
    st.session_state.last_edit_pos = None
if "prev_wind" not in st.session_state:
    st.session_state.prev_wind = None
if "optimizer_result" not in st.session_state:
    st.session_state.optimizer_result = None


# ════════════════════════════════════════════════════════════════════
# PLOTLY FIGURE BUILDERS
# ════════════════════════════════════════════════════════════════════
_CELL_EMOJI = {"empty": "⬜", "building": "🏢", "vegetation": "🌳", "water": "💧"}
emoji_map = {"building": "🏢", "vegetation": "🌳", "water": "💧", "empty": "❌"}


def _build_heat_fig(grid, wind_field, show_wind):
    rows, cols = len(grid), len(grid[0])
    heat_z = [[grid[r][c]["heat"] for c in range(cols)] for r in range(rows)]
    hover = [
        [
            f"<b>{_CELL_EMOJI.get(grid[r][c]['type'],'')} {grid[r][c]['type'].title()}</b><br>"
            f"Height: {grid[r][c]['height']}<br>Temp: {grid[r][c]['heat']:.1f} °C<br>Wind: {wind_field[r,c]:.2f}"
            for c in range(cols)
        ]
        for r in range(rows)
    ]
    fig = go.Figure()
    fig.add_trace(go.Heatmap(
        z=heat_z, text=hover, hovertemplate="%{text}<extra></extra>",
        colorscale=[[0,"#064e3b"],[0.2,"#059669"],[0.4,"#84cc16"],[0.6,"#facc15"],[0.8,"#f97316"],[1,"#dc2626"]],
        colorbar=dict(title=dict(text="°C", font=dict(color="#94a3b8")), tickfont=dict(color="#94a3b8"), bgcolor="rgba(0,0,0,0)"),
    ))
    if show_wind:
        step = 2
        for r in range(0, rows, step):
            for c in range(0, cols, step):
                mag = float(wind_field[r, c])
                opacity = max(0.15, min(1.0, mag))
                fig.add_annotation(
                    x=c + mag * 0.6, y=r, ax=c, ay=r,
                    xref="x", yref="y", axref="x", ayref="y",
                    showarrow=True, arrowhead=2, arrowsize=1.2, arrowwidth=2,
                    arrowcolor=f"rgba(255,255,255,{opacity})",
                )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#94a3b8", family="Inter"), height=560,
        margin=dict(l=40, r=20, t=40, b=40),
        yaxis=dict(autorange="reversed", showgrid=False, zeroline=False),
        xaxis=dict(showgrid=False, zeroline=False, title="Column (Sea → Inland)"),
    )
    return fig


def _build_wind_fig(wind_field):
    fig = go.Figure(data=go.Heatmap(
        z=wind_field.tolist(),
        colorscale=[[0,"#7f1d1d"],[0.25,"#dc2626"],[0.5,"#facc15"],[0.75,"#4ade80"],[1,"#06b6d4"]],
        zmin=0, zmax=1,
        colorbar=dict(title=dict(text="Wind", font=dict(color="#94a3b8")), tickfont=dict(color="#94a3b8"), bgcolor="rgba(0,0,0,0)"),
        hovertemplate="Row %{y}, Col %{x}<br>Wind: %{z:.2f}<extra></extra>",
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#94a3b8", family="Inter"), height=560,
        margin=dict(l=40, r=20, t=40, b=40),
        yaxis=dict(autorange="reversed", showgrid=False),
        xaxis=dict(showgrid=False, title="Column (Sea side →)"),
    )
    return fig


def _build_grid_fig(grid):
    rows, cols = len(grid), len(grid[0])
    _TC = {"empty": 0, "building": 1, "vegetation": 2, "water": 3}
    z = [[_TC[grid[r][c]["type"]] for c in range(cols)] for r in range(rows)]
    text = [[f"{_CELL_EMOJI.get(grid[r][c]['type'],'')} {grid[r][c]['type'].title()}\nH={grid[r][c]['height']}" for c in range(cols)] for r in range(rows)]
    fig = go.Figure(data=go.Heatmap(
        z=z, text=text, hovertemplate="%{text}<extra></extra>",
        colorscale=[[0,"#1e293b"],[0.33,"#6366f1"],[0.66,"#22c55e"],[1,"#0ea5e9"]],
        zmin=0, zmax=3, showscale=False,
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#94a3b8", family="Inter"), height=560,
        margin=dict(l=40, r=20, t=40, b=40),
        yaxis=dict(autorange="reversed", showgrid=False),
        xaxis=dict(showgrid=False),
    )
    return fig


def _build_diff_fig(grid, prev_grid):
    rows, cols = len(grid), len(grid[0])
    diff = [[grid[r][c]["heat"] - prev_grid[r][c]["heat"] for c in range(cols)] for r in range(rows)]
    fig = go.Figure(data=go.Heatmap(
        z=diff, colorscale=[[0,"#06b6d4"],[0.5,"#1e293b"],[1,"#ef4444"]],
        zmid=0,
        colorbar=dict(title=dict(text="Δ°C", font=dict(color="#94a3b8")), tickfont=dict(color="#94a3b8"), bgcolor="rgba(0,0,0,0)"),
        hovertemplate="Row %{y}, Col %{x}<br>ΔTemp: %{z:+.1f} °C<extra></extra>",
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#94a3b8", family="Inter"), height=560,
        margin=dict(l=40, r=20, t=40, b=40),
        yaxis=dict(autorange="reversed", showgrid=False),
        xaxis=dict(showgrid=False),
    )
    return fig


def _build_impact_fig(grid, impact_matrix, edit_row, edit_col):
    """Build impact zone overlay heatmap highlighting affected cells."""
    rows, cols = len(grid), len(grid[0])
    # Base: grid type for context
    _TC = {"empty": 0, "building": 1, "vegetation": 2, "water": 3}
    base_z = [[_TC[grid[r][c]["type"]] for c in range(cols)] for r in range(rows)]

    hover = [
        [
            f"<b>({r}, {c})</b> {_CELL_EMOJI.get(grid[r][c]['type'],'')} {grid[r][c]['type'].title()}<br>"
            f"Impact: {'%.0f' % (impact_matrix[r,c]*100) if not np.isnan(impact_matrix[r,c]) else 'none'}%"
            for c in range(cols)
        ]
        for r in range(rows)
    ]

    fig = go.Figure()

    # Background grid
    fig.add_trace(go.Heatmap(
        z=base_z, showscale=False, opacity=0.3,
        colorscale=[[0,"#1e293b"],[0.33,"#6366f1"],[0.66,"#22c55e"],[1,"#0ea5e9"]],
        zmin=0, zmax=3, hoverinfo="skip",
    ))

    # Impact overlay
    fig.add_trace(go.Heatmap(
        z=impact_matrix.tolist(), text=hover, hovertemplate="%{text}<extra></extra>",
        colorscale=[[0,"rgba(34,197,94,0.6)"],[0.5,"rgba(250,204,21,0.7)"],[1,"rgba(239,68,68,0.8)"]],
        zmin=0, zmax=1, showscale=True,
        colorbar=dict(title=dict(text="Impact", font=dict(color="#94a3b8")), tickfont=dict(color="#94a3b8"), bgcolor="rgba(0,0,0,0)"),
    ))

    # Mark the edited cell
    fig.add_trace(go.Scatter(
        x=[edit_col], y=[edit_row], mode="markers",
        marker=dict(size=18, color="white", symbol="x", line=dict(width=2, color="#6366f1")),
        hovertemplate=f"<b>Edited Cell</b> ({edit_row}, {edit_col})<extra></extra>",
        showlegend=False,
    ))

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#94a3b8", family="Inter"), height=560,
        margin=dict(l=40, r=20, t=40, b=40),
        yaxis=dict(autorange="reversed", showgrid=False),
        xaxis=dict(showgrid=False),
    )
    return fig


# ════════════════════════════════════════════════════════════════════
# SIDEBAR — CONTROL CENTER
# ════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 12px 0 8px 0;">
        <span style="font-size:2.4rem;">🌬️</span><br>
        <span style="font-size:1.3rem; font-weight:800; color:#e0e7ff; letter-spacing:-0.5px;">BreezePath AI</span><br>
        <span style="font-size:0.78rem; color:#64748b;">Urban Microclimate Simulator</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # ── CITY EDITING TOOLS ──────────────────────────────────────────
    st.markdown("#### 🔧 City Editing Tools")
    tools = {"🏢 Building": "building", "🌳 Trees": "vegetation", "💧 Water": "water", "❌ Remove": "empty"}
    tool_cols = st.columns(4)
    for i, (label, val) in enumerate(tools.items()):
        with tool_cols[i]:
            if st.button(label, key=f"tool_{val}", use_container_width=True):
                st.session_state.tool = val

    current_tool = st.session_state.tool
    st.markdown(f"<p style='text-align:center; font-size:0.85rem; color:#818cf8;'>Active: {emoji_map[current_tool]} <b>{current_tool.title()}</b></p>", unsafe_allow_html=True)

    st.markdown("---")

    # ── BUILDING SETTINGS ───────────────────────────────────────────
    st.markdown("#### 🏗️ Building Settings")
    st.session_state.building_height = st.slider(
        "Height (floors)", 1, 5, st.session_state.building_height,
        help="Set height for new buildings (1-5 floors)"
    )

    st.markdown("---")

    # ── CELL PLACEMENT ──────────────────────────────────────────────
    st.markdown("#### 📍 Place Cell")
    pc1, pc2 = st.columns(2)
    with pc1:
        paint_row = st.number_input("Row", 0, 19, 0, step=1, key="pr")
    with pc2:
        paint_col = st.number_input("Col", 0, 19, 0, step=1, key="pc")

    # Show selected cell info
    sel_cell = st.session_state.grid[paint_row][paint_col]
    st.markdown(
        f"""<div style="background: rgba(99,102,241,0.06); border:1px solid rgba(99,102,241,0.15);
        border-radius:10px; padding:10px 14px; margin:6px 0; font-size:0.82rem;">
        <b style="color:#a5b4fc;">Selected Cell ({paint_row}, {paint_col})</b><br>
        <span style="color:#94a3b8;">Type:</span> <span style="color:#e2e8f0;">{emoji_map.get(sel_cell['type'],'⬜')} {sel_cell['type'].title()}</span><br>
        <span style="color:#94a3b8;">Height:</span> <span style="color:#e2e8f0;">{sel_cell['height']}</span>  |  
        <span style="color:#94a3b8;">Heat:</span> <span style="color:#e2e8f0;">{sel_cell['heat']:.1f}°C</span>
        </div>""",
        unsafe_allow_html=True,
    )

    if st.button("✏️  Apply Tool", use_container_width=True, key="apply_tool"):
        # Snapshot current state for before/after + decision analysis
        st.session_state.prev_grid = copy.deepcopy(st.session_state.grid)
        st.session_state.prev_metrics = None
        st.session_state.prev_wind = None

        h = st.session_state.building_height if current_tool == "building" else (1 if current_tool == "vegetation" else 0)
        st.session_state.grid[paint_row][paint_col] = {
            "type": current_tool, "height": h, "heat": 0.0, "wind_block": 0.0,
        }
        st.session_state.last_edit_pos = (paint_row, paint_col)

        # Run decision analysis
        st.session_state.decision_report = analyse_impact(
            st.session_state.prev_grid,
            st.session_state.grid,
            paint_row, paint_col,
        )

    st.markdown("---")

    # ── SIMULATION CONTROLS ─────────────────────────────────────────
    st.markdown("#### ⚡ Simulation Controls")

    if st.button("🎲  Regenerate City", use_container_width=True):
        st.session_state.prev_grid = copy.deepcopy(st.session_state.grid)
        st.session_state.prev_metrics = None
        st.session_state.prev_wind = None
        st.session_state.grid = generate_city()
        st.session_state.decision_report = None
        st.session_state.last_edit_pos = None

    if st.button("🧹  Reset City", use_container_width=True):
        st.session_state.prev_grid = copy.deepcopy(st.session_state.grid)
        st.session_state.prev_metrics = None
        st.session_state.prev_wind = None
        st.session_state.grid = [
            [{"type": "empty", "height": 0, "heat": 0.0, "wind_block": 0.0} for _ in range(20)]
            for _ in range(20)
        ]
        st.session_state.decision_report = None
        st.session_state.last_edit_pos = None

    st.markdown("---")

    # ── FUTURE SIMULATION ────────────────────────────────────────────
    st.markdown("#### ⏳ Future Simulation")
    growth_level = st.slider("Urban Growth Level", 0, 100, 0, 5, key="growth_slider",
                             help="Simulate how the city evolves with increasing urbanization")

    st.markdown("---")

    # ── AI COOLING OPTIMIZER ─────────────────────────────────────────
    st.markdown("#### 🧠 AI Cooling Optimizer")
    budget_mode = st.toggle("💰 Enable Budget Mode", value=False, key="budget_mode")
    budget_val = None
    if budget_mode:
        budget_val = st.slider("Budget (₹ lakh)", 1, 50, 10, 1, key="budget_slider")
    if st.button("🚀  Run AI Optimizer", use_container_width=True, key="run_optimizer"):
        st.session_state.optimizer_result = "running"


# ════════════════════════════════════════════════════════════════════
# RUN SIMULATION
# ════════════════════════════════════════════════════════════════════
if st.session_state.prev_grid is not None and st.session_state.prev_metrics is None:
    prev_g = compute_heat(st.session_state.prev_grid)
    prev_w = simulate_wind(prev_g)
    st.session_state.prev_metrics = compute_metrics(prev_g, prev_w)
    st.session_state.prev_grid = prev_g
    st.session_state.prev_wind = prev_w

grid = compute_heat(st.session_state.grid)
wind_field = simulate_wind(grid)
mets = compute_metrics(grid, wind_field)
st.session_state.grid = grid

prev_mets = st.session_state.prev_metrics
prev_wind = st.session_state.prev_wind
report = st.session_state.decision_report
hotspots = detect_hotspots(grid, wind_field)

# Future simulation
future_grid, future_wind, future_mets, risk_zones = None, None, None, None
if growth_level > 0:
    future_grid, future_wind, future_mets = predict_future_state(grid, growth_level)
    risk_zones = detect_risk_zones(future_grid, future_wind)

# AI Optimizer
opt_suggestions, opt_impact, opt_spent = None, None, None
if st.session_state.optimizer_result == "running":
    opt_suggestions, opt_spent = optimize_cooling(grid, budget=budget_val)
    if opt_suggestions:
        opt_impact = compute_optimization_impact(grid, opt_suggestions)
    st.session_state.optimizer_result = {
        "suggestions": opt_suggestions, "impact": opt_impact, "spent": opt_spent,
    }
elif isinstance(st.session_state.optimizer_result, dict):
    opt_suggestions = st.session_state.optimizer_result["suggestions"]
    opt_impact = st.session_state.optimizer_result["impact"]
    opt_spent = st.session_state.optimizer_result["spent"]


# ════════════════════════════════════════════════════════════════════
# HEADER BANNER
# ════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="header-banner">
    <h1 style="font-size:2.2rem; margin:0 0 4px 0;">🌬️ BreezePath AI</h1>
    <p style="color:#94a3b8 !important; font-size:1.05rem; margin:0;">
        Real-Time Urban Microclimate Simulator &nbsp;·&nbsp; Heat &nbsp;·&nbsp; Wind &nbsp;·&nbsp; Decision Intelligence
    </p>
</div>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════
# METRICS ROW
# ════════════════════════════════════════════════════════════════════
def _delta_str(current, previous, invert=False):
    if previous is None:
        return None, "off"
    d = current - previous
    if abs(d) < 0.01:
        return None, "off"
    return f"{d:+.1f}", "inverse" if invert else "normal"

m1, m2, m3, m4 = st.columns(4)
d_avg, d_avg_c = _delta_str(mets["avg_temp"], prev_mets["avg_temp"] if prev_mets else None, invert=True)
d_max, d_max_c = _delta_str(mets["max_temp"], prev_mets["max_temp"] if prev_mets else None, invert=True)
d_wind, d_wind_c = _delta_str(mets["wind_efficiency"], prev_mets["wind_efficiency"] if prev_mets else None)
d_cool, d_cool_c = _delta_str(mets["cooling_score"], prev_mets["cooling_score"] if prev_mets else None)

m1.metric("🌡️ Avg Temperature", f"{mets['avg_temp']} °C", delta=d_avg, delta_color=d_avg_c)
m2.metric("🔥 Max Temperature", f"{mets['max_temp']} °C", delta=d_max, delta_color=d_max_c)
m3.metric("💨 Wind Efficiency", f"{mets['wind_efficiency']}%", delta=d_wind, delta_color=d_wind_c)
m4.metric("❄️ Cooling Score", f"{mets['cooling_score']}/100", delta=d_cool, delta_color=d_cool_c)

st.markdown("")


# ════════════════════════════════════════════════════════════════════
# MAIN LAYOUT: VISUALIZATION + DECISION PANEL
# ════════════════════════════════════════════════════════════════════
viz_col, decision_col = st.columns([3, 1.4])

has_prev = st.session_state.prev_grid is not None and prev_mets is not None

# ── CENTER: VISUALIZATION ──────────────────────────────────────────
with viz_col:
    show_wind = st.toggle("🌬️ Show Wind Arrows", value=True, key="show_wind")

    tabs = ["🏙️ 3D City", "🌡️ Heat + Wind", "💨 Wind Field", "🏗️ City Grid", "📊 Diff Map",
            "🔀 Split View", "🌬️ Wind Impact", "📍 Hotspots"]
    if report:
        tabs.append("🎯 Impact Zone")
    if future_grid is not None:
        tabs.append("⚠️ Future Risk")
    if opt_suggestions:
        tabs.append("🧠 AI Optimizer")

    tab_objects = st.tabs(tabs)

    # 3D City
    with tab_objects[0]:
        components.html(render_3d_city(grid, wind_field), height=650, scrolling=False)

    with tab_objects[1]:
        st.plotly_chart(_build_heat_fig(grid, wind_field, show_wind), use_container_width=True, key="heat_chart")

    with tab_objects[2]:
        st.plotly_chart(_build_wind_fig(wind_field), use_container_width=True, key="wind_chart")

    with tab_objects[3]:
        st.plotly_chart(_build_grid_fig(grid), use_container_width=True, key="grid_chart")

    # Diff Map
    with tab_objects[4]:
        if has_prev:
            st.plotly_chart(_build_diff_fig(grid, st.session_state.prev_grid), use_container_width=True, key="diff_chart")
            dc1, dc2, dc3 = st.columns(3)
            temp_chg = mets["avg_temp"] - prev_mets["avg_temp"]
            wind_chg = mets["wind_efficiency"] - prev_mets["wind_efficiency"]
            cool_chg = mets["cooling_score"] - prev_mets["cooling_score"]
            dc1.markdown(f"**Avg Temp Δ:** <span class='{'delta-pos' if temp_chg > 0 else 'delta-neg'}'>{temp_chg:+.2f} °C</span>", unsafe_allow_html=True)
            dc2.markdown(f"**Wind Δ:** <span class='{'delta-pos' if wind_chg < 0 else 'delta-neg'}'>{wind_chg:+.2f}%</span>", unsafe_allow_html=True)
            dc3.markdown(f"**Cooling Δ:** <span class='{'delta-pos' if cool_chg < 0 else 'delta-neg'}'>{cool_chg:+.1f}</span>", unsafe_allow_html=True)
        else:
            st.info("🔄 Make a change to see the temperature difference map.")

    # Split View — side-by-side
    with tab_objects[5]:
        if has_prev:
            st.plotly_chart(build_split_view(grid, st.session_state.prev_grid, wind_field, prev_wind), use_container_width=True, key="split_chart")
            st.markdown('<div style="text-align:center;font-size:0.8rem;color:#64748b;">⬅️ Previous state &nbsp;|&nbsp; Current state ➡️</div>', unsafe_allow_html=True)
        else:
            st.info("🔄 Make a change to see side-by-side comparison.")

    # Wind Impact
    with tab_objects[6]:
        if has_prev and prev_wind is not None:
            st.plotly_chart(build_wind_impact_fig(wind_field, prev_wind), use_container_width=True, key="windimpact_chart")
            st.markdown('<div style="text-align:center;font-size:0.8rem;color:#64748b;">🟢 Improved airflow &nbsp;&nbsp; 🔴 Blocked airflow</div>', unsafe_allow_html=True)
        else:
            st.info("🔄 Make a change to see wind impact arrows.")

    # Hotspots
    with tab_objects[7]:
        st.plotly_chart(build_hotspot_fig(grid, wind_field, hotspots), use_container_width=True, key="hotspot_chart")
        hs_c1, hs_c2 = st.columns(2)
        with hs_c1:
            st.markdown("##### 🔥 Hottest Zones")
            for r, c, t in hotspots["hot_zones"]:
                st.markdown(f"<p style='font-size:0.82rem;margin:2px 0;'>({r},{c}) — <b style=\"color:#ef4444;\">{t:.1f}°C</b></p>", unsafe_allow_html=True)
        with hs_c2:
            st.markdown("##### 💨 Dead Wind Zones")
            for r, c, w in hotspots["dead_wind"]:
                st.markdown(f"<p style='font-size:0.82rem;margin:2px 0;'>({r},{c}) — <b style=\"color:#38bdf8;\">{w:.2f}</b></p>", unsafe_allow_html=True)

    # Impact Zone tab
    if report and len(tab_objects) > 8:
        with tab_objects[8]:
            impact_mat = build_impact_matrix(grid, report["impact_cells"])
            edit_r, edit_c = st.session_state.last_edit_pos or (0, 0)
            st.plotly_chart(
                _build_impact_fig(grid, impact_mat, edit_r, edit_c),
                use_container_width=True, key="impact_chart",
            )
            st.markdown('<div style="font-size:0.8rem;color:#64748b;text-align:center;">🟢 Safe &nbsp; 🟡 Moderate &nbsp; 🔴 High Impact &nbsp; ✕ = Edited Cell</div>', unsafe_allow_html=True)

    # Future Risk Zones tab
    tab_idx = 9 if report else 8
    if future_grid is not None and len(tab_objects) > tab_idx:
        with tab_objects[tab_idx]:
            risk_colors = {"critical": 1.0, "moderate": 0.5, "safe": 0.0}
            risk_z = [[risk_colors.get(risk_zones[r][c], 0) for c in range(len(risk_zones[0]))] for r in range(len(risk_zones))]
            risk_fig = go.Figure()
            risk_fig.add_trace(go.Heatmap(
                z=risk_z, colorscale=[[0,"#22c55e"],[0.5,"#eab308"],[1,"#ef4444"]],
                showscale=False, hovertemplate="Row %{y}, Col %{x}<br>Risk: %{z:.0f}<extra></extra>",
            ))
            risk_fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#94a3b8", family="Inter"), height=520,
                margin=dict(l=30, r=30, t=30, b=30),
                yaxis=dict(autorange="reversed", showgrid=False), xaxis=dict(showgrid=False),
            )
            st.plotly_chart(risk_fig, use_container_width=True, key="risk_chart")
            st.markdown('<div style="text-align:center;font-size:0.8rem;color:#64748b;">🟢 Safe &nbsp; 🟡 Moderate &nbsp; 🔴 Critical Risk</div>', unsafe_allow_html=True)
            rc1, rc2, rc3 = st.columns(3)
            rc1.metric("🌡️ Future Avg Temp", f"{future_mets['avg_temp']} °C",
                       delta=f"{future_mets['avg_temp'] - mets['avg_temp']:+.1f}", delta_color="inverse")
            rc2.metric("💨 Future Wind", f"{future_mets['wind_efficiency']}%",
                       delta=f"{future_mets['wind_efficiency'] - mets['wind_efficiency']:+.1f}")
            rc3.metric("❄️ Future Cooling", f"{future_mets['cooling_score']}/100",
                       delta=f"{future_mets['cooling_score'] - mets['cooling_score']:+.1f}")

    # AI Optimizer Map tab
    opt_tab_idx = tab_idx + (1 if future_grid is not None else 0)
    if opt_suggestions and len(tab_objects) > opt_tab_idx:
        with tab_objects[opt_tab_idx]:
            opt_z = [[grid[r][c]["heat"] for c in range(len(grid[0]))] for r in range(len(grid))]
            opt_fig = go.Figure()
            opt_fig.add_trace(go.Heatmap(
                z=opt_z, colorscale=[[0,"#064e3b"],[0.2,"#059669"],[0.4,"#84cc16"],[0.6,"#facc15"],[0.8,"#f97316"],[1,"#dc2626"]],
                showscale=False, hovertemplate="Row %{y}, Col %{x}<br>Temp: %{z:.1f}°C<extra></extra>",
            ))
            # Mark suggested cells
            sr = [s["row"] for s in opt_suggestions]
            sc = [s["col"] for s in opt_suggestions]
            st_txt = [f"{s['icon']}" for s in opt_suggestions]
            opt_fig.add_trace(go.Scatter(x=sc, y=sr, mode="markers+text", text=st_txt,
                textposition="top center", textfont=dict(size=14),
                marker=dict(size=18, color="rgba(99,102,241,0.8)", symbol="star",
                            line=dict(width=2, color="#e0e7ff")),
                hovertemplate="%{text} (%{y},%{x})<extra>AI Suggestion</extra>", showlegend=False))
            opt_fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#94a3b8", family="Inter"), height=520,
                margin=dict(l=30, r=30, t=30, b=30),
                yaxis=dict(autorange="reversed", showgrid=False), xaxis=dict(showgrid=False),
            )
            st.plotly_chart(opt_fig, use_container_width=True, key="opt_chart")
            st.markdown('<div style="text-align:center;font-size:0.8rem;color:#64748b;">⭐ = AI-suggested cooling intervention points</div>', unsafe_allow_html=True)


# ── RIGHT: DECISION + STORY + INSIGHTS PANEL ──────────────────────
with decision_col:

    # ── Decision Report (when available) ────────────────────────────
    if report:
        st.markdown("### 🚦 Decision Engine")

        # Decision badge
        badge_cls = {
            "APPROVE": "decision-approve",
            "CONDITIONAL": "decision-conditional",
            "REJECT": "decision-reject",
        }[report["decision"]]
        st.markdown(
            f'<div class="decision-badge {badge_cls}">'
            f'{report["decision_emoji"]} {report["decision"]}</div>',
            unsafe_allow_html=True,
        )

        # What was placed
        st.markdown(
            f"""<div style="text-align:center; font-size:0.82rem; color:#94a3b8; margin:4px 0 12px 0;">
            {emoji_map.get(report['cell_type'],'⬜')} <b>{report['cell_type'].title()}</b>
            (H={report['cell_height']}) placed at ({st.session_state.last_edit_pos[0]}, {st.session_state.last_edit_pos[1]})
            </div>""",
            unsafe_allow_html=True,
        )

        # Impact metrics mini-cards
        im1, im2 = st.columns(2)
        with im1:
            temp_color = "#ef4444" if report["delta_temp"] > 1.5 else ("#f59e0b" if report["delta_temp"] > 0.5 else "#10b981")
            st.markdown(f"""<div class="impact-metric">
                <div class="label">Δ Temperature</div>
                <div class="value" style="color:{temp_color} !important;">{report['delta_temp']:+.1f}°C</div>
            </div>""", unsafe_allow_html=True)
        with im2:
            wind_color = "#ef4444" if report["wind_reduction"] > 30 else ("#f59e0b" if report["wind_reduction"] > 15 else "#10b981")
            st.markdown(f"""<div class="impact-metric">
                <div class="label">Wind Reduction</div>
                <div class="value" style="color:{wind_color} !important;">{report['wind_reduction']:.0f}%</div>
            </div>""", unsafe_allow_html=True)

        im3, im4 = st.columns(2)
        with im3:
            ha_color = "#ef4444" if report["heat_accum_score"] > 10 else ("#f59e0b" if report["heat_accum_score"] > 5 else "#10b981")
            st.markdown(f"""<div class="impact-metric">
                <div class="label">Heat Accum.</div>
                <div class="value" style="color:{ha_color} !important;">{report['heat_accum_score']:.1f}</div>
            </div>""", unsafe_allow_html=True)
        with im4:
            cl_color = "#ef4444" if report["cooling_loss_index"] > 6 else ("#f59e0b" if report["cooling_loss_index"] > 3 else "#10b981")
            st.markdown(f"""<div class="impact-metric">
                <div class="label">Cooling Loss</div>
                <div class="value" style="color:{cl_color} !important;">{report['cooling_loss_index']:.1f}</div>
            </div>""", unsafe_allow_html=True)

        # Reasons
        st.markdown("---")
        st.markdown("#### 📋 Analysis")
        for reason in report["reasons"]:
            icon = "🔴" if "critical" in reason.lower() or "severe" in reason.lower() else (
                "🟡" if "moderate" in reason.lower() or "elevated" in reason.lower() else "🟢"
            )
            st.markdown(f"<p style='font-size:0.83rem; margin:4px 0;'>{icon} {reason}</p>", unsafe_allow_html=True)

        # Suggestions
        if report["suggestions"]:
            st.markdown("---")
            st.markdown("#### 💡 AI Suggestions")
            for sug in report["suggestions"]:
                prio_cls = f"suggestion-card suggestion-card-{sug['priority']}"
                prio_label = {"high": "🔴 HIGH", "medium": "🟡 MED", "low": "🔵 LOW"}[sug["priority"]]
                st.markdown(
                    f"""<div class="{prio_cls}">
                    <p><b>{sug['icon']} {sug['text']}</b></p>
                    <p style="color:#64748b !important; font-size:0.78rem; margin-top:4px;">{sug['detail']}</p>
                    <p style="color:#475569 !important; font-size:0.7rem; margin-top:2px;">{prio_label}</p>
                    </div>""",
                    unsafe_allow_html=True,
                )

        # Explanation footer
        st.markdown("---")
        st.markdown(
            """<div style="font-size:0.72rem; color:#475569; text-align:center; padding:8px 4px;
            background:rgba(99,102,241,0.04); border-radius:8px; border:1px solid rgba(99,102,241,0.08);">
            🧠 This decision is based on simulated microclimate response using heat diffusion
            and airflow obstruction models with neighbourhood impact analysis.
            </div>""",
            unsafe_allow_html=True,
        )

    else:
        # No decision yet — show AI Insights
        st.markdown("### 🧠 AI Insights")

        insights = []
        if mets["avg_temp"] > 36:
            insights.append(("🔴 <b>Critical heat levels.</b> Urgent need for green corridors and water.", "insight-box insight-box-bad"))
        elif mets["avg_temp"] > 34:
            insights.append(("⚠️ <b>High temperature.</b> Add vegetation near hotspots.", "insight-box insight-box-warn"))
        elif mets["avg_temp"] < 28:
            insights.append(("✅ <b>Comfortable range.</b> Good green/water balance!", "insight-box insight-box-good"))
        else:
            insights.append(("ℹ️ <b>Moderate temps.</b> Adding greenery could improve comfort.", "insight-box"))

        if mets["wind_efficiency"] < 20:
            insights.append(("🔴 <b>Severe wind blockage.</b> Create breeze corridors.", "insight-box insight-box-bad"))
        elif mets["wind_efficiency"] < 40:
            insights.append(("⚠️ <b>Low wind penetration.</b> Space out buildings.", "insight-box insight-box-warn"))
        elif mets["wind_efficiency"] > 70:
            insights.append(("✅ <b>Excellent airflow.</b> Sea breeze penetrates well.", "insight-box insight-box-good"))

        if mets["cooling_score"] >= 70:
            insights.append(("🏆 <b>Top-tier cooling!</b> Excellent balance.", "insight-box insight-box-good"))
        elif mets["cooling_score"] < 30:
            insights.append(("🔴 <b>Poor cooling.</b> Need parks and water.", "insight-box insight-box-bad"))

        rows_g, cols_g = len(grid), len(grid[0])
        hot_zones = sum(1 for r in range(rows_g) for c in range(cols_g) if grid[r][c]["heat"] > 40)
        if hot_zones > 20:
            insights.append((f"🔥 <b>{hot_zones} heat-trap cells</b> (>40°C).", "insight-box insight-box-bad"))
        elif hot_zones > 0:
            insights.append((f"🌡️ <b>{hot_zones} warm cells</b> above 40°C.", "insight-box insight-box-warn"))

        for text, cls in insights:
            st.markdown(f'<div class="{cls}"><p>{text}</p></div>', unsafe_allow_html=True)

        st.markdown(
            '<p style="font-size:0.75rem; color:#475569; text-align:center; margin-top:12px;">'
            '💡 Place or modify a cell to activate the Decision Intelligence Engine</p>',
            unsafe_allow_html=True,
        )

    # ════════════════════════════════════════════════════════════════
    # STORY MODE — Narrative Impact Explanations
    # ════════════════════════════════════════════════════════════════
    if has_prev and st.session_state.last_edit_pos:
        st.markdown("---")
        st.markdown("#### 📖 Impact Story")
        stories = generate_story(
            grid, st.session_state.prev_grid, wind_field, prev_wind,
            mets, prev_mets, st.session_state.last_edit_pos,
        )
        for s in stories:
            box_cls = "insight-box-good" if "✅" in s or "❄️" in s or "positive" in s.lower() else (
                "insight-box-bad" if "⚠️" in s or "🔴" in s else "insight-box"
            )
            st.markdown(f'<div class="insight-box {box_cls}"><p style="font-size:0.82rem;">{s}</p></div>', unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════════════
    # IMPACT SUMMARY with Energy Savings
    # ════════════════════════════════════════════════════════════════
    if has_prev:
        st.markdown("---")
        st.markdown("#### 📊 Impact Summary")
        temp_chg = mets["avg_temp"] - prev_mets["avg_temp"]
        wind_chg = mets["wind_efficiency"] - prev_mets["wind_efficiency"]
        cool_chg = mets["cooling_score"] - prev_mets["cooling_score"]
        energy = estimate_energy_savings(mets, prev_mets)

        tc = "#ef4444" if temp_chg > 0.5 else ("#10b981" if temp_chg < -0.1 else "#94a3b8")
        wc = "#10b981" if wind_chg > 0 else ("#ef4444" if wind_chg < -1 else "#94a3b8")
        cc = "#10b981" if cool_chg > 0 else ("#ef4444" if cool_chg < -1 else "#94a3b8")
        ec = "#10b981" if energy and energy > 0 else ("#ef4444" if energy and energy < 0 else "#94a3b8")

        ta = "↑" if temp_chg > 0 else ("↓" if temp_chg < 0 else "→")
        wa = "↑" if wind_chg > 0 else ("↓" if wind_chg < 0 else "→")
        ca = "↑" if cool_chg > 0 else ("↓" if cool_chg < 0 else "→")
        ea = "↑" if energy and energy > 0 else ("↓" if energy and energy < 0 else "→")

        for label, val, color, arrow in [
            ("🌡️ Temperature Δ", f"{temp_chg:+.2f}°C", tc, ta),
            ("🌬️ Wind Flow Δ", f"{wind_chg:+.2f}%", wc, wa),
            ("❄️ Cooling Improvement", f"{cool_chg:+.1f}", cc, ca),
            ("⚡ Energy Savings", f"{energy:+.1f}%" if energy else "N/A", ec, ea),
        ]:
            st.markdown(
                f"""<div class="impact-metric" style="display:flex;justify-content:space-between;align-items:center;">
                <span class="label" style="font-size:0.78rem;">{label}</span>
                <span class="value" style="color:{color} !important;font-size:1.1rem;">{arrow} {val}</span>
                </div>""", unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════════════
    # MINI COMPARISON CHARTS
    # ════════════════════════════════════════════════════════════════
    if has_prev:
        st.markdown("---")
        st.markdown("#### 📈 Before vs After")
        st.plotly_chart(build_comparison_charts(mets, prev_mets), use_container_width=True, key="comp_charts")

    # ════════════════════════════════════════════════════════════════
    # FUTURE PROJECTION STORIES
    # ════════════════════════════════════════════════════════════════
    if future_mets is not None:
        st.markdown("---")
        st.markdown("#### ⏳ Future Projections")
        future_stories = generate_future_story(mets, future_mets, growth_level)
        for s in future_stories:
            box_cls = "insight-box-bad" if "🔴" in s or "Critical" in s else (
                "insight-box-warn" if "⚠️" in s else "insight-box"
            )
            st.markdown(f'<div class="insight-box {box_cls}"><p style="font-size:0.82rem;">{s}</p></div>', unsafe_allow_html=True)
        st.markdown(
            '<p style="font-size:0.7rem; color:#475569; text-align:center;">'
            'Projections based on simulated urban growth patterns</p>',
            unsafe_allow_html=True,
        )

    # ════════════════════════════════════════════════════════════════
    # AI OPTIMIZER RESULTS
    # ════════════════════════════════════════════════════════════════
    if opt_suggestions and opt_impact:
        st.markdown("---")
        st.markdown("#### 🧠 AI Cooling Strategy")
        st.markdown(
            '<p style="font-size:0.7rem; color:#6366f1; font-style:italic; text-align:center;">'
            'AI-generated optimal cooling strategy based on simulated urban conditions</p>',
            unsafe_allow_html=True,
        )
        # Impact summary cards
        oc1, oc2, oc3 = st.columns(3)
        oc1.metric("🌡️ Temp Saved", f"-{opt_impact['delta_temp']}°C")
        oc2.metric("🌬️ Wind Boost", f"+{opt_impact['delta_wind']}%")
        oc3.metric("💰 Cost", f"₹{opt_spent:.1f}L")

        # Suggested actions
        for s in opt_suggestions:
            prio_color = "#22c55e" if s["benefit_ratio"] > 0.1 else ("#eab308" if s["benefit_ratio"] > 0.03 else "#64748b")
            st.markdown(
                f"""<div class="impact-metric" style="display:flex;justify-content:space-between;align-items:center;">
                <span style="font-size:0.82rem;">{s['icon']} {s['description']}</span>
                <span style="color:{prio_color} !important;font-size:0.78rem;">-{s['temp_reduction']:.2f}°C · ₹{s['cost']:.1f}L</span>
                </div>""", unsafe_allow_html=True)

        # Optimizer stories
        opt_stories = generate_optimizer_story(opt_suggestions, opt_impact, opt_spent)
        for s in opt_stories:
            st.markdown(f'<div class="insight-box"><p style="font-size:0.82rem;">{s}</p></div>', unsafe_allow_html=True)

    # ── City Composition (always shown) ─────────────────────────────
    st.markdown("---")
    st.markdown("#### 📋 City Composition")
    rows_g, cols_g = len(grid), len(grid[0])
    total = rows_g * cols_g
    building_count = sum(1 for r in range(rows_g) for c in range(cols_g) if grid[r][c]["type"] == "building")
    veg_count = sum(1 for r in range(rows_g) for c in range(cols_g) if grid[r][c]["type"] == "vegetation")
    water_count = sum(1 for r in range(rows_g) for c in range(cols_g) if grid[r][c]["type"] == "water")
    st.markdown(f"""
    <div style="font-size:0.82rem; color:#94a3b8; line-height:1.8;">
        🏢 Buildings: <b style="color:#818cf8;">{building_count}</b> ({building_count/total*100:.0f}%)<br>
        🌳 Vegetation: <b style="color:#22c55e;">{veg_count}</b> ({veg_count/total*100:.0f}%)<br>
        💧 Water: <b style="color:#0ea5e9;">{water_count}</b> ({water_count/total*100:.0f}%)<br>
        ⬜ Empty: <b style="color:#64748b;">{total-building_count-veg_count-water_count}</b>
    </div>
    """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════
# JSON STATE EXPORT
# ════════════════════════════════════════════════════════════════════
st.markdown("---")
with st.expander("📦 JSON State — 3D Integration Ready"):
    export_state = {
        "grid": grid,
        "wind_field": wind_field.tolist(),
        "metrics": mets,
        "decision": report if report else None,
    }
    st.json(export_state)
    st.download_button(
        "⬇️ Download Simulation State",
        data=json.dumps(export_state, indent=2, default=str),
        file_name="breezepath_state.json",
        mime="application/json",
    )
