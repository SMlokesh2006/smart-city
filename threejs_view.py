"""
BreezePath AI — Three.js 3D City Visualization
Generates HTML/JS that renders the simulation grid as an interactive 3D scene.
Uses st.components.v1.html() for embedding — no external API needed.
"""

import json
import numpy as np


def render_3d_city(grid, wind_field, height=650):
    """
    Return an HTML string with embedded Three.js scene.
    The scene renders buildings, vegetation, water, wind particles,
    and heat-based coloring — all from the simulation state.
    """
    rows = len(grid)
    cols = len(grid[0])

    # Flatten grid to JSON-safe format
    cells = []
    for r in range(rows):
        for c in range(cols):
            cell = grid[r][c]
            cells.append({
                "r": r, "c": c,
                "type": cell["type"],
                "height": cell["height"],
                "heat": round(cell["heat"], 2),
                "wind": round(float(wind_field[r, c]), 3),
            })

    state_json = json.dumps(cells)

    html = f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  html, body {{ margin:0; padding:0; overflow:hidden; background:#080b1a; width:100%; height:{height}px; }}
  canvas {{ display:block; width:100%; height:100%; }}
  #info {{
    position:absolute; top:10px; left:14px; color:#94a3b8;
    font:500 12px/1.4 Inter,system-ui,sans-serif; pointer-events:none;
    background:rgba(8,11,26,0.75); padding:8px 14px; border-radius:10px;
    border:1px solid rgba(99,102,241,0.15); backdrop-filter:blur(8px);
  }}
  #info b {{ color:#e0e7ff; }}
  #legend {{
    position:absolute; bottom:12px; left:14px; color:#64748b;
    font:400 11px/1.5 Inter,system-ui,sans-serif; pointer-events:none;
    background:rgba(8,11,26,0.7); padding:6px 12px; border-radius:8px;
    border:1px solid rgba(99,102,241,0.1);
  }}
  #legend span {{ margin-right:12px; }}
  #tooltip {{
    position:absolute; display:none; color:#e0e7ff; pointer-events:none;
    font:500 11px/1.3 Inter,system-ui,sans-serif;
    background:rgba(15,23,42,0.92); padding:8px 12px; border-radius:8px;
    border:1px solid rgba(99,102,241,0.25); backdrop-filter:blur(10px);
    max-width:180px;
  }}
</style>
</head>
<body>
<div id="info">
  <b>🏙️ BreezePath AI — 3D City</b><br>
  Drag to orbit · Scroll to zoom · Hover for details
</div>
<div id="legend">
  <span>🏢 Building</span><span>🌳 Vegetation</span><span>💧 Water</span><span>🌬️ Wind</span>
</div>
<div id="tooltip"></div>

<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script>
// ── DATA ──────────────────────────────────────────────────────────
const cells = {state_json};
const ROWS = {rows}, COLS = {cols};
const CELL_SIZE = 1.0;
const GRID_W = COLS * CELL_SIZE, GRID_H = ROWS * CELL_SIZE;

// ── SCENE SETUP ───────────────────────────────────────────────────
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x080b1a);
scene.fog = new THREE.FogExp2(0x080b1a, 0.018);

const W = document.documentElement.clientWidth || 800;
const H = {height};
const camera = new THREE.PerspectiveCamera(50, W/H, 0.1, 200);
camera.position.set(GRID_W*0.8, GRID_H*0.7, GRID_W*0.9);
camera.lookAt(GRID_W/2, 0, GRID_H/2);

const renderer = new THREE.WebGLRenderer({{ antialias:true, alpha:false }});
renderer.setSize(W, H);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.1;
document.body.appendChild(renderer.domElement);

// ── LIGHTS ────────────────────────────────────────────────────────
const ambient = new THREE.AmbientLight(0x4a5568, 0.6);
scene.add(ambient);

const sun = new THREE.DirectionalLight(0xfff4e6, 1.2);
sun.position.set(GRID_W*0.6, GRID_H*1.5, -GRID_H*0.3);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
sun.shadow.camera.left = -GRID_W;
sun.shadow.camera.right = GRID_W;
sun.shadow.camera.top = GRID_H;
sun.shadow.camera.bottom = -GRID_H;
scene.add(sun);

const rim = new THREE.DirectionalLight(0x6366f1, 0.3);
rim.position.set(-GRID_W, GRID_H*0.5, GRID_H);
scene.add(rim);

// ── ORBIT CONTROLS (inline) ──────────────────────────────────────
let isDragging = false, prevMouse = {{x:0,y:0}};
const target = new THREE.Vector3(GRID_W/2, 1, GRID_H/2);
const dist = camera.position.distanceTo(target);
let spherical = {{
  r: dist, 
  theta: Math.atan2(camera.position.x - target.x, camera.position.z - target.z), 
  phi: Math.acos((camera.position.y - target.y) / dist)
}};

function updateCamera() {{
  camera.position.x = target.x + spherical.r * Math.sin(spherical.phi) * Math.sin(spherical.theta);
  camera.position.y = target.y + spherical.r * Math.cos(spherical.phi);
  camera.position.z = target.z + spherical.r * Math.sin(spherical.phi) * Math.cos(spherical.theta);
  camera.lookAt(target);
}}

renderer.domElement.addEventListener('mousedown', e => {{ isDragging=true; prevMouse={{x:e.clientX,y:e.clientY}}; }});
renderer.domElement.addEventListener('mouseup', () => isDragging=false);
renderer.domElement.addEventListener('mouseleave', () => isDragging=false);
renderer.domElement.addEventListener('mousemove', e => {{
  if (!isDragging) return;
  const dx = (e.clientX-prevMouse.x)*0.005, dy = (e.clientY-prevMouse.y)*0.005;
  spherical.theta -= dx;
  spherical.phi = Math.max(0.2, Math.min(Math.PI*0.45, spherical.phi + dy));
  prevMouse = {{x:e.clientX, y:e.clientY}};
  updateCamera();
}});
renderer.domElement.addEventListener('wheel', e => {{
  e.preventDefault();
  spherical.r = Math.max(5, Math.min(100, spherical.r + e.deltaY*0.03));
  updateCamera();
}}, {{passive:false}});
updateCamera();

// ── HEAT → COLOR ──────────────────────────────────────────────────
function heatColor(temp) {{
  // 20°C=cool blue → 30°C=green → 38°C=yellow → 44°C=red
  const t = Math.max(0, Math.min(1, (temp - 20) / 24));
  let r, g, b;
  if (t < 0.33) {{
    const s = t / 0.33;
    r = 0.05; g = 0.37 + s*0.4; b = 0.43 - s*0.2;
  }} else if (t < 0.66) {{
    const s = (t - 0.33) / 0.33;
    r = s*0.95; g = 0.77 - s*0.1; b = 0.23 - s*0.18;
  }} else {{
    const s = (t - 0.66) / 0.34;
    r = 0.95; g = 0.67 - s*0.55; b = 0.05;
  }}
  return new THREE.Color(r, g, b);
}}

// ── GROUND PLANE ──────────────────────────────────────────────────
const groundGeo = new THREE.PlaneGeometry(GRID_W + 4, GRID_H + 4);
const groundMat = new THREE.MeshStandardMaterial({{ color:0x0f172a, roughness:0.95 }});
const ground = new THREE.Mesh(groundGeo, groundMat);
ground.rotation.x = -Math.PI/2;
ground.position.set(GRID_W/2 - 0.5, -0.02, GRID_H/2 - 0.5);
ground.receiveShadow = true;
scene.add(ground);

// ── GRID LINES ────────────────────────────────────────────────────
const gridHelper = new THREE.GridHelper(Math.max(GRID_W, GRID_H), Math.max(ROWS, COLS), 0x1e293b, 0x1e293b);
gridHelper.position.set(GRID_W/2 - 0.5, 0.01, GRID_H/2 - 0.5);
scene.add(gridHelper);

// ── BUILD CITY ────────────────────────────────────────────────────
const meshes = [];
const raycaster = new THREE.Raycaster();
const mouse = new THREE.Vector2();

cells.forEach(cell => {{
  const x = cell.c * CELL_SIZE;
  const z = cell.r * CELL_SIZE;

  if (cell.type === 'building') {{
    const h = Math.max(0.3, cell.height * 0.8);
    const geo = new THREE.BoxGeometry(CELL_SIZE*0.82, h, CELL_SIZE*0.82);
    const mat = new THREE.MeshStandardMaterial({{
      color: heatColor(cell.heat),
      roughness: 0.4,
      metalness: 0.15,
    }});
    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.set(x, h/2, z);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    mesh.userData = cell;
    scene.add(mesh);
    meshes.push(mesh);

    // Window dots
    if (cell.height >= 2) {{
      const winGeo = new THREE.PlaneGeometry(0.06, 0.08);
      const winMat = new THREE.MeshBasicMaterial({{ color:0xfef3c7, transparent:true, opacity:0.7 }});
      for (let floor = 0; floor < Math.min(cell.height, 5); floor++) {{
        for (let w = 0; w < 2; w++) {{
          const win = new THREE.Mesh(winGeo, winMat);
          const wy = 0.15 + floor * (h / cell.height);
          win.position.set(x + (w === 0 ? -0.22 : 0.22), wy, z + CELL_SIZE*0.42);
          scene.add(win);
        }}
      }}
    }}

  }} else if (cell.type === 'vegetation') {{
    // Trunk
    const trunkGeo = new THREE.CylinderGeometry(0.04, 0.06, 0.35, 6);
    const trunkMat = new THREE.MeshStandardMaterial({{ color:0x78350f, roughness:0.9 }});
    const trunk = new THREE.Mesh(trunkGeo, trunkMat);
    trunk.position.set(x, 0.175, z);
    trunk.castShadow = true;
    scene.add(trunk);

    // Canopy
    const canopyGeo = new THREE.SphereGeometry(0.32, 8, 6);
    const greenShade = new THREE.Color().lerpColors(new THREE.Color(0x15803d), new THREE.Color(0x22c55e), Math.random());
    const canopyMat = new THREE.MeshStandardMaterial({{ color:greenShade, roughness:0.85 }});
    const canopy = new THREE.Mesh(canopyGeo, canopyMat);
    canopy.position.set(x, 0.5, z);
    canopy.castShadow = true;
    canopy.userData = cell;
    scene.add(canopy);
    meshes.push(canopy);

  }} else if (cell.type === 'water') {{
    const waterGeo = new THREE.PlaneGeometry(CELL_SIZE*0.92, CELL_SIZE*0.92);
    const waterMat = new THREE.MeshStandardMaterial({{
      color:0x0ea5e9, roughness:0.1, metalness:0.6, transparent:true, opacity:0.8,
    }});
    const water = new THREE.Mesh(waterGeo, waterMat);
    water.rotation.x = -Math.PI/2;
    water.position.set(x, 0.03, z);
    water.userData = cell;
    scene.add(water);
    meshes.push(water);

  }} else {{
    // Empty — subtle tile
    const tileGeo = new THREE.PlaneGeometry(CELL_SIZE*0.9, CELL_SIZE*0.9);
    const tileMat = new THREE.MeshStandardMaterial({{ color:0x1e293b, roughness:0.95 }});
    const tile = new THREE.Mesh(tileGeo, tileMat);
    tile.rotation.x = -Math.PI/2;
    tile.position.set(x, 0.01, z);
    tile.userData = cell;
    scene.add(tile);
    meshes.push(tile);
  }}
}});

// ── WIND PARTICLES ────────────────────────────────────────────────
const WIND_COUNT = 300;
const windGeo = new THREE.BufferGeometry();
const windPositions = new Float32Array(WIND_COUNT * 3);
const windSpeeds = new Float32Array(WIND_COUNT);
const windColors = new Float32Array(WIND_COUNT * 3);

for (let i = 0; i < WIND_COUNT; i++) {{
  windPositions[i*3]   = Math.random() * GRID_W - 0.5;
  windPositions[i*3+1] = 0.3 + Math.random() * 3;
  windPositions[i*3+2] = Math.random() * GRID_H - 0.5;
  windSpeeds[i] = 0.02 + Math.random() * 0.04;
  // Cyan-ish wind color
  windColors[i*3]   = 0.38;
  windColors[i*3+1] = 0.74 + Math.random()*0.15;
  windColors[i*3+2] = 0.88;
}}
windGeo.setAttribute('position', new THREE.BufferAttribute(windPositions, 3));
windGeo.setAttribute('color', new THREE.BufferAttribute(windColors, 3));
const windMat = new THREE.PointsMaterial({{
  size: 0.08, transparent: true, opacity: 0.55,
  vertexColors: true, blending: THREE.AdditiveBlending, depthWrite: false,
}});
const windParticles = new THREE.Points(windGeo, windMat);
scene.add(windParticles);

// ── TOOLTIP ───────────────────────────────────────────────────────
const tooltip = document.getElementById('tooltip');
renderer.domElement.addEventListener('mousemove', e => {{
  if (isDragging) {{ tooltip.style.display='none'; return; }}
  mouse.x = (e.clientX / W) * 2 - 1;
  mouse.y = -(e.clientY / H) * 2 + 1;
  raycaster.setFromCamera(mouse, camera);
  const hits = raycaster.intersectObjects(meshes);
  if (hits.length > 0 && hits[0].object.userData.type) {{
    const d = hits[0].object.userData;
    const icons = {{building:'🏢',vegetation:'🌳',water:'💧',empty:'⬜'}};
    tooltip.innerHTML = `<b>${{icons[d.type]||''}} ${{d.type.charAt(0).toUpperCase()+d.type.slice(1)}}</b><br>`
      + `📍 (${{d.r}}, ${{d.c}})<br>`
      + `📐 Height: ${{d.height}}<br>`
      + `🌡️ ${{d.heat.toFixed(1)}}°C<br>`
      + `💨 Wind: ${{d.wind.toFixed(2)}}`;
    tooltip.style.display = 'block';
    tooltip.style.left = (e.clientX + 14) + 'px';
    tooltip.style.top = (e.clientY + 14) + 'px';
  }} else {{
    tooltip.style.display = 'none';
  }}
}});

// ── ANIMATION LOOP ────────────────────────────────────────────────
let clock = 0;
function animate() {{
  requestAnimationFrame(animate);
  clock += 0.016;

  // Animate wind particles (left → right)
  const pos = windParticles.geometry.attributes.position.array;
  for (let i = 0; i < WIND_COUNT; i++) {{
    pos[i*3] += windSpeeds[i];
    // Slight wave
    pos[i*3+1] += Math.sin(clock*2 + i*0.1) * 0.002;
    if (pos[i*3] > GRID_W + 1) {{
      pos[i*3] = -1;
      pos[i*3+1] = 0.3 + Math.random() * 3;
      pos[i*3+2] = Math.random() * GRID_H - 0.5;
    }}
  }}
  windParticles.geometry.attributes.position.needsUpdate = true;

  // Gentle water shimmer
  const t = clock * 0.4;
  scene.children.forEach(child => {{
    if (child.userData && child.userData.type === 'water') {{
      child.position.y = 0.03 + Math.sin(t + child.position.x + child.position.z) * 0.008;
    }}
  }});

  renderer.render(scene, camera);
}}
animate();

// ── RESIZE ────────────────────────────────────────────────────────
window.addEventListener('resize', () => {{
  const nw = document.documentElement.clientWidth || 800;
  camera.aspect = nw / H;
  camera.updateProjectionMatrix();
  renderer.setSize(nw, H);
}});
</script>
</body>
</html>
"""
    return html
