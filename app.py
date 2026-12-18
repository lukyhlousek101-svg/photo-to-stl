import base64
import io
import time
import numpy as np
import requests
import streamlit as st
import trimesh
import plotly.graph_objects as go

st.set_page_config(page_title="Meshy AI Studio | Photo to STL", page_icon="🧊", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
.stApp { background: radial-gradient(circle at 50% -10%, #0f362b 0%, #071612 42%, #030706 100%); color: #f1f5f9; font-family: 'Inter', sans-serif; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1180px; padding-top: 1.6rem; padding-bottom: 3rem; }
.hero-title { text-align: center; font-size: 2.6rem; font-weight: 800; color: #fff; margin-bottom: 0.25rem; }
.hero-title span { background: linear-gradient(90deg, #2dd4bf, #c6f34b); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.hero-sub { text-align: center; color: #94a3b8; font-size: 0.96rem; margin-bottom: 1.4rem; }
.studio-card { background: rgba(6,15,13,0.82); border: 1px solid rgba(45,212,191,0.2); border-radius: 20px; padding: 18px; margin-bottom: 1rem; }
[data-testid="stFileUploader"] { background: #020504; border: 1.5px dashed #2dd4bf; border-radius: 14px; padding: 16px; }
div.stButton > button { background: #c6f34b !important; color: #050a08 !important; border: none !important; border-radius: 999px !important; padding: 0.72rem 1.8rem !important; font-weight: 800 !important; width: 100%; }
div.stDownloadButton > button { background: rgba(198,243,75,0.12) !important; color: #c6f34b !important; border: 1px solid rgba(198,243,75,0.7) !important; border-radius: 999px !important; font-weight: 700 !important; width: 100%; }
.stat-pill { display: inline-block; background: rgba(45,212,191,0.1); border: 1px solid rgba(45,212,191,0.25); color: #a7f3d0; border-radius: 999px; padding: 4px 12px; font-size: 0.82rem; margin-right: 6px; margin-bottom: 6px; }
</style>
""", unsafe_allow_html=True)

def postprocess_mesh(mesh: trimesh.Trimesh, size_mm: float = 80.0) -> trimesh.Trimesh:
    m = mesh.copy()
    try: m.update_faces(m.nondegenerate_faces())
    except Exception: pass
    try: m.update_faces(m.unique_faces())
    except Exception: pass
    m.remove_unreferenced_vertices()
    m.apply_transform(trimesh.transformations.rotation_matrix(np.radians(90), [1, 0, 0]))
    md = float(np.max(m.extents))
    if md > 1e-5: m.apply_scale(size_mm / md)
    if len(m.vertices) > 0:
        b = m.bounds
        m.apply_translation([-(b[0][0]+b[1][0])/2.0, -(b[0][1]+b[1][1])/2.0, -b[0][2]])
    return m

def render_3d(mesh, style="Limetkový neon"):
    v, f = mesh.vertices, mesh.faces
    cmap = {"Limetkový neon": "#c6f34b", "Hlína (Clay)": "#cbd5e1", "Tyrkysový kov": "#2dd4bf"}
    wire = style == "Drátěný (Wireframe)"
    data = [go.Mesh3d(x=v[:,0], y=v[:,1], z=v[:,2], i=f[:,0], j=f[:,1], k=f[:,2], color=cmap.get(style,"#c6f34b"), opacity=0.22 if wire else 0.98, lighting=dict(ambient=0.45, diffuse=0.88, roughness=0.28, specular=0.45))]
    if wire:
        xe, ye, ze = [], [], []
        for tri in f[::max(1, len(f)//2000)]:
            p = v[tri]
            xe += [p[0,0],p[1,0],p[2,0],p[0,0],None]; ye += [p[0,1],p[1,1],p[2,1],p[0,1],None]; ze += [p[0,2],p[1,2],p[2,2],p[0,2],None]
        data.append(go.Scatter3d(x=xe, y=ye, z=ze, mode="lines", line=dict(color="#c6f34b", width=1), hoverinfo="none"))
    fig = go.Figure(data=data)
    fig.update_layout(scene=dict(aspectmode="data", xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False), bgcolor="rgba(0,0,0,0)"), paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=0,r=0,t=0,b=0), height=500, showlegend=False)
    return fig

def generate_with_meshy(api_key: str, raw_bytes: bytes, mime: str, topology: str = "triangle"):
    headers = {"Authorization": f"Bearer {api_key.strip()}"}
    b64 = base64.b64encode(raw_bytes).decode("utf-8")
    data_uri = f"data:{mime};base64,{b64}"

    payload = {
        "image_url": data_uri,
        "enable_pbr": False,
        "should_remesh": True,
        "topology": topology,
    }
    r = requests.post("https://api.meshy.ai/openapi/v1/image-to-3d", headers=headers, json=payload, timeout=30)
    if r.status_code not in (200, 202):
        raise RuntimeError(f"Meshy API chyba ({r.status_code}): {r.text}")
    task_id = r.json().get("result")
    if not task_id:
        raise RuntimeError(f"Meshy API nevrátilo task_id: {r.text}")

    status_url = f"https://api.meshy.ai/openapi/v1/image-to-3d/{task_id}"
    prog = st.progress(0, text="Odesláno na Meshy AI, čekám na zpracování...")
    for _ in range(120):
        time.sleep(3)
        sr = requests.get(status_url, headers=headers, timeout=20)
        if sr.status_code != 200:
            continue
        info = sr.json()
        status = info.get("status", "")
        pct = int(info.get("progress", 0))
        prog.progress(min(100, pct), text=f"Meshy AI modeluje: {status} ({pct}%)")
        if status == "SUCCEEDED":
            glb_url = info.get("model_urls", {}).get("glb")
            if not glb_url:
                raise RuntimeError("Model hotový, ale chybí odkaz ke stažení GLB.")
            glb_bytes = requests.get(glb_url, timeout=60).content
            prog.empty()
            return trimesh.load(io.BytesIO(glb_bytes), file_type="glb", force="mesh")
        if status in ("FAILED", "CANCELED"):
            raise RuntimeError(f"Generování selhalo: {info.get('task_error', {}).get('message', status)}")
    raise TimeoutError("Časový limit pro generování vypršel.")

st.markdown('<div class="hero-title">Co vytvoříte ve <span>3D</span>?</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Profi 3D studio napojené přímo na Meshy AI API • přesné modely • export STL / OBJ / GLB</div>', unsafe_allow_html=True)

left_col, right_col = st.columns([1.0, 1.4], gap="large")

with left_col:
    st.markdown('<div class="studio-card">', unsafe_allow_html=True)
    api_key = st.text_input("🔑 Meshy AI API klíč (začíná na msy_)", type="password", placeholder="msy_...")
    uploaded = st.file_uploader("Nahraj fotku objektu (JPG / PNG)", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        st.image(uploaded.getvalue(), caption="Nahraná fotka", use_container_width=True)
    c1, c2 = st.columns(2)
    with c1: target_mm = st.slider("Velikost modelu (mm)", 30, 200, 80, 5)
    with c2: topology = st.selectbox("Síť (Topology)", ["triangle", "quad"])
    export_name = st.text_input("Název souboru", value="meshy_model")
    generate = st.button("Generovat přes Meshy AI →", disabled=(uploaded is None or not api_key.strip()))
    st.markdown("</div>", unsafe_allow_html=True)

with right_col:
    st.markdown('<div class="studio-card">', unsafe_allow_html=True)
    view_style = st.selectbox("Styl 3D náhledu", ["Limetkový neon", "Hlína (Clay)", "Tyrkysový kov", "Drátěný (Wireframe)"], label_visibility="collapsed")

    if generate and uploaded is not None and api_key.strip():
        try:
            mime = "image/png" if uploaded.name.lower().endswith(".png") else "image/jpeg"
            raw_mesh = generate_with_meshy(api_key, uploaded.getvalue(), mime, topology)
            mesh = postprocess_mesh(raw_mesh, float(target_mm))
            st.session_state.update({"last_mesh": mesh, "last_name": export_name})
        except Exception as e:
            st.error(str(e))

    if "last_mesh" in st.session_state:
        m = st.session_state["last_mesh"]
        e = m.extents
        st.markdown(f'<span class="stat-pill">✅ Meshy AI</span><span class="stat-pill">📐 {e[0]:.1f} × {e[1]:.1f} × {e[2]:.1f} mm</span><span class="stat-pill">🔺 {len(m.faces):,} trojúhelníků</span>', unsafe_allow_html=True)
        st.plotly_chart(render_3d(m, view_style), use_container_width=True)
        sb, ob, gb = io.BytesIO(), io.BytesIO(), io.BytesIO()
        m.export(sb, file_type="stl"); m.export(ob, file_type="obj"); m.export(gb, file_type="glb")
        fn = st.session_state.get("last_name", "meshy_model")
        d1, d2, d3 = st.columns(3)
        with d1: st.download_button("⬇️ .STL", sb.getvalue(), f"{fn}.stl", "application/octet-stream")
        with d2: st.download_button("⬇️ .OBJ", ob.getvalue(), f"{fn}.obj", "text/plain")
        with d3: st.download_button("⬇️ .GLB", gb.getvalue(), f"{fn}.glb", "model/gltf-binary")
    else:
        st.markdown('<div style="text-align:center;color:#94a3b8;padding:140px 20px;"><div style="font-size:3rem;margin-bottom:12px;">🧊</div>Zadej vlevo svůj <b>Meshy AI API klíč</b>, nahraj fotku a klikni na <b>Generovat přes Meshy AI →</b>.<br>Výsledek bude plnohodnotný 3D model ze všech stran, srovnaný na podložku v mm.</div>', unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
