import base64
import io
import time
import numpy as np
import requests
from PIL import Image, ImageFilter, ImageOps
import streamlit as st
import trimesh
import plotly.graph_objects as go

st.set_page_config(page_title="Photo to STL | 3D Studio", page_icon="🧊", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
.stApp { background: radial-gradient(circle at 50% -10%, #0f362b 0%, #071612 42%, #030706 100%); color: #f1f5f9; font-family: 'Inter', sans-serif; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1180px; padding-top: 1.6rem; padding-bottom: 3rem; }
.hero-title { text-align: center; font-size: 2.6rem; font-weight: 800; color: #fff; margin-bottom: 0.25rem; }
.hero-title span { background: linear-gradient(90deg, #2dd4bf, #c6f34b); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.hero-sub { text-align: center; color: #94a3b8; font-size: 0.96rem; margin-bottom: 1.4rem; }
div[role="radiogroup"] { display: flex; justify-content: center; gap: 6px; background: rgba(10,22,19,0.88); border: 1px solid rgba(45,212,191,0.22); border-radius: 999px; padding: 5px; width: fit-content; margin: 0 auto 1.4rem auto; }
.studio-card { background: rgba(6,15,13,0.82); border: 1px solid rgba(45,212,191,0.2); border-radius: 20px; padding: 18px; margin-bottom: 1rem; }
[data-testid="stFileUploader"] { background: #020504; border: 1.5px dashed #2dd4bf; border-radius: 14px; padding: 16px; }
div.stButton > button { background: #c6f34b !important; color: #050a08 !important; border: none !important; border-radius: 999px !important; padding: 0.72rem 1.8rem !important; font-weight: 800 !important; width: 100%; }
div.stDownloadButton > button { background: rgba(198,243,75,0.12) !important; color: #c6f34b !important; border: 1px solid rgba(198,243,75,0.7) !important; border-radius: 999px !important; font-weight: 700 !important; width: 100%; }
.stat-pill { display: inline-block; background: rgba(45,212,191,0.1); border: 1px solid rgba(45,212,191,0.25); color: #a7f3d0; border-radius: 999px; padding: 4px 12px; font-size: 0.82rem; margin-right: 6px; margin-bottom: 6px; }
</style>
""", unsafe_allow_html=True)

def postprocess_mesh(mesh: trimesh.Trimesh, size_mm: float = 80.0, rot_ai: bool = False) -> trimesh.Trimesh:
    m = mesh.copy()
    try: m.update_faces(m.nondegenerate_faces())
    except Exception: pass
    try: m.update_faces(m.unique_faces())
    except Exception: pass
    m.remove_unreferenced_vertices()
    if rot_ai:
        m.apply_transform(trimesh.transformations.rotation_matrix(np.radians(90), [1, 0, 0]))
    md = float(np.max(m.extents))
    if md > 1e-5:
        m.apply_scale(size_mm / md)
    if len(m.vertices) > 0:
        b = m.bounds
        m.apply_translation([-(b[0][0]+b[1][0])/2.0, -(b[0][1]+b[1][1])/2.0, -b[0][2]])
    return m

def smart_bg_mask(rgb_img: Image.Image, tol: int = 38) -> np.ndarray:
    arr = np.asarray(rgb_img, dtype=np.float32)
    h, w, _ = arr.shape
    b = max(3, min(h, w) // 20)
    border = np.concatenate([arr[:b,:].reshape(-1,3), arr[-b:,:].reshape(-1,3), arr[:,:b].reshape(-1,3), arr[:,-b:].reshape(-1,3)], axis=0)
    mask = np.linalg.norm(arr - np.median(border, axis=0), axis=2) > tol
    mi = Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.MedianFilter(5))
    return np.asarray(mi) >= 128

def build_local_3d(raw_bytes, res=160, w_mm=80.0, h_mm=9.0, base_mm=1.5, invert=True, rem_bg=True, tol=38):
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")
    s = res / max(img.size)
    w, h = max(36, int(img.size[0] * s)), max(36, int(img.size[1] * s))
    ir = img.resize((w, h), Image.Resampling.LANCZOS)
    a = np.asarray(ir)[:, :, 3]
    mask = (a >= 128) if np.any(a < 240) else (smart_bg_mask(ir.convert("RGB"), tol) if rem_bg else np.ones((h, w), dtype=bool))
    if np.sum(mask) < 0.03 * w * h:
        mask = np.ones((h, w), dtype=bool)
    g = ImageOps.autocontrast(ir.convert("L"), cutoff=2).filter(ImageFilter.UnsharpMask(1.0, 110, 2)).filter(ImageFilter.GaussianBlur(0.7))
    lum = np.asarray(g, dtype=np.float32) / 255.0
    if invert: lum = 1.0 - lum
    lum = np.power(np.clip(lum, 0.0, 1.0), 0.75)
    z_top = base_mm + lum * h_mm
    X, Y = np.meshgrid(np.linspace(0, w_mm, w), np.linspace(w_mm * (h / w), 0, h))
    n = w * h
    verts = np.vstack([np.column_stack([X.ravel(), Y.ravel(), z_top.ravel()]), np.column_stack([X.ravel(), Y.ravel(), np.zeros(n, dtype=np.float32)])])
    idx = lambda r, c, b=False: (n if b else 0) + r * w + c
    act = mask[:-1, :-1] & mask[:-1, 1:] & mask[1:, :-1] & mask[1:, 1:]
    faces = []
    for r in range(h - 1):
        for c in range(w - 1):
            if not act[r, c]: continue
            t00, t01, t10, t11 = idx(r, c), idx(r, c+1), idx(r+1, c), idx(r+1, c+1)
            b00, b01, b10, b11 = idx(r, c, 1), idx(r, c+1, 1), idx(r+1, c, 1), idx(r+1, c+1, 1)
            faces += [[t00,t10,t01],[t01,t10,t11],[b00,b01,b10],[b01,b11,b10]]
            if r == 0 or not act[r-1,c]: faces += [[t00,t01,b00],[t01,b01,b00]]
            if r == h-2 or not act[r+1,c]: faces += [[t10,b10,t11],[t11,b10,b11]]
            if c == 0 or not act[r,c-1]: faces += [[t00,b00,t10],[t10,b00,b10]]
            if c == w-2 or not act[r,c+1]: faces += [[t01,t11,b01],[t11,b11,b01]]
    return postprocess_mesh(trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int64), process=True), w_mm, False)

def generate_with_meshy(api_key: str, raw_bytes: bytes, mime: str, topology: str = "triangle"):
    headers = {"Authorization": f"Bearer {api_key.strip()}"}
    b64 = base64.b64encode(raw_bytes).decode("utf-8")
    r = requests.post("https://api.meshy.ai/openapi/v1/image-to-3d", headers=headers, json={"image_url": f"data:{mime};base64,{b64}", "enable_pbr": False, "should_remesh": True, "topology": topology}, timeout=30)
    if r.status_code not in (200, 202):
        raise RuntimeError(f"Meshy API chyba ({r.status_code}): {r.text}")
    task_id = r.json().get("result")
    prog = st.progress(0, text="Odesláno na Meshy AI...")
    for _ in range(120):
        time.sleep(3)
        sr = requests.get(f"https://api.meshy.ai/openapi/v1/image-to-3d/{task_id}", headers=headers, timeout=20)
        if sr.status_code != 200: continue
        info = sr.json()
        status, pct = info.get("status", ""), int(info.get("progress", 0))
        prog.progress(min(100, pct), text=f"Meshy AI modeluje: {status} ({pct}%)")
        if status == "SUCCEEDED":
            glb_bytes = requests.get(info["model_urls"]["glb"], timeout=60).content
            prog.empty()
            return trimesh.load(io.BytesIO(glb_bytes), file_type="glb", force="mesh")
        if status in ("FAILED", "CANCELED"):
            raise RuntimeError(f"Generování selhalo: {status}")
    raise TimeoutError("Časový limit vypršel.")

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

st.markdown('<div class="hero-title">Co vytvoříte ve <span>3D</span>?</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Lokální HD 3D generátor (zdarma a hned) • nebo volitelné Meshy AI API</div>', unsafe_allow_html=True)

mode = st.radio("", ["💎 Lokální HD 3D (zdarma, vždy funguje)", "🤖 Meshy AI API (vyžaduje platný klíč)"], horizontal=True, label_visibility="collapsed")
left_col, right_col =
