import io
import os
import tempfile
import numpy as np
from PIL import Image, ImageFilter, ImageOps
import streamlit as st
import trimesh
import plotly.graph_objects as go

st.set_page_config(page_title="Photo to STL | Pro 3D Studio", page_icon="🧊", layout="wide", initial_sidebar_state="collapsed")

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
[data-testid="stFileUploader"] { background: #020504; border: 1.5px dashed #2dd4bf; border-radius: 14px; padding: 12px 10px; }
.slot-label { font-size: 0.8rem; font-weight: 600; color: #cbd5e1; margin-bottom: 4px; text-align: center; }
div.stButton > button { background: #c6f34b !important; color: #050a08 !important; border: none !important; border-radius: 999px !important; padding: 0.7rem 1.8rem !important; font-weight: 800 !important; width: 100%; }
div.stDownloadButton > button { background: rgba(198,243,75,0.12) !important; color: #c6f34b !important; border: 1px solid rgba(198,243,75,0.7) !important; border-radius: 999px !important; font-weight: 700 !important; width: 100%; }
.stat-pill { display: inline-block; background: rgba(45,212,191,0.1); border: 1px solid rgba(45,212,191,0.25); color: #a7f3d0; border-radius: 999px; padding: 4px 12px; font-size: 0.82rem; margin-right: 6px; margin-bottom: 6px; }
</style>
""", unsafe_allow_html=True)

def prepare_image_for_ai(raw_bytes: bytes) -> str:
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")
    if np.any(np.asarray(img)[:, :, 3] < 240):
        bbox = img.getbbox()
        if bbox: img = img.crop(bbox)
    size = max(img.size)
    cs = size + int(size * 0.16)
    sq = Image.new("RGBA", (cs, cs), (245, 245, 245, 255))
    sq.paste(img, ((cs - img.width) // 2, (cs - img.height) // 2), img)
    if cs > 1024: sq = sq.resize((1024, 1024), Image.Resampling.LANCZOS)
    rgb = ImageOps.autocontrast(sq.convert("RGB"), cutoff=1).filter(ImageFilter.UnsharpMask(radius=1.2, percent=120, threshold=3))
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    rgb.save(tmp.name)
    tmp.close()
    return tmp.name

def combine_multiview_preview(images: list[Image.Image]) -> Image.Image:
    t = 320
    canvas = Image.new("RGB", (t * len(images), t), (8, 16, 13))
    for i, im in enumerate(images):
        c = im.convert("RGB").copy()
        c.thumbnail((t - 12, t - 12), Image.Resampling.LANCZOS)
        canvas.paste(c, (i * t + (t - c.width) // 2, (t - c.height) // 2))
    return canvas

def smart_bg_mask(rgb_img: Image.Image, tol: int = 38) -> np.ndarray:
    arr = np.asarray(rgb_img, dtype=np.float32)
    h, w, _ = arr.shape
    b = max(3, min(h, w) // 20)
    border = np.concatenate([arr[:b,:].reshape(-1,3), arr[-b:,:].reshape(-1,3), arr[:,:b].reshape(-1,3), arr[:,-b:].reshape(-1,3)], axis=0)
    mask = np.linalg.norm(arr - np.median(border, axis=0), axis=2) > tol
    mi = Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.MedianFilter(5)).filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))
    return np.asarray(mi) >= 128

def postprocess_mesh(mesh: trimesh.Trimesh, size_mm: float = 80.0, rot_ai: bool = True) -> trimesh.Trimesh:
    m = mesh.copy()
    try: m.update_faces(m.nondegenerate_faces())
    except Exception: pass
    try: m.update_faces(m.unique_faces())
    except Exception: pass
    m.remove_unreferenced_vertices()
    if rot_ai: m.apply_transform(trimesh.transformations.rotation_matrix(np.radians(90), [1, 0, 0]))
    md = float(np.max(m.extents))
    if md > 1e-5: m.apply_scale(size_mm / md)
    if len(m.vertices) > 0:
        b = m.bounds
        m.apply_translation([-(b[0][0]+b[1][0])/2.0, -(b[0][1]+b[1][1])/2.0, -b[0][2]])
    return m

def build_hd_relief(raw_bytes, res=160, w_mm=80.0, h_mm=9.0, base_mm=1.5, invert=True, rem_bg=True, tol=38, gamma=0.75, smooth=0.7, sharp=110, bevel=True):
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")
    s = res / max(img.size)
    w, h = max(36, int(img.size[0] * s)), max(36, int(img.size[1] * s))
    ir = img.resize((w, h), Image.Resampling.LANCZOS)
    a = np.asarray(ir)[:, :, 3]
    mask = (a >= 128) if np.any(a < 240) else (smart_bg_mask(ir.convert("RGB"), tol) if rem_bg else np.ones((h, w), dtype=bool))
    if np.sum(mask) < 0.03 * w * h: mask = np.ones((h, w), dtype=bool)
    g = ImageOps.autocontrast(ir.convert("L"), cutoff=2)
    if sharp > 0: g = g.filter(ImageFilter.UnsharpMask(1.0, sharp, 2))
    if smooth > 0: g = g.filter(ImageFilter.GaussianBlur(smooth))
    lum = np.asarray(g, dtype=np.float32) / 255.0
    if invert: lum = 1.0 - lum
    lum = np.power(np.clip(lum, 0.0, 1.0), gamma)
    if bevel and rem_bg:
        ew = np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.6)), dtype=np.float32) / 255.0
        lum *= np.clip(ew * 1.15, 0.0, 1.0)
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
    mesh = postprocess_mesh(trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int64), process=True), w_mm, False)
    prv = np.asarray(ir).copy()
    prv[:, :, 3] = np.where(mask, 255, 25)
    return mesh, Image.fromarray(prv)

def extract_mesh_path(res):
    if isinstance(res, str) and res.lower().endswith((".obj", ".glb", ".gltf", ".stl", ".ply")): return res
    if isinstance(res, dict):
        for v in res.values():
            f = extract_mesh_path(v)
            if f: return f
    if isinstance(res, (list, tuple)):
        for i in res:
            f = extract_mesh_path(i)
            if f: return f
    return None

def call_hf_ai(space_id, img_path, rem_bg, fg_ratio, steps):
    from gradio_client import Client, handle_file
    cl = Client(space_id)
    if "InstantMesh" in space_id:
        cl.predict(handle_file(img_path), rem_bg, api_name="/preprocess")
        cl.predict(handle_file(img_path), steps, 42, api_name="/generate_mvs")
        res = cl.predict(api_name="/make3d")
    elif "TripoSR" in space_id:
        res = cl.predict(handle_file(img_path), rem_bg, fg_ratio, api_name="/generate")
    else:
        res = cl.predict(handle_file(img_path))
    p = extract_mesh_path(res)
    if not p: raise ValueError(f"{space_id} nevrátil 3D soubor.")
    return trimesh.load(p, force="mesh")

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
st.markdown('<div class="hero-sub">Profi 3D studio • Multi-View • chytré přepínání AI serverů • lokální HD generátor</div>', unsafe_allow_html=True)

engine = st.radio("", ["🤖 Auto (AI → lokální HD záloha)", "💎 Jen lokální HD 3D (vždy funguje)"], horizontal=True, label_visibility="collapsed")
left_col, right_col = st.columns([1.05, 1.35], gap="large")

with left_col:
    st.markdown('<div class="studio-card">', unsafe_allow_html=True)
    st.markdown("**Nahraj 1–4 pohledy na objekt** *(hlavní je přední)*")
    mv1, mv2 = st.columns(2, gap="small")
    with mv1:
        st.markdown('<div class="slot-label">📸 Zepředu (hlavní)</div>', unsafe_allow_html=True)
        img_front = st.file_uploader("Přední", type=["jpg","jpeg","png"], key="mv_front", label_visibility="collapsed")
    with mv2:
        st.markdown('<div class="slot-label">🔄 Zezadu (volitelné)</div>', unsafe_allow_html=True)
        img_back = st.file_uploader("Zadní", type=["jpg","jpeg","png"], key="mv_back", label_visibility="collapsed")
    mv3, mv4 = st.columns(2, gap="small")
    with mv3:
        st.markdown('<div class="slot-label">⬅️ Zleva (volitelné)</div>', unsafe_allow_html=True)
        img_left = st.file_uploader("Levý", type=["jpg","jpeg","png"], key="mv_left", label_visibility="collapsed")
    with mv4:
        st.markdown('<div class="slot-label">➡️ Zprava (volitelné)</div>', unsafe_allow_html=True)
        img_right = st.file_uploader("Pravý", type=["jpg","jpeg","png"], key="mv_right", label_visibility="collapsed")

    ups = [f for f in [img_front, img_back, img_left, img_right] if f is not None]
    if ups:
        st.image(combine_multiview_preview([Image.open(io.BytesIO(f.getvalue())) for f in ups]), caption=f"Nahrané pohledy ({len(ups)}/4)", use_container_width=True)

    c1, c2 = st.columns(2)
    with c1: target_mm = st.slider("Velikost modelu (mm)", 30, 200, 80, 5)
    with c2: detail_res = st.selectbox("Detailnost sítě", [120, 160, 200, 240], index=1, format_func=lambda x: f"{x} px")

    with st.expander("⚙️ Pokročilé nastavení AI a reliéfu"):
        custom_space = st.text_input("Vlastní Hugging Face Space (volitelné)", value="")
        remove_bg = st.checkbox("Odstranit pozadí", value=True)
        bg_tol = st.slider("Citlivost ořezu pozadí", 10, 110, 38, 2)
        height_mm = st.slider("Výška reliéfu (mm)", 2.0, 22.0, 9.0, 0.5)
        base_mm = st.slider("Podstava (mm)", 0.5, 5.0, 1.5, 0.5)
        gamma = st.slider("Hloubka / gamma", 0.4, 1.5, 0.75, 0.05)
        smooth_radius = st.slider("Vyhlazení povrchu", 0.0, 2.0, 0.7, 0.1)
        sharpen_amount = st.slider("Doostření detailů", 0, 200, 110, 10)
        bevel_edges = st.checkbox("Měkké zkosení hran (Bevel)", value=True)
        invert_rel = st.checkbox("Invertovat (pro tmavý objekt)", value=True)
        fg_ratio = st.slider("Vyplnění záběru (AI)", 0.55, 0.95, 0.85, 0.05)
        mvs_steps = st.slider("Kroky generování (InstantMesh)", 30, 75, 50, 5)
        export_name = st.text_input("Název exportovaného souboru", value="muj_3d_model")

    generate = st.button("Generovat 3D model →", disabled=(img_front is None))
    st.markdown("</div>", unsafe_allow_html=True)

with right_col:
    st.markdown('<div class="studio-card">', unsafe_allow_html=True)
    view_style = st.selectbox("Styl 3D náhledu", ["Limetkový neon", "Hlína (Clay)", "Tyrkysový kov", "Drátěný (Wireframe)"], label_visibility="collapsed")

    if generate and img_front is not None:
        raw = img_front.getvalue()
        mesh, used_engine, mask_preview = None, "", None
        if engine.startswith("🤖"):
            img_path = prepare_image_for_ai(raw)
            spaces = ([custom_space.strip()] if custom_space.strip() else []) + ["TencentARC/InstantMesh", "stabilityai/TripoSR"]
            try:
                for sp in spaces:
                    try:
                        with st.spinner(f"Zkouším AI server {sp}..."):
                            mesh = postprocess_mesh(call_hf_ai(sp, img_path, remove_bg, float(fg_ratio), int(mvs_steps)), float(target_mm), True)
                            used_engine = f"AI ({sp.split('/')[-1]})"
                            break
                    except Exception: continue
            finally:
                if os.path.exists(img_path): os.remove(img_path)
            if mesh is None:
                st.warning("Veřejné AI servery teď neodpovídají. Automaticky jsem vygeneroval **lokální HD 3D model**.")
                with st.spinner("Vytvářím lokální HD 3D model..."):
                    mesh, mask_preview = build_hd_relief(raw, int(detail_res), float(target_mm), float(height_mm), float(base_mm), invert_rel, remove_bg, int(bg_tol), float(gamma), float(smooth_radius), int(sharpen_amount), bevel_edges)
                    used_engine = "Lokální HD záloha"
        else:
            with st.spinner("Vytvářím lokální HD 3D model..."):
                mesh, mask_preview = build_hd_relief(raw, int(detail_res), float(target_mm), float(height_mm), float(base_mm), invert_rel, remove_bg, int(bg_tol), float(gamma), float(smooth_radius), int(sharpen_amount), bevel_edges)
                used_engine = "Lokální HD reliéf"
        if mesh is not None:
            st.session_state.update({"last_mesh": mesh, "last_engine": used_engine, "last_name": export_name, "last_mask": mask_preview})

    if "last_mesh" in st.session_state:
        m = st.session_state["last_mesh"]
        e = m.extents
        st.markdown(f'<span class="stat-pill">✅ {st.session_state.get("last_engine","Hotovo")}</span><span class="stat-pill">📐 {e[0]:.1f} × {e[1]:.1f} × {e[2]:.1f} mm</span><span class="stat-pill">🔺 {len(m.faces):,} trojúhelníků</span>', unsafe_allow_html=True)
        st.plotly_chart(render_3d(m, view_style), use_container_width=True)
        if st.session_state.get("last_mask") is not None:
            with st.expander("Zobrazit náhled ořezu pozadí"): st.image(st.session_state["last_mask"], use_container_width=True)
        sb, ob, gb = io.BytesIO(), io.BytesIO(), io.BytesIO()
        m.export(sb, file_type="stl"); m.export(ob, file_type="obj"); m.export(gb, file_type="glb")
        fn = st.session_state.get("last_name", "muj_3d_model")
        d1, d2, d3 = st.columns(3)
        with d1: st.download_button("⬇️ .STL", sb.getvalue(), f"{fn}.stl", "application/octet-stream")
        with d2: st.download_button("⬇️ .OBJ", ob.getvalue(), f"{fn}.obj", "text/plain")
        with d3: st.download_button("⬇️ .GLB", gb.getvalue(), f"{fn}.glb", "model/gltf-binary")
    else:
        st.markdown('<div style="text-align:center;color:#94a3b8;padding:140px 20px;"><div style="font-size:3rem;margin-bottom:12px;">🧊</div>Nahraj vlevo fotku objektu a klikni na <b>Generovat 3D model →</b>.<br>Výsledek bude rovnou vycentrovaný, opravený a připravený ke stažení jako STL, OBJ nebo GLB.</div>', unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
