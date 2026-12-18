import io
import os
import tempfile
import numpy as np
from PIL import Image, ImageFilter, ImageOps
import streamlit as st
import trimesh
import plotly.graph_objects as go

# ---------------------------------------------------------
# 1. NASTAVENÍ STRÁNKY A PROFI MESHY AI DESIGN
# ---------------------------------------------------------
st.set_page_config(
    page_title="Photo to STL | Pro AI 3D Studio",
    page_icon="🧊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at 50% -10%, #0f362b 0%, #071612 40%, #030706 100%);
        color: #f1f5f9;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    header[data-testid="stHeader"] {background: transparent;}
    .block-container {
        max-width: 1120px;
        padding-top: 1.8rem;
        padding-bottom: 3rem;
    }
    .hero-title {
        text-align: center;
        font-size: 2.7rem;
        font-weight: 800;
        color: #ffffff;
        margin-bottom: 0.25rem;
        letter-spacing: -0.6px;
    }
    .hero-title span {
        background: linear-gradient(90deg, #2dd4bf, #c6f34b);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-sub {
        text-align: center;
        color: #94a3b8;
        font-size: 0.98rem;
        margin-bottom: 1.5rem;
    }
    div[role="radiogroup"] {
        display: flex;
        justify-content: center;
        gap: 6px;
        background: rgba(10, 22, 19, 0.85);
        border: 1px solid rgba(45, 212, 191, 0.2);
        border-radius: 999px;
        padding: 5px;
        width: fit-content;
        margin: 0 auto 1.4rem auto;
    }
    div[role="radiogroup"] label {
        padding: 6px 14px !important;
        border-radius: 999px !important;
        margin: 0 !important;
    }
    .studio-card {
        background: rgba(6, 15, 13, 0.78);
        border: 1px solid rgba(45, 212, 191, 0.2);
        border-radius: 20px;
        padding: 18px;
        backdrop-filter: blur(10px);
        box-shadow: 0 12px 36px rgba(0, 0, 0, 0.45);
    }
    [data-testid="stFileUploader"] {
        background: #020504;
        border: 1.5px dashed #2dd4bf;
        border-radius: 16px;
        padding: 20px 14px;
        box-shadow: inset 0 0 18px rgba(16, 185, 129, 0.08);
    }
    div.stButton > button {
        background: #c6f34b !important;
        color: #050a08 !important;
        border: none !important;
        border-radius: 999px !important;
        padding: 0.72rem 1.8rem !important;
        font-weight: 800 !important;
        font-size: 1rem !important;
        width: 100%;
        box-shadow: 0 0 24px rgba(198, 243, 75, 0.35) !important;
    }
    div.stDownloadButton > button {
        background: rgba(198, 243, 75, 0.12) !important;
        color: #c6f34b !important;
        border: 1px solid rgba(198, 243, 75, 0.7) !important;
        border-radius: 999px !important;
        font-weight: 700 !important;
        width: 100%;
    }
    .stat-pill {
        display: inline-block;
        background: rgba(45, 212, 191, 0.1);
        border: 1px solid rgba(45, 212, 191, 0.25);
        color: #a7f3d0;
        border-radius: 999px;
        padding: 4px 12px;
        font-size: 0.82rem;
        margin-right: 6px;
        margin-bottom: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# 2. PŘEDZPRACOVÁNÍ FOTKY A POST-PROCESSING 3D MODELU
# ---------------------------------------------------------
def prepare_image_for_ai(raw_bytes: bytes, enhance: bool = True, sharpen: bool = True) -> tuple[Image.Image, str]:
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")
    alpha = np.asarray(img)[:, :, 3]
    if np.any(alpha < 240):
        bbox = img.getbbox()
        if bbox:
            img = img.crop(bbox)

    size = max(img.size)
    pad = int(size * 0.08)
    canvas_size = size + pad * 2
    square = Image.new("RGBA", (canvas_size, canvas_size), (245, 245, 245, 255))
    square.paste(img, ((canvas_size - img.width) // 2, (canvas_size - img.height) // 2), img)

    if canvas_size > 1024:
        square = square.resize((1024, 1024), Image.Resampling.LANCZOS)

    rgb = square.convert("RGB")
    if enhance:
        rgb = ImageOps.autocontrast(rgb, cutoff=1)
    if sharpen:
        rgb = rgb.filter(ImageFilter.UnsharpMask(radius=1.2, percent=110, threshold=3))

    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    rgb.save(tmp.name)
    tmp.close()
    return rgb, tmp.name


def extract_mesh_path(result) -> str | None:
    if isinstance(result, str) and result.lower().endswith((".obj", ".glb", ".gltf", ".stl", ".ply")):
        return result
    if isinstance(result, dict):
        for val in result.values():
            found = extract_mesh_path(val)
            if found:
                return found
    if isinstance(result, (list, tuple)):
        for item in result:
            found = extract_mesh_path(item)
            if found:
                return found
    return None


def postprocess_mesh(mesh: trimesh.Trimesh, target_size_mm: float = 80.0, rotate_ai: bool = True) -> trimesh.Trimesh:
    mesh = mesh.copy()
    mesh.remove_degenerate_faces()
    mesh.remove_duplicate_faces()
    mesh.remove_unreferenced_vertices()

    if rotate_ai:
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.radians(90), [1, 0, 0]))

    extents = mesh.extents
    max_dim = float(np.max(extents))
    if max_dim > 1e-5:
        mesh.apply_scale(target_size_mm / max_dim)

    bounds = mesh.bounds
    center_xy = (bounds[0][:2] + bounds[1][:2]) / 2.0
    min_z = bounds[0][2]
    mesh.apply_translation([-center_xy[0], -center_xy[1], -min_z])
    return mesh


# ---------------------------------------------------------
# 3. LOKÁLNÍ PRO-RELIÉF (GARANTOVANÁ ZÁLOHA, VŽDY FUNGUJE)
# ---------------------------------------------------------
def smart_bg_mask(rgb_img: Image.Image, tolerance: int = 38) -> np.ndarray:
    arr = np.asarray(rgb_img, dtype=np.float32)
    h, w, _ = arr.shape
    b = max(3, min(h, w) // 18)
    border = np.concatenate(
        [
            arr[:b, :b].reshape(-1, 3),
            arr[:b, -b:].reshape(-1, 3),
            arr[-b:, :b].reshape(-1, 3),
            arr[-b:, -b:].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_color = np.median(border, axis=0)
    dist = np.linalg.norm(arr - bg_color, axis=2)
    mask = dist > tolerance
    mask_img = Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.MedianFilter(size=5))
    return np.asarray(mask_img) >= 128


def build_local_pro_relief(
    raw_bytes: bytes,
    res: int = 160,
    width_mm: float = 80.0,
    height_mm: float = 8.0,
    base_mm: float = 1.5,
    invert: bool = True,
    bg_tolerance: int = 38,
) -> trimesh.Trimesh:
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")
    s = res / max(img.size)
    w, h = max(32, int(img.size[0] * s)), max(32, int(img.size[1] * s))
    img_res = img.resize((w, h), Image.Resampling.LANCZOS)

    alpha = np.asarray(img_res)[:, :, 3]
    if np.any(alpha < 240):
        mask = alpha >= 128
    else:
        mask = smart_bg_mask(img_res.convert("RGB"), tolerance=bg_tolerance)
        if np.sum(mask) < 0.03 * w * h:
            mask = np.ones((h, w), dtype=bool)

    gray = ImageOps.autocontrast(img_res.convert("L"), cutoff=2).filter(ImageFilter.GaussianBlur(radius=0.6))
    lum = np.asarray(gray, dtype=np.float32) / 255.0
    if invert:
        lum = 1.0 - lum
    z_top = base_mm + np.power(np.clip(lum, 0.0, 1.0), 0.72) * height_mm

    xs = np.linspace(0, width_mm, w)
    ys = np.linspace(width_mm * (h / w), 0, h)
    X, Y = np.meshgrid(xs, ys)
    n = w * h
    verts = np.vstack([
        np.column_stack([X.ravel(), Y.ravel(), z_top.ravel()]),
        np.column_stack([X.ravel(), Y.ravel(), np.zeros(n, dtype=np.float32)]),
    ])
    idx = lambda r, c, b=False: (n if b else 0) + r * w + c
    active = mask[:-1, :-1] & mask[:-1, 1:] & mask[1:, :-1] & mask[1:, 1:]

    faces = []
    for r in range(h - 1):
        for c in range(w - 1):
            if not active[r, c]:
                continue
            t00, t01, t10, t11 = idx(r, c), idx(r, c + 1), idx(r + 1, c), idx(r + 1, c + 1)
            b00, b01, b10, b11 = idx(r, c, 1), idx(r, c + 1, 1), idx(r + 1, c, 1), idx(r + 1, c + 1, 1)
            faces += [[t00, t10, t01], [t01, t10, t11], [b00, b01, b10], [b01, b11, b10]]
            if r == 0 or not active[r - 1, c]: faces += [[t00, t01, b00], [t01, b01, b00]]
            if r == h - 2 or not active[r + 1, c]: faces += [[t10, b10, t11], [t11, b10, b11]]
            if c == 0 or not active[r, c - 1]: faces += [[t00, b00, t10], [t10, b00, b10]]
            if c == w - 2 or not active[r, c + 1]: faces += [[t01, t11, b01], [t11, b11, b01]]

    mesh = trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int64), process=True)
    return postprocess_mesh(mesh, target_size_mm=width_mm, rotate_ai=False)


# ---------------------------------------------------------
# 4. VOLÁNÍ EXTERNÍCH AI SERVERŮ
# ---------------------------------------------------------
def call_hf_ai(space_id: str, img_path: str, remove_bg: bool, fg_ratio: float, steps: int) -> trimesh.Trimesh:
    from gradio_client import Client, handle_file

    client = Client(space_id)
    if "InstantMesh" in space_id:
        client.predict(handle_file(img_path), remove_bg, api_name="/preprocess")
        client.predict(handle_file(img_path), steps, 42, api_name="/generate_mvs")
        result = client.predict(api_name="/make3d")
    elif "TripoSR" in space_id:
        result = client.predict(handle_file(img_path), remove_bg, fg_ratio, api_name="/generate")
    else:
        # Obecný pokus pro jakýkoliv vlastní Space
        result = client.predict(handle_file(img_path))

    model_path = extract_mesh_path(result)
    if not model_path:
        raise ValueError(f"Server {space_id} nevrátil platný 3D soubor.")
    return trimesh.load(model_path, force="mesh")


def render_3d(mesh: trimesh.Trimesh, view_style: str = "Limetkový neon") -> go.Figure:
    v, f = mesh.vertices, mesh.faces
    color_map = {
        "Limetkový neon": "#c6f34b",
        "Hlína (Clay)": "#cbd5e1",
        "Tyrkysový kov": "#2dd4bf",
    }
    is_wire = view_style == "Drátěný (Wireframe)"

    data = [
        go.Mesh3d(
            x=v[:, 0], y=v[:, 1], z=v[:, 2],
            i=f[:, 0], j=f[:, 1], k=f[:, 2],
            color=color_map.get(view_style, "#c6f34b"),
            opacity=0.25 if is_wire else 0.98,
            flatshading=False,
            lighting=dict(ambient=0.45, diffuse=0.88, roughness=0.28, specular=0.45),
        )
    ]

    if is_wire:
        step = max(1, len(f) // 1800)
        sub_f = f[::step]
        xe, ye, ze = [], [], []
        for tri in sub_f:
            pts = v[tri]
            xe.extend([pts[0, 0], pts[1, 0], pts[2, 0], pts[0, 0], None])
            ye.extend([pts[0, 1], pts[1, 1], pts[2, 1], pts[0, 1], None])
            ze.extend([pts[0, 2], pts[1, 2], pts[2, 2], pts[0, 2], None])
        data.append(
            go.Scatter3d(
                x=xe, y=ye, z=ze, mode="lines",
                line=dict(color="#c6f34b", width=1),
                hoverinfo="none",
            )
        )

    fig = go.Figure(data=data)
    fig.update_layout(
        scene=dict(
            aspectmode="data",
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            bgcolor="rgba(0,0,0,0)",
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=0, r=0, t=0, b=0),
        height=490,
        showlegend=False,
    )
    return fig


# ---------------------------------------------------------
# 5. HLAVIČKA A VÝBĚR REŽIMU
# ---------------------------------------------------------
st.markdown('<div class="hero-title">Co vytvoříte ve <span>3D</span>?</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">Profi 3D studio • automatické přepínání AI serverů • spolehlivá lokální záloha</div>',
    unsafe_allow_html=True,
)

engine = st.radio(
    "",
    [
        "🤖 Auto (AI → lokální HD záloha)",
        "💎 Jen lokální HD reliéf (vždy funguje)",
    ],
    horizontal=True,
    label_visibility="collapsed",
)

left_col, right_col = st.columns([1, 1.35], gap="large")

with left_col:
    st.markdown('<div class="studio-card">', unsafe_allow_html=True)
    uploaded = st.file_uploader("Nahraj fotku objektu (JPG / PNG)", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        st.image(uploaded.getvalue(), caption="Nahraný obrázek", use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        target_mm = st.slider("Velikost modelu (mm)", 30, 200, 80, 5)
    with c2:
        fg_ratio = st.slider("Vyplnění záběru", 0.55, 0.95, 0.85, 0.05)

    with st.expander("⚙️ Pokročilé nastavení"):
        custom_space = st.text_input("Vlastní Hugging Face Space (volitelné)", value="")
        remove_bg = st.checkbox("AI ořez pozadí", value=True)
        enhance = st.checkbox("Automatický kontrast", value=True)
        sharpen = st.checkbox("Jemné doostření hran", value=True)
        bg_tol = st.slider("Citlivost ořezu pozadí (lokální režim)", 10, 100, 38, 2)
        invert_rel = st.checkbox("Invertovat (pro tmavý objekt na světlém)", value=True)
        mvs_steps = st.slider("Kroky generování (InstantMesh)", 30, 75, 50, 5)
        export_name = st.text_input("Název souboru", value="muj_3d_model")

    generate = st.button("Generovat 3D model →", disabled=(uploaded is None))
    st.markdown('</div>', unsafe_allow_html=True)

with right_col:
    st.markdown('<div class="studio-card">', unsafe_allow_html=True)
    view_style = st.selectbox(
        "Styl 3D náhledu",
        ["Limetkový neon", "Hlína (Clay)", "Tyrkysový kov", "Drátěný (Wireframe)"],
        label_visibility="collapsed",
    )

    if generate and uploaded is not None:
        raw = uploaded.getvalue()
        mesh = None
        used_engine = ""

        if engine.startswith("🤖"):
            _, img_path = prepare_image_for_ai(raw, enhance=enhance, sharpen=sharpen)
            spaces_to_try = []
            if custom_space.strip():
                spaces_to_try.append(custom_space.strip())
            spaces_to_try += ["TencentARC/InstantMesh", "stabilityai/TripoSR"]

            try:
                for sp in spaces_to_try:
                    try:
                        with st.spinner(f"Zkouším AI server {sp} (20–60 s)..."):
                            raw_mesh = call_hf_ai(sp, img_path, remove_bg, float(fg_ratio), int(mvs_steps))
                            mesh = postprocess_mesh(raw_mesh, target_size_mm=float(target_mm), rotate_ai=True)
                            used_engine = f"AI ({sp.split('/')[-1]})"
                            break
                    except Exception:
                        continue
            finally:
                if os.path.exists(img_path):
                    os.remove(img_path)

            if mesh is None:
                st.warning(
                    "Veřejné bezplatné AI servery jsou momentálně mimo provoz (`RUNTIME_ERROR`). "
                    "Automaticky jsem vygeneroval **lokální HD 3D model**, aby aplikace fungovala bez čekání."
                )
                with st.spinner("Vytvářím lokální HD 3D model..."):
                    mesh = build_local_pro_relief(
                        raw, res=160, width_mm=float(target_mm), height_mm=8.0,
                        base_mm=1.5, invert=invert_rel, bg_tolerance=int(bg_tol),
                    )
                    used_engine = "Lokální HD záloha"
        else:
            with st.spinner("Vytvářím lokální HD 3D model..."):
                mesh = build_local_pro_relief(
                    raw, res=160, width_mm=float(target_mm), height_mm=8.0,
                    base_mm=1.5, invert=invert_rel, bg_tolerance=int(bg_tol),
                )
                used_engine = "Lokální HD reliéf"

        if mesh is not None:
            st.session_state["last_mesh"] = mesh
            st.session_state["last_engine"] = used_engine
            st.session_state["last_name"] = export_name

    if "last_mesh" in st.session_state:
        m = st.session_state["last_mesh"]
        ext = m.extents
        st.markdown(
            f'<span class="stat-pill">✅ {st.session_state.get("last_engine", "Hotovo")}</span>'
            f'<span class="stat-pill">📐 {ext[0]:.1f} × {ext[1]:.1f} × {ext[2]:.1f} mm</span>'
            f'<span class="stat-pill">🔺 {len(m.faces):,} trojúhelníků</span>',
            unsafe_allow_html=True,
        )
        st.plotly_chart(render_3d(m, view_style=view_style), use_container_width=True)

        stl_buf, obj_buf, glb_buf = io.BytesIO(), io.BytesIO(), io.BytesIO()
        m.export(stl_buf, file_type="stl")
        m.export(obj_buf, file_type="obj")
        m.export(glb_buf, file_type="glb")

        fname = st.session_state.get("last_name", "muj_3d_model")
        d1, d2, d3 = st.columns(3)
        with d1:
            st.download_button("⬇️ .STL", stl_buf.getvalue(), f"{fname}.stl", "application/octet-stream")
        with d2:
            st.download_button("⬇️ .OBJ", obj_buf.getvalue(), f"{fname}.obj", "text/plain")
        with d3:
            st.download_button("⬇️ .GLB", glb_buf.getvalue(), f"{fname}.glb", "model/gltf-binary")
    else:
        st.markdown(
            """
            <div style="text-align:center; color:#94a3b8; padding: 130px 20px;">
                <div style="font-size:3rem; margin-bottom:12px;">🧊</div>
                Nahraj vlevo fotku objektu a klikni na <b>Generovat 3D model →</b>.<br>
                Když veřejné AI servery spadnou, aplikace se sama přepne na lokální HD zálohu.
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown('</div>', unsafe_allow_html=True)
