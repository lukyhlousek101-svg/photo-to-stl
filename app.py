import io
import os
import tempfile
import numpy as np
from PIL import Image, ImageFilter, ImageOps
import streamlit as st
import trimesh
import plotly.graph_objects as go

# ---------------------------------------------------------
# 1. KONFIGURACE STRÁNKY A PROFI MESHY AI DESIGN
# ---------------------------------------------------------
st.set_page_config(
    page_title="Photo to STL | Pro 3D Studio",
    page_icon="🧊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at 50% -10%, #0f362b 0%, #071612 42%, #030706 100%);
        color: #f1f5f9;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    header[data-testid="stHeader"] {background: transparent;}
    .block-container {
        max-width: 1180px;
        padding-top: 1.6rem;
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
        margin-bottom: 1.4rem;
    }
    div[role="radiogroup"] {
        display: flex;
        justify-content: center;
        gap: 6px;
        background: rgba(10, 22, 19, 0.88);
        border: 1px solid rgba(45, 212, 191, 0.22);
        border-radius: 999px;
        padding: 5px;
        width: fit-content;
        margin: 0 auto 1.4rem auto;
    }
    div[role="radiogroup"] label {
        padding: 6px 15px !important;
        border-radius: 999px !important;
        margin: 0 !important;
    }
    .studio-card {
        background: rgba(6, 15, 13, 0.82);
        border: 1px solid rgba(45, 212, 191, 0.2);
        border-radius: 20px;
        padding: 18px;
        backdrop-filter: blur(10px);
        box-shadow: 0 12px 36px rgba(0, 0, 0, 0.45);
        margin-bottom: 1rem;
    }
    [data-testid="stFileUploader"] {
        background: #020504;
        border: 1.5px dashed #2dd4bf;
        border-radius: 14px;
        padding: 12px 10px;
        box-shadow: inset 0 0 16px rgba(16, 185, 129, 0.08);
    }
    .slot-label {
        font-size: 0.8rem;
        font-weight: 600;
        color: #cbd5e1;
        margin-bottom: 4px;
        text-align: center;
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
        transition: transform 0.15s ease, filter 0.15s ease !important;
    }
    div.stButton > button:hover {
        transform: translateY(-2px);
        filter: brightness(1.06);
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
# 2. PŘEDZPRACOVÁNÍ OBRAZŮ A MULTI-VIEW KOLÁŽ
# ---------------------------------------------------------
def prepare_image_for_ai(raw_bytes: bytes, enhance: bool = True, sharpen: bool = True) -> tuple[Image.Image, str]:
    """Ořízne průhledné okraje, vycentruje objekt na čtverec a zlepší kontrast/ostrost."""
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
        rgb = rgb.filter(ImageFilter.UnsharpMask(radius=1.2, percent=120, threshold=3))

    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    rgb.save(tmp.name)
    tmp.close()
    return rgb, tmp.name


def combine_multiview_preview(images: list[Image.Image]) -> Image.Image:
    """Spojí více nahraných pohledů do jedné přehledné koláže."""
    tile = 320
    canvas = Image.new("RGB", (tile * len(images), tile), (8, 16, 13))
    for i, im in enumerate(images):
        c = im.convert("RGB").copy()
        c.thumbnail((tile - 12, tile - 12), Image.Resampling.LANCZOS)
        canvas.paste(c, (i * tile + (tile - c.width) // 2, (tile - c.height) // 2))
    return canvas


def smart_bg_mask(rgb_img: Image.Image, tolerance: int = 38) -> np.ndarray:
    """
    Odstraní pozadí porovnáním s mediánem barvy všech 4 okrajů fotky.
    Nevyžaduje knihovnu rembg (šetří RAM na Streamlit Cloud).
    """
    arr = np.asarray(rgb_img, dtype=np.float32)
    h, w, _ = arr.shape
    b = max(3, min(h, w) // 20)

    border = np.concatenate(
        [
            arr[:b, :].reshape(-1, 3),
            arr[-b:, :].reshape(-1, 3),
            arr[:, :b].reshape(-1, 3),
            arr[:, -b:].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_color = np.median(border, axis=0)
    dist = np.linalg.norm(arr - bg_color, axis=2)
    mask = dist > tolerance

    # Morfologické vyhlazení masky: odstraní drobné šumové body a zacelí mikro-díry
    mask_img = Image.fromarray((mask * 255).astype(np.uint8))
    mask_img = mask_img.filter(ImageFilter.MedianFilter(size=5))
    mask_img = mask_img.filter(ImageFilter.MaxFilter(size=3))
    mask_img = mask_img.filter(ImageFilter.MinFilter(size=3))
    return np.asarray(mask_img) >= 128


# ---------------------------------------------------------
# 3. MODERNÍ TRIMESH POST-PROCESSING (KOMPATIBILNÍ S 4.x)
# ---------------------------------------------------------
def postprocess_mesh(
    mesh: trimesh.Trimesh,
    target_size_mm: float = 80.0,
    rotate_ai: bool = True,
    center_on_bed: bool = True,
) -> trimesh.Trimesh:
    """Opraví 3D síť, srovná osy (Y-up -> Z-up), naškáluje v mm a položí na Z = 0."""
    mesh = mesh.copy()

    # Moderní API trimesh (místo odstraněných remove_degenerate_faces / remove_duplicate_faces)
    try:
        mesh.update_faces(mesh.nondegenerate_faces())
    except Exception:
        pass
    try:
        mesh.update_faces(mesh.unique_faces())
    except Exception:
        pass
    mesh.remove_unreferenced_vertices()

    if rotate_ai:
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.radians(90), [1, 0, 0]))

    extents = mesh.extents
    max_dim = float(np.max(extents))
    if max_dim > 1e-5:
        mesh.apply_scale(target_size_mm / max_dim)

    if center_on_bed and len(mesh.vertices) > 0:
        bounds = mesh.bounds
        center_xy = (bounds[0][:2] + bounds[1][:2]) / 2.0
        min_z = bounds[0][2]
        mesh.apply_translation([-center_xy[0], -center_xy[1], -min_z])

    return mesh


# ---------------------------------------------------------
# 4. VYLEPŠENÝ LOKÁLNÍ HD 3D GENERÁTOR (ZÁLOHA)
# ---------------------------------------------------------
def build_hd_relief(
    raw_bytes: bytes,
    res: int = 180,
    width_mm: float = 80.0,
    height_mm: float = 9.0,
    base_mm: float = 1.5,
    invert: bool = True,
    remove_bg: bool = True,
    bg_tolerance: int = 38,
    gamma: float = 0.75,
    smooth_radius: float = 0.7,
    sharpen_amount: int = 110,
    bevel_edges: bool = True,
) -> tuple[trimesh.Trimesh, Image.Image]:
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")
    s = res / max(img.size)
    w, h = max(36, int(img.size[0] * s)), max(36, int(img.size[1] * s))
    img_res = img.resize((w, h), Image.Resampling.LANCZOS)

    # Maska objektu
    alpha = np.asarray(img_res)[:, :, 3]
    if np.any(alpha < 240):
        mask = alpha >= 128
    elif remove_bg:
        mask = smart_bg_mask(img_res.convert("RGB"), tolerance=bg_tolerance)
        if np.sum(mask) < 0.03 * w * h:
            mask = np.ones((h, w), dtype=bool)
    else:
        mask = np.ones((h, w), dtype=bool)

    # Zpracování výškové mapy (kontrast -> doostření -> jemné vyhlazení)
    gray = img_res.convert("L")
    gray = ImageOps.autocontrast(gray, cutoff=2)
    if sharpen_amount > 0:
        gray = gray.filter(ImageFilter.UnsharpMask(radius=1.0, percent=sharpen_amount, threshold=2))
    if smooth_radius > 0:
        gray = gray.filter(ImageFilter.GaussianBlur(radius=smooth_radius))

    lum = np.asarray(gray, dtype=np.float32) / 255.0
    if invert:
        lum = 1.0 - lum
    lum = np.power(np.clip(lum, 0.0, 1.0), gamma)

    # Volitelné měkké zkosení hran (aby okraj modelu nebyl ostrý schod)
    if bevel_edges and remove_bg:
        mask_blur = Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=1.6))
        edge_weight = np.asarray(mask_blur, dtype=np.float32) / 255.0
        lum = lum * np.clip(edge_weight * 1.15, 0.0, 1.0)

    z_top = base_mm + lum * height_mm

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
    mesh = postprocess_mesh(mesh, target_size_mm=width_mm, rotate_ai=False)

    preview_rgba = np.asarray(img_res).copy()
    preview_rgba[:, :, 3] = np.where(mask, 255, 25)
    return mesh, Image.fromarray(preview_rgba)


# ---------------------------------------------------------
# 5. VOLÁNÍ EXTERNÍCH AI SERVERŮ (INSTANTMESH / TRIPOSR)
# ---------------------------------------------------------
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
        result = client.predict(handle_file(img_path))

    model_path = extract_mesh_path(result)
    if not model_path:
        raise ValueError(f"Server {space_id} nevrátil platný 3D soubor.")
    return trimesh.load(model_path, force="mesh")


# ---------------------------------------------------------
# 6. VYKRESLOVÁNÍ 3D NÁHLEDU
# ---------------------------------------------------------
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
            opacity=0.22 if is_wire else 0.98,
            flatshading=False,
            lighting=dict(ambient=0.45, diffuse=0.88, roughness=0.28, specular=0.45),
        )
    ]

    if is_wire:
        step = max(1, len(f) // 2000)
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
        height=500,
        showlegend=False,
    )
    return fig


# ---------------------------------------------------------
# 7. UŽIVATELSKÉ ROZHRANÍ (MESHY AI STUDIO)
# ---------------------------------------------------------
st.markdown('<div class="hero-title">Co vytvoříte ve <span>3D</span>?</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">Profi 3D studio • Multi-View • chytré přepínání AI serverů • lokální HD generátor</div>',
    unsafe_allow_html=True,
)

engine = st.radio(
    "",
    [
        "🤖 Auto (AI → lokální HD záloha)",
        "💎 Jen lokální HD 3D (vždy funguje)",
    ],
    horizontal=True,
    label_visibility="collapsed",
)

left_col, right_col = st.columns([1.05, 1.35], gap="large")

with left_col:
    st.markdown('<div class="studio-card">', unsafe_allow_html=True)
    st.markdown("**Nahraj 1–4 pohledy na objekt** *(hlavní je přední)*")

    mv1, mv2 = st.columns(2, gap="small")
    with mv1:
        st.markdown('<div class="slot-label">📸 Zepředu (hlavní)</div>', unsafe_allow_html=True)
        img_front = st.file_uploader("Přední", type=["jpg", "jpeg", "png"], key="mv_front", label_visibility="collapsed")
    with mv2:
        st.markdown('<div class="slot-label">🔄 Zezadu (volitelné)</div>', unsafe_allow_html=True)
        img_back = st.file_uploader("Zadní", type=["jpg", "jpeg", "png"], key="mv_back", label_visibility="collapsed")

    mv3, mv4 = st.columns(2, gap="small")
    with mv3:
        st.markdown('<div class="slot-label">⬅️ Zleva (volitelné)</div>', unsafe_allow_html=True)
        img_left = st.file_uploader("Levý", type=["jpg", "jpeg", "png"], key="mv_left", label_visibility="collapsed")
    with mv4:
        st.markdown('<div class="slot-label">➡️ Zprava (volitelné)</div>', unsafe_allow_html=True)
        img_right = st.file_uploader("Pravý", type=["jpg", "jpeg", "png"], key="mv_right", label_visibility="collapsed")

    uploaded_list = [f for f in [img_front, img_back, img_left, img_right] if f is not None]
    if uploaded_list:
        pil_views = [Image.open(io.BytesIO(f.getvalue())) for f in uploaded_list]
        st.image(
            combine_multiview_preview(pil_views),
            caption=f
