import io
import os
import tempfile
import numpy as np
from PIL import Image, ImageFilter, ImageOps
import streamlit as st
import trimesh
import plotly.graph_objects as go

# ---------------------------------------------------------
# 1. NASTAVENÍ STRÁNKY A MESHY AI DESIGN
# ---------------------------------------------------------
st.set_page_config(
    page_title="Photo to STL | Multi-View 3D Studio",
    page_icon="🧊",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at 50% 0%, #0d2b22 0%, #061310 42%, #030706 100%);
        color: #f1f5f9;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    header[data-testid="stHeader"] {background: transparent;}
    .block-container {max-width: 920px; padding-top: 2rem; padding-bottom: 3rem;}

    .meshy-title {
        text-align: center;
        font-size: 2.6rem;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 0.4rem;
        letter-spacing: -0.5px;
    }
    .meshy-sub {
        text-align: center;
        color: #94a3b8;
        font-size: 0.98rem;
        margin-bottom: 1.4rem;
    }
    div[role="radiogroup"] {
        display: flex;
        justify-content: center;
        gap: 8px;
        background: rgba(15, 25, 22, 0.85);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 999px;
        padding: 5px;
        width: fit-content;
        margin: 0 auto 1.4rem auto;
    }
    div[role="radiogroup"] label {
        padding: 6px 16px !important;
        border-radius: 999px !important;
        margin: 0 !important;
    }
    [data-testid="stFileUploader"] {
        background: #020504;
        border: 1.5px solid #2dd4bf;
        border-radius: 18px;
        padding: 20px 14px;
        box-shadow: 0 0 22px rgba(45, 212, 191, 0.15), inset 0 0 18px rgba(16, 185, 129, 0.06);
    }
    div.stButton > button {
        background: #c6f34b !important;
        color: #050a08 !important;
        border: none !important;
        border-radius: 999px !important;
        padding: 0.7rem 1.8rem !important;
        font-weight: 800 !important;
        font-size: 1rem !important;
        width: 100%;
        box-shadow: 0 0 22px rgba(198, 243, 75, 0.35) !important;
    }
    div.stDownloadButton > button {
        background: rgba(198, 243, 75, 0.12) !important;
        color: #c6f34b !important;
        border: 1px solid #c6f34b !important;
        border-radius: 999px !important;
        font-weight: 700 !important;
        width: 100%;
    }
    .slot-label {
        font-size: 0.85rem;
        font-weight: 600;
        color: #cbd5e1;
        margin-bottom: 4px;
        text-align: center;
    }
    .result-card {
        background: rgba(8, 20, 17, 0.78);
        border: 1px solid rgba(45, 212, 191, 0.22);
        border-radius: 18px;
        padding: 20px;
        text-align: center;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# 2. POMOCNÉ FUNKCE (ZPRACOVÁNÍ OBRAZŮ A 3D)
# ---------------------------------------------------------
def smart_bg_mask(rgb_img: Image.Image, tolerance: int = 38) -> np.ndarray:
    arr = np.asarray(rgb_img, dtype=np.float32)
    h, w, _ = arr.shape
    b = max(3, min(h, w) // 18)
    border_pixels = np.concatenate(
        [
            arr[:b, :b].reshape(-1, 3),
            arr[:b, -b:].reshape(-1, 3),
            arr[-b:, :b].reshape(-1, 3),
            arr[-b:, -b:].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_color = np.median(border_pixels, axis=0)
    dist = np.linalg.norm(arr - bg_color, axis=2)
    mask = dist > tolerance
    mask_img = Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.MedianFilter(size=5))
    return np.asarray(mask_img) >= 128


def build_relief_fallback(raw_bytes: bytes, res: int = 120, width_mm: float = 80.0, height_mm: float = 7.0, base_mm: float = 1.5, invert: bool = True, bg_tolerance: int = 38):
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")
    s = res / max(img.size)
    w, h = max(24, int(img.size[0] * s)), max(24, int(img.size[1] * s))
    img_res = img.resize((w, h), Image.Resampling.LANCZOS)

    mask = smart_bg_mask(img_res.convert("RGB"), tolerance=bg_tolerance)
    if np.sum(mask) < 0.03 * w * h:
        mask = np.ones((h, w), dtype=bool)

    gray = ImageOps.autocontrast(img_res.convert("L"), cutoff=2).filter(ImageFilter.GaussianBlur(radius=0.7))
    lum = np.asarray(gray, dtype=np.float32) / 255.0
    if invert:
        lum = 1.0 - lum
    z_top = base_mm + np.power(np.clip(lum, 0.0, 1.0), 0.75) * height_mm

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
    mesh.remove_unreferenced_vertices()
    return mesh


def render_3d(mesh: trimesh.Trimesh) -> go.Figure:
    v, f = mesh.vertices, mesh.faces
    fig = go.Figure(
        data=[
            go.Mesh3d(
                x=v[:, 0], y=v[:, 1], z=v[:, 2],
                i=f[:, 0], j=f[:, 1], k=f[:, 2],
                color="#c6f34b",
                opacity=0.98,
                lighting=dict(ambient=0.45, diffuse=0.88, roughness=0.3, specular=0.45),
            )
        ]
    )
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
        height=480,
    )
    return fig


def combine_multiview_images(images: list[Image.Image]) -> Image.Image:
    """Spojí více pohledů do jedné referenční koláže pro přehled."""
    size = 512
    cols = len(images)
    canvas = Image.new("RGB", (size * cols, size), (10, 15, 13))
    for i, im in enumerate(images):
        im_copy = im.convert("RGB").copy()
        im_copy.thumbnail((size, size), Image.Resampling.LANCZOS)
        x_off = i * size + (size - im_copy.width) // 2
        y_off = (size - im_copy.height) // 2
        canvas.paste(im_copy, (x_off, y_off))
    return canvas


def run_ai_3d(front_bytes: bytes, remove_bg: bool = True, fg_ratio: float = 0.85) -> trimesh.Trimesh:
    """Odešle hlavní fotku na veřejný AI server stabilityai/TripoSR."""
    from gradio_client import Client, handle_file

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp.write(front_bytes)
        tmp_path = tmp.name

    try:
        client = Client("stabilityai/TripoSR")
        result = client.predict(
            handle_file(tmp_path),
            remove_bg,
            fg_ratio,
            api_name="/generate",
        )
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    model_path = None
    if isinstance(result, (list, tuple)):
        for item in result:
            if isinstance(item, str) and item.lower().endswith((".obj", ".glb", ".stl", ".ply")):
                model_path = item
                break
    elif isinstance(result, str):
        model_path = result

    if not model_path:
        raise ValueError("AI server nevrátil žádný 3D soubor.")

    return trimesh.load(model_path, force="mesh")


# ---------------------------------------------------------
# 3. HLAVNÍ OBRAZOVKA (MESHY AI MULTI-VIEW)
# ---------------------------------------------------------
st.markdown('<div class="meshy-title">Co vytvoříte ve 3D?</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="meshy-sub">Nahraj až 4 pohledy na objekt (přední je povinný) a vygeneruj plnohodnotný 3D model.</div>',
    unsafe_allow_html=True,
)

mode = st.radio(
    "",
    ["🤖 AI 3D objekt (TripoSR — jako Meshy)", "⚡ Rychlý reliéf (záloha bez serveru)"],
    horizontal=True,
    label_visibility="collapsed",
)

# 4 sloty pro Multi-View fotky
v1, v2, v3, v4 = st.columns(4, gap="small")
with v1:
    st.markdown('<div class="slot-label">📸 Zepředu (hlavní)</div>', unsafe_allow_html=True)
    img_front = st.file_uploader("Přední", type=["jpg", "jpeg", "png"], key="front", label_visibility="collapsed")
with v2:
    st.markdown('<div class="slot-label">🔄 Zezadu (volitelné)</div>', unsafe_allow_html=True)
    img_back = st.file_uploader("Zadní", type=["jpg", "jpeg", "png"], key="back", label_visibility="collapsed")
with v3:
    st.markdown('<div class="slot-label">⬅️ Zleva (volitelné)</div>', unsafe_allow_html=True)
    img_left = st.file_uploader("Levý", type=["jpg", "jpeg", "png"], key="left", label_visibility="collapsed")
with v4:
    st.markdown('<div class="slot-label">➡️ Zprava (volitelné)</div>', unsafe_allow_html=True)
    img_right = st.file_uploader("Pravý", type=["jpg", "jpeg", "png"], key="right", label_visibility="collapsed")

st.write("")

# Spodní lišta ve stylu Meshy AI
c_opt1, c_opt2, c_opt3, c_btn = st.columns([1.2, 1.2, 0.8, 1.3], vertical_alignment="center")
with c_opt1:
    fg_ratio = st.slider("Velikost objektu v záběru", 0.5, 0.95, 0.85, 0.05)
with c_opt2:
    export_name = st.text_input("Název souboru", value="muj_3d_model", label_visibility="collapsed")
with c_opt3:
    with st.popover("⚙️"):
        remove_bg = st.checkbox("Odstranit pozadí (AI)", value=True)
        bg_tolerance = st.slider("Citlivost ořezu (pro reliéf)", 10, 100, 38, 2)
        invert = st.checkbox("Invertovat (pro tmavý reliéf)", value=True)
        width_mm = st.slider("Šířka reliéfu (mm)", 40, 160, 80, 5)
with c_btn:
    generate = st.button("Generovat →")

# ---------------------------------------------------------
# 4. NÁHLED A GENEROVÁNÍ
# ---------------------------------------------------------
uploaded_list = [f for f in [img_front, img_back, img_left, img_right] if f is not None]

if uploaded_list:
    st.markdown("---")
    pil_images = [Image.open(io.BytesIO(f.getvalue())) for f in uploaded_list]
    st.image(
        combine_multiview_images(pil_images),
        caption=f"Nahrané pohledy ({len(uploaded_list)} / 4)",
        use_container_width=True,
    )

    if generate:
        if img_front is None:
            st.warning("Nahraj prosím alespoň hlavní fotku **Zepředu**.")
        else:
            front_bytes = img_front.getvalue()
            if mode.startswith("🤖"):
                try:
                    with st.spinner("AI odstraní pozadí a vymodeluje 3D objekt ze všech stran (30–60 s)..."):
                        mesh = run_ai_3d(front_bytes, remove_bg=remove_bg, fg_ratio=float(fg_ratio))
                        stl_buf = io.BytesIO()
                        mesh.export(stl_buf, file_type="stl")
                        obj_buf = io.BytesIO()
                        mesh.export(obj_buf, file_type="obj")

                    st.success(f"Hotovo! Model má {len(mesh.faces):,} trojúhelníků.")
                    st.plotly_chart(render_3d(mesh), use_container_width=True)

                    d1, d2 = st.columns(2)
                    with d1:
                        st.download_button(
                            "⬇️ Stáhnout STL",
                            stl_buf.getvalue(),
                            f"{export_name}.stl",
                            "application/octet-stream",
                        )
                    with d2:
                        st.download_button(
                            "⬇️ Stáhnout OBJ",
                            obj_buf.getvalue(),
                            f"{export_name}.obj",
                            "text/plain",
                        )
                except Exception as e:
                    st.error(
                        f"Veřejný AI server TripoSR je teď přetížený nebo nedostupný: {e}\n\n"
                        "Zkus to za chvíli znovu, nebo přepni nahoře na **Rychlý reliéf**."
                    )
            else:
                with st.spinner("Generuji 3D reliéf z hlavní fotky..."):
                    mesh = build_relief_fallback(
                        front_bytes,
                        res=130,
                        width_mm=float(width_mm),
                        invert=invert,
                        bg_tolerance=int(bg_tolerance),
                    )
                    stl_buf = io.BytesIO()
                    mesh.export(stl_buf, file_type="stl")

                st.success(f"Reliéf hotový • {len(mesh.faces):,} trojúhelníků.")
                st.plotly_chart(render_3d(mesh), use_container_width=True)
                st.download_button(
                    "⬇️ Stáhnout STL",
                    stl_buf.getvalue(),
                    f"{export_name}.stl",
                    "application/octet-stream",
                )
