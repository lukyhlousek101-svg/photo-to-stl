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
    page_title="Photo to STL | 3D Studio",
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
    .block-container {max-width: 860px; padding-top: 2.2rem; padding-bottom: 3rem;}

    .meshy-title {
        text-align: center;
        font-size: 2.6rem;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 1.2rem;
        letter-spacing: -0.5px;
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
        border-radius: 20px;
        padding: 32px 20px;
        box-shadow: 0 0 28px rgba(45, 212, 191, 0.18), inset 0 0 24px rgba(16, 185, 129, 0.08);
    }
    div.stButton > button {
        background: #c6f34b !important;
        color: #050a08 !important;
        border: none !important;
        border-radius: 999px !important;
        padding: 0.65rem 1.8rem !important;
        font-weight: 800 !important;
        font-size: 1rem !important;
        width: 100%;
        box-shadow: 0 0 20px rgba(198, 243, 75, 0.35) !important;
    }
    div.stDownloadButton > button {
        background: rgba(198, 243, 75, 0.12) !important;
        color: #c6f34b !important;
        border: 1px solid #c6f34b !important;
        border-radius: 999px !important;
        font-weight: 700 !important;
        width: 100%;
    }
    .result-card {
        background: rgba(8, 20, 17, 0.78);
        border: 1px solid rgba(45, 212, 191, 0.22);
        border-radius: 18px;
        padding: 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# 2. CHYTRÝ OŘEZ POZADÍ A VYLEPŠENÝ 3D RELIÉF (BEZ REMBG)
# ---------------------------------------------------------
def smart_bg_mask(rgb_img: Image.Image, tolerance: int = 38) -> np.ndarray:
    """Odstraní pozadí porovnáním s barvou okrajů (bez potřeby rembg)."""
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


def build_pro_relief(
    raw_bytes: bytes,
    res: int = 120,
    width_mm: float = 80.0,
    height_mm: float = 7.0,
    base_mm: float = 1.5,
    invert: bool = True,
    smooth: bool = True,
    contrast_boost: float = 1.35,
    remove_bg: bool = True,
    bg_tolerance: int = 38,
) -> tuple[trimesh.Trimesh, Image.Image]:
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")

    s = res / max(img.size)
    w, h = max(24, int(img.size[0] * s)), max(24, int(img.size[1] * s))
    img_res = img.resize((w, h), Image.Resampling.LANCZOS)

    alpha = np.asarray(img_res)[:, :, 3]
    if np.any(alpha < 240):
        mask = alpha >= 128
    elif remove_bg:
        mask = smart_bg_mask(img_res.convert("RGB"), tolerance=bg_tolerance)
        if np.sum(mask) < 0.03 * w * h:
            mask = np.ones((h, w), dtype=bool)
    else:
        mask = np.ones((h, w), dtype=bool)

    gray = img_res.convert("L")
    gray = ImageOps.autocontrast(gray, cutoff=2)
    if smooth:
        gray = gray.filter(ImageFilter.GaussianBlur(radius=0.7))

    lum = np.asarray(gray, dtype=np.float32) / 255.0
    if invert:
        lum = 1.0 - lum

    lum = np.power(np.clip(lum, 0.0, 1.0), 1.0 / contrast_boost)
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
    mesh.remove_unreferenced_vertices()

    preview_rgba = np.asarray(img_res).copy()
    preview_rgba[:, :, 3] = np.where(mask, 255, 25)
    return mesh, Image.fromarray(preview_rgba)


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
        height=440,
    )
    return fig


# ---------------------------------------------------------
# 3. HLAVNÍ OBRAZOVKA (MESHY AI STYL)
# ---------------------------------------------------------
st.markdown('<div class="meshy-title">Co vytvoříte ve 3D?</div>', unsafe_allow_html=True)

mode = st.radio(
    "",
    ["✨ Rychlé generování (Reliéf)", "🤖 AI 3D objekt (TripoSR)"],
    horizontal=True,
    label_visibility="collapsed",
)

uploaded = st.file_uploader(
    "Nahrajte fotku nebo skicu (JPG / PNG)",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed",
)

c_opt1, c_opt2, c_opt3, c_btn = st.columns([1.2, 1.2, 0.9, 1.2], vertical_alignment="center")
with c_opt1:
    detail_choice = st.selectbox(
        "Detail",
        ["Střední detail", "Vysoká detailnost", "Ultra detail"],
        index=1,
        label_visibility="collapsed",
    )
with c_opt2:
    width_mm = st.selectbox(
        "Velikost",
        [50, 80, 100, 130, 160],
        index=1,
        format_func=lambda x: f"Šířka {x} mm",
        label_visibility="collapsed",
    )
with c_opt3:
    with st.popover("⚙️"):
        remove_bg = st.checkbox("Odstranit pozadí", value=True)
        bg_tolerance = st.slider("Citlivost ořezu", 10, 110, 38, 2)
        height_mm = st.slider("Výška reliéfu (mm)", 2.0, 20.0, 7.0, 0.5)
        base_mm = st.slider("Podstava (mm)", 0.5, 5.0, 1.5, 0.5)
        contrast_boost = st.slider("Hloubka / kontrast", 0.7, 2.2, 1.35, 0.05)
        invert = st.checkbox("Invertovat (pro tmavý objekt)", value=True)
        smooth = st.checkbox("Vyhladit povrch", value=True)
with c_btn:
    generate = st.button("Generovat →")

res_map = {"Střední detail": 90, "Vysoká detailnost": 130, "Ultra detail": 170}

# ---------------------------------------------------------
# 4. ZPRACOVÁNÍ A 3D VÝSLEDEK
# ---------------------------------------------------------
if uploaded is not None:
    raw = uploaded.getvalue()
    col1, col2 = st.columns([1, 1.4], gap="medium")

    with col1:
        st.image(raw, caption="Nahraná fotka", use_container_width=True)

    with col2:
        if generate:
            if mode.startswith("✨"):
                with st.spinner("Vyřezávám objekt, zesiluji detaily a tvořím 3D model..."):
                    mesh, mask_preview = build_pro_relief(
                        raw,
                        res=res_map[detail_choice],
                        width_mm=float(width_mm),
                        height_mm=float(height_mm),
                        base_mm=float(base_mm),
                        invert=invert,
                        smooth=smooth,
                        contrast_boost=float(contrast_boost),
                        remove_bg=remove_bg,
                        bg_tolerance=int(bg_tolerance),
                    )
                    stl_buf = io.BytesIO()
                    mesh.export(stl_buf, file_type="stl")
                    obj_buf = io.BytesIO()
                    mesh.export(obj_buf, file_type="obj")

                st.plotly_chart(render_3d(mesh), use_container_width=True)
                st.caption(f"Hotovo • {len(mesh.faces):,} trojúhelníků • šířka {width_mm} mm")

                with st.expander("Zobrazit náhled ořezu pozadí"):
                    st.image(mask_preview, use_container_width=True)

                d1, d2 = st.columns(2)
                with d1:
                    st.download_button("⬇️ Stáhnout STL", stl_buf.getvalue(), "model.stl", "application/octet-stream")
                with d2:
                    st.download_button("⬇️ Stáhnout OBJ", obj_buf.getvalue(), "model.obj", "text/plain")
            else:
                try:
                    from gradio_client import Client, handle_file

                    with st.spinner("AI generuje plné 3D ze všech stran (30–60 s)..."):
                        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                            tmp.write(raw)
                            tmp_path = tmp.name

                        client = Client("stabilityai/TripoSR")
                        result = client.predict(handle_file(tmp_path), True, 0.85, api_name="/generate")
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

                    mesh = trimesh.load(model_path, force="mesh")
                    stl_buf = io.BytesIO()
                    mesh.export(stl_buf, file_type="stl")

                    st.plotly_chart(render_3d(mesh), use_container_width=True)
                    st.download_button("⬇️ Stáhnout AI STL", stl_buf.getvalue(), "ai_model.stl", "application/octet-stream")
                except Exception as e:
                    st.error(f"Veřejný AI server TripoSR teď neodpověděl nebo je přetížený: {e}")
        else:
            st.markdown(
                '<div class="result-card" style="text-align:center;color:#94a3b8;padding:60px 20px;">'
                'Tip: pro nejlepší výsledek vyfoť objekt na jednobarevném pozadí nebo nahraj PNG bez pozadí.<br>'
                'Pak klikni na <b>Generovat →</b>.'
                '</div>',
                unsafe_allow_html=True,
            )
