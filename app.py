import io
import os
import tempfile
import numpy as np
from PIL import Image, ImageFilter
import streamlit as st
import trimesh
import plotly.graph_objects as go

# Bezpečný import rembg (aby aplikace NIKDY nespadla na "Oh no.")
try:
    from rembg import remove as rembg_remove
    HAS_REMBG = True
except Exception:
    HAS_REMBG = False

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
    /* Pozadí ve stylu Meshy AI (hluboká smaragdově černá) */
    .stApp {
        background: radial-gradient(circle at 50% 0%, #0d2b22 0%, #061310 42%, #030706 100%);
        color: #f1f5f9;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Skrytí horní lišty Streamlitu pro čistý vzhled */
    header[data-testid="stHeader"] {background: transparent;}
    .block-container {max-width: 820px; padding-top: 2.5rem; padding-bottom: 3rem;}

    /* Hlavní nadpis */
    .meshy-title {
        text-align: center;
        font-size: 2.6rem;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 1.2rem;
        letter-spacing: -0.5px;
    }

    /* Přepínač režimu (pill) */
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

    /* Hlavní upload box se zelenou září */
    [data-testid="stFileUploader"] {
        background: #020504;
        border: 1.5px solid #2dd4bf;
        border-radius: 20px;
        padding: 36px 20px;
        box-shadow: 0 0 28px rgba(45, 212, 191, 0.18), inset 0 0 24px rgba(16, 185, 129, 0.08);
        transition: box-shadow 0.2s ease;
    }
    [data-testid="stFileUploader"]:hover {
        box-shadow: 0 0 36px rgba(163, 230, 53, 0.25);
    }

    /* Limetkově zelené tlačítko Generovat -> */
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
        transition: transform 0.15s ease, filter 0.15s ease !important;
    }
    div.stButton > button:hover {
        transform: translateY(-1px);
        filter: brightness(1.06);
    }

    /* Tlačítka pro stažení */
    div.stDownloadButton > button {
        background: rgba(198, 243, 75, 0.12) !important;
        color: #c6f34b !important;
        border: 1px solid #c6f34b !important;
        border-radius: 999px !important;
        font-weight: 700 !important;
        width: 100%;
    }

    /* Čistý panel s výsledkem */
    .result-card {
        background: rgba(8, 20, 17, 0.78);
        border: 1px solid rgba(45, 212, 191, 0.22);
        border-radius: 18px;
        padding: 16px;
        margin-top: 18px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# 2. FUNKCE PRO OŘEZ POZADÍ A 3D GENEROVÁNÍ
# ---------------------------------------------------------
@st.cache_data(show_spinner=False)
def extract_object(image_bytes: bytes, use_rembg: bool) -> Image.Image:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGBA")
    if use_rembg and HAS_REMBG:
        out = rembg_remove(img)
        bbox = out.getbbox()
        return out.crop(bbox) if bbox else out
    return img


def build_relief_mesh(
    rgba_img: Image.Image,
    res: int = 110,
    width_mm: float = 80.0,
    height_mm: float = 6.0,
    base_mm: float = 1.5,
    invert: bool = True,
    smooth: bool = True,
) -> trimesh.Trimesh:
    s = res / max(rgba_img.size)
    w, h = max(20, int(rgba_img.size[0] * s)), max(20, int(rgba_img.size[1] * s))
    img = rgba_img.resize((w, h), Image.Resampling.LANCZOS)

    alpha = np.asarray(img)[:, :, 3]
    mask = alpha >= 128 if np.any(alpha < 250) else np.ones((h, w), dtype=bool)

    gray = img.convert("L")
    if smooth:
        gray = gray.filter(ImageFilter.GaussianBlur(radius=0.8))

    lum = np.asarray(gray, dtype=np.float32) / 255.0
    if invert:
        lum = 1.0 - lum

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

    mesh = trimesh.Trimesh(vertices=verts, faces=np.array(faces), process=True)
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
                opacity=0.96,
                lighting=dict(ambient=0.45, diffuse=0.85, roughness=0.35, specular=0.4),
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

# Spodní ovládací lišta jako na Meshy AI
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
        height_mm = st.slider("Výška reliéfu (mm)", 1.0, 15.0, 6.0, 0.5)
        base_mm = st.slider("Podstava (mm)", 0.5, 5.0, 1.5, 0.5)
        invert = st.checkbox("Invertovat výšku (pro černý objekt)", value=True)
        smooth = st.checkbox("Vyhladit povrch", value=True)
        use_rembg = st.checkbox("AI ořez pozadí", value=HAS_REMBG, disabled=not HAS_REMBG)
with c_btn:
    generate = st.button("Generovat →")

res_map = {"Střední detail": 80, "Vysoká detailnost": 120, "Ultra detail": 160}

# ---------------------------------------------------------
# 4. ZPRACOVÁNÍ A 3D VÝSLEDEK
# ---------------------------------------------------------
if uploaded is not None:
    raw = uploaded.getvalue()
    preview_col1, preview_col2 = st.columns([1, 1.4], gap="medium")

    with preview_col1:
        st.image(raw, caption="Nahraný obrázek", use_container_width=True)

    with preview_col2:
        if generate:
            if mode.startswith("✨"):
                with st.spinner("Vyřezávám objekt a tvořím 3D model..."):
                    obj_img = extract_object(raw, use_rembg)
                    mesh = build_relief_mesh(
                        obj_img,
                        res=res_map[detail_choice],
                        width_mm=float(width_mm),
                        height_mm=float(height_mm),
                        base_mm=float(base_mm),
                        invert=invert,
                        smooth=smooth,
                    )
                    stl_buf = io.BytesIO()
                    mesh.export(stl_buf, file_type="stl")
                    obj_buf = io.BytesIO()
                    mesh.export(obj_buf, file_type="obj")

                st.plotly_chart(render_3d(mesh), use_container_width=True)
                st.caption(f"Hotovo • {len(mesh.faces):,} trojúhelníků • šířka {width_mm} mm")

                d1, d2 = st.columns(2)
                with d1:
                    st.download_button("⬇️ Stáhnout STL", stl_buf.getvalue(), "model.stl", "application/octet-stream")
                with d2:
                    st.download_button("⬇️ Stáhnout OBJ", obj_buf.getvalue(), "model.obj", "text/plain")
            else:
                try:
                    from gradio_client import Client, handle_file

                    with st.spinner("AI generuje 3D objekt ze všech stran (30–60 s)..."):
                        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                            tmp.write(raw)
                            tmp_path = tmp.name

                        client = Client("stabilityai/TripoSR")
                        result = client.predict(handle_file(tmp_path), True, 0.85, api_name="/generate")
                        os.remove(tmp_path)

                    model_path = result[1] if isinstance(result, (list, tuple)) and len(result) > 1 else result
                    mesh = trimesh.load(model_path, force="mesh")
                    stl_buf = io.BytesIO()
                    mesh.export(stl_buf, file_type="stl")

                    st.plotly_chart(render_3d(mesh), use_container_width=True)
                    st.download_button("⬇️ Stáhnout AI STL", stl_buf.getvalue(), "ai_model.stl", "application/octet-stream")
                except Exception as e:
                    st.error(f"Veřejný AI server je teď přetížený: {e}")
        else:
            st.markdown(
                '<div class="result-card" style="text-align:center;color:#94a3b8;padding:60px 20px;">'
                'Klikni na zelené tlačítko <b>Generovat →</b> a tady se objeví tvůj 3D model.'
                '</div>',
                unsafe_allow_html=True,
            )
