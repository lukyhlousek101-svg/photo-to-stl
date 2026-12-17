import io
import os
import tempfile
import numpy as np
from PIL import Image
import streamlit as st
import trimesh
import plotly.graph_objects as go

# ---------------------------------------------------------
# 1. NASTAVENÍ STRÁNKY A MODERNÍ VZHLED (CSS)
# ---------------------------------------------------------
st.set_page_config(
    page_title="Photo to STL | 3D Generátor",
    page_icon="🧊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at 12% 15%, #19223c 0%, #0d111d 48%, #07090f 100%);
        color: #f1f5f9;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .block-container {
        max-width: 1120px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    .hero-box {
        background: linear-gradient(135deg, rgba(56, 189, 248, 0.14), rgba(139, 92, 246, 0.14));
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 20px;
        padding: 24px 28px;
        margin-bottom: 24px;
        text-align: center;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
    }
    .hero-title {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(90deg, #38bdf8, #a78bfa, #f472b6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .hero-subtitle {
        color: #cbd5e1;
        font-size: 1.02rem;
        margin-top: 6px;
        margin-bottom: 0;
    }
    .panel-box {
        background: rgba(15, 23, 42, 0.65);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 16px;
        padding: 18px 20px;
        margin-bottom: 16px;
        backdrop-filter: blur(8px);
    }
    .panel-title {
        font-size: 1.08rem;
        font-weight: 700;
        color: #e2e8f0;
        margin-bottom: 10px;
    }
    div.stButton > button, div.stDownloadButton > button {
        background: linear-gradient(90deg, #0ea5e9, #8b5cf6) !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.72rem 1.4rem !important;
        font-weight: 700 !important;
        width: 100%;
        box-shadow: 0 4px 18px rgba(139, 92, 246, 0.35) !important;
    }
    [data-testid="stFileUploader"] {
        background: rgba(30, 41, 59, 0.5);
        border: 1px dashed rgba(56, 189, 248, 0.45);
        border-radius: 14px;
        padding: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# 2. POMOCNÉ FUNKCE (OŘEZ POZADÍ + 3D MODEL)
# ---------------------------------------------------------
def remove_simple_background(image: Image.Image, threshold: int = 38) -> np.ndarray:
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    h, w, _ = rgb.shape
    pad = max(2, min(h, w) // 25)
    corners = np.concatenate(
        [
            rgb[:pad, :pad].reshape(-1, 3),
            rgb[:pad, -pad:].reshape(-1, 3),
            rgb[-pad:, :pad].reshape(-1, 3),
            rgb[-pad:, -pad:].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_color = np.median(corners, axis=0)
    dist = np.linalg.norm(rgb - bg_color, axis=2)
    return dist > threshold


def image_to_relief_mesh(
    image: Image.Image,
    max_res: int = 110,
    width_mm: float = 80.0,
    max_height_mm: float = 5.5,
    base_thick_mm: float = 1.5,
    invert: bool = False,
    remove_bg: bool = True,
    bg_threshold: int = 38,
) -> trimesh.Trimesh:
    w, h = image.size
    scale = max_res / max(w, h)
    new_w = max(16, int(w * scale))
    new_h = max(16, int(h * scale))
    resized = image.resize((new_w, new_h), Image.Resampling.LANCZOS)

    gray = resized.convert("L")
    arr = np.asarray(gray, dtype=np.float32) / 255.0
    if invert:
        arr = 1.0 - arr

    if remove_bg:
        mask = remove_simple_background(resized, threshold=bg_threshold)
        arr = np.where(mask, arr, 0.0)
        z_top = np.where(mask, base_thick_mm + arr * max_height_mm, 0.2)
    else:
        z_top = base_thick_mm + arr * max_height_mm

    height_mm = width_mm * (new_h / new_w)
    xs = np.linspace(0, width_mm, new_w)
    ys = np.linspace(height_mm, 0, new_h)
    X, Y = np.meshgrid(xs, ys)

    n_pts = new_w * new_h
    top_verts = np.column_stack([X.ravel(), Y.ravel(), z_top.ravel()])
    bot_verts = np.column_stack([X.ravel(), Y.ravel(), np.zeros(n_pts, dtype=np.float32)])
    verts = np.vstack([top_verts, bot_verts])

    faces = []

    def idx(r, c, bottom=False):
        return (n_pts if bottom else 0) + r * new_w + c

    for r in range(new_h - 1):
        for c in range(new_w - 1):
            t00, t01 = idx(r, c), idx(r, c + 1)
            t10, t11 = idx(r + 1, c), idx(r + 1, c + 1)
            faces.append([t00, t10, t01])
            faces.append([t01, t10, t11])

            b00, b01 = idx(r, c, True), idx(r, c + 1, True)
            b10, b11 = idx(r + 1, c, True), idx(r + 1, c + 1, True)
            faces.append([b00, b01, b10])
            faces.append([b01, b11, b10])

    for c in range(new_w - 1):
        faces.append([idx(0, c), idx(0, c + 1), idx(0, c, True)])
        faces.append([idx(0, c + 1), idx(0, c + 1, True), idx(0, c, True)])
        faces.append([idx(new_h - 1, c), idx(new_h - 1, c, True), idx(new_h - 1, c + 1)])
        faces.append([idx(new_h - 1, c + 1), idx(new_h - 1, c, True), idx(new_h - 1, c + 1, True)])

    for r in range(new_h - 1):
        faces.append([idx(r, 0), idx(r, 0, True), idx(r + 1, 0)])
        faces.append([idx(r + 1, 0), idx(r, 0, True), idx(r + 1, 0, True)])
        faces.append([idx(r, new_w - 1), idx(r + 1, new_w - 1), idx(r, new_w - 1, True)])
        faces.append([idx(r + 1, new_w - 1), idx(r + 1, new_w - 1, True), idx(r, new_w - 1, True)])

    return trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int64), process=True)


def plot_mesh_plotly(mesh: trimesh.Trimesh) -> go.Figure:
    v = mesh.vertices
    f = mesh.faces
    fig = go.Figure(
        data=[
            go.Mesh3d(
                x=v[:, 0],
                y=v[:, 1],
                z=v[:, 2],
                i=f[:, 0],
                j=f[:, 1],
                k=f[:, 2],
                color="#38bdf8",
                opacity=0.96,
                flatshading=False,
                lighting=dict(ambient=0.45, diffuse=0.82, roughness=0.35, specular=0.35),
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
        height=460,
    )
    return fig


def mesh_to_stl_bytes(mesh: trimesh.Trimesh) -> bytes:
    buffer = io.BytesIO()
    mesh.export(buffer, file_type="stl")
    return buffer.getvalue()


# ---------------------------------------------------------
# 3. HLAVIČKA
# ---------------------------------------------------------
st.markdown(
    """
    <div class="hero-box">
        <h1 class="hero-title">🧊 Photo to STL</h1>
        <p class="hero-subtitle">Nahraj fotku nebo ji vyfoť a získej 3D model bez pozadí, připravený pro 3D tisk.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# 4. VÝBĚR REŽIMU A ZDROJE
# ---------------------------------------------------------
top_c1, top_c2 = st.columns(2)
with top_c1:
    mode = st.radio(
        "1️⃣ Způsob převodu:",
        [
            "⚡ Lokální 3D reliéf (rychlý, 100% spolehlivý)",
            "🤖 AI 3D objekt (TripoSR přes internet)",
        ],
        horizontal=True,
    )
with top_c2:
    input_type = st.radio(
        "2️⃣ Zdroj fotky:",
        ["📁 Nahrát soubor", "📷 Kamera (mobil / webcam)"],
        horizontal=True,
    )

if input_type.startswith("📁"):
    uploaded = st.file_uploader("Nahraj fotku (JPG / PNG)", type=["jpg", "jpeg", "png"])
else:
    uploaded = st.camera_input("Vyfoť objekt")

st.markdown("---")

# ---------------------------------------------------------
# 5. HLAVNÍ OBSAH: VLEVO NASTAVENÍ, VPRAVO 3D NÁHLED
# ---------------------------------------------------------
if uploaded is not None:
    image = Image.open(uploaded)
    left_col, right_col = st.columns([1, 1.2], gap="large")

    # Výchozí hodnoty, aby proměnné vždy existovaly
    generate_btn = False
    remove_bg = True
    bg_threshold = 38
    width_mm = 80
    max_height = 5.5
    base_thick = 1.5
    detail = 110
    invert = False

    with left_col:
        st.markdown('<div class="panel-title">🖼️ Vybraná fotka</div>', unsafe_allow_html=True)
        st.image(image, use_container_width=True)

        if mode.startswith("⚡"):
            st.markdown('<div class="panel-title" style="margin-top:14px;">⚙️ Nastavení modelu</div>', unsafe_allow_html=True)
            remove_bg = st.checkbox("✂️ Odstranit pozadí (nechat jen objekt)", value=True)
            if remove_bg:
                bg_threshold = st.slider("Citlivost ořezu pozadí", 10, 120, 38, step=2)

            c1, c2 = st.columns(2)
            with c1:
                width_mm = st.slider("Šířka (mm)", 30, 180, 80, step=5)
                max_height = st.slider("Výška reliéfu (mm)", 1.0, 15.0, 5.5, step=0.5)
            with c2:
                base_thick = st.slider("Podstava (mm)", 0.5, 5.0, 1.5, step=0.5)
                detail = st.slider("Rozlišení / detail", 60, 180, 110, step=10)

            invert = st.checkbox("🔄 Invertovat výšku (pro litofánii)", value=False)
            generate_btn = st.button("🚀 Vygenerovat 3D model (.STL)")
        else:
            st.info(
                "AI režim **TripoSR** pošle fotku na bezplatný veřejný server. "
                "Když bude server přetížený, zkus to později nebo přepni na lokální 3D reliéf."
            )
            generate_btn = st.button("🤖 Vygenerovat AI 3D objekt (.STL)")

    with right_col:
        st.markdown('<div class="panel-title">🧊 3D Náhled a stažení</div>', unsafe_allow_html=True)

        if generate_btn:
            if mode.startswith("⚡"):
                with st.spinner("Vyřezávám pozadí a generuji 3D model..."):
                    mesh = image_to_relief_mesh(
                        image=image,
                        max_res=detail,
                        width_mm=float(width_mm),
                        max_height_mm=float(max_height),
                        base_thick_mm=float(base_thick),
                        invert=invert,
                        remove_bg=remove_bg,
                        bg_threshold=bg_threshold,
                    )
                    stl_bytes = mesh_to_stl_bytes(mesh)

                st.success(f"Hotovo! Model má {len(mesh.faces):,} trojúhelníků.")
                st.plotly_chart(plot_mesh_plotly(mesh), use_container_width=True)
                st.download_button(
                    label="⬇️ Stáhnout STL soubor",
                    data=stl_bytes,
                    file_name="photo_to_stl_model.stl",
                    mime="application/octet-stream",
                )
            else:
                try:
                    from gradio_client import Client, handle_file

                    with st.spinner("AI odstraňuje pozadí a modeluje 3D objekt..."):
                        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                            image.save(tmp.name)
                            tmp_path = tmp.name

                        client = Client("stabilityai/TripoSR")
                        result = client.predict(
                            handle_file(tmp_path),
                            True,
                            0.85,
                            api_name="/generate",
                        )
                        os.remove(tmp_path)

                    model_path = result[1] if isinstance(result, (list, tuple)) and len(result) > 1 else result
                    mesh = trimesh.load(model_path, force="mesh")
                    stl_bytes = mesh_to_stl_bytes(mesh)

                    st.success("AI 3D objekt bez pozadí je hotový!")
                    st.plotly_chart(plot_mesh_plotly(mesh), use_container_width=True)
                    st.download_button(
                        label="⬇️ Stáhnout AI model (.STL)",
                        data=stl_bytes,
                        file_name="ai_3d_model.stl",
                        mime="application/octet-stream",
                    )
                except Exception as e:
                    st.error(f"Veřejný AI server teď neodpověděl nebo je přetížený: {e}")
        else:
            st.markdown(
                """
                <div class="panel-box" style="text-align:center; color:#94a3b8; padding: 80px 24px;">
                    <div style="font-size:2.4rem; margin-bottom:10px;">🧊</div>
                    Uprav si vlevo nastavení a klikni na <b>Vygenerovat 3D model</b>.<br>
                    Tady se ti hned zobrazí otáčecí 3D náhled a tlačítko pro stažení.
                </div>
                """,
                unsafe_allow_html=True,
            )
else:
    st.markdown(
        """
        <div class="panel-box" style="text-align:center; color:#94a3b8; padding: 48px 24px;">
            👆 Nahraj fotku nebo použij kameru a stránka se rozdělí na přehledné nastavení a 3D náhled.
        </div>
        """,
        unsafe_allow_html=True,
    )
