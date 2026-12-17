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
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    /* Gradientové pozadí celé aplikace */
    .stApp {
        background: radial-gradient(circle at 15% 20%, #1a2342 0%, #0d111d 45%, #07090f 100%);
        color: #f1f5f9;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Zkrášlení hlavního nadpisu */
    .hero-box {
        background: linear-gradient(135deg, rgba(56, 189, 248, 0.14), rgba(139, 92, 246, 0.14));
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 20px;
        padding: 28px 24px;
        margin-bottom: 24px;
        text-align: center;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
    }
    .hero-title {
        font-size: 2.6rem;
        font-weight: 800;
        background: linear-gradient(90deg, #38bdf8, #a78bfa, #f472b6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .hero-subtitle {
        color: #cbd5e1;
        font-size: 1.05rem;
        margin-top: 8px;
        margin-bottom: 0;
    }

    /* Karty pro ovládání */
    .card {
        background: rgba(15, 23, 42, 0.68);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 16px;
        padding: 18px 20px;
        margin-bottom: 16px;
        backdrop-filter: blur(8px);
    }

    /* Tlačítka */
    div.stButton > button, div.stDownloadButton > button {
        background: linear-gradient(90deg, #0ea5e9, #8b5cf6) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.65rem 1.4rem !important;
        font-weight: 700 !important;
        width: 100%;
        box-shadow: 0 4px 18px rgba(139, 92, 246, 0.35) !important;
        transition: transform 0.15s ease, opacity 0.15s ease !important;
    }
    div.stButton > button:hover, div.stDownloadButton > button:hover {
        transform: translateY(-2px);
        opacity: 0.95;
    }

    /* File uploader */
    [data-testid="stFileUploader"] {
        background: rgba(30, 41, 59, 0.55);
        border: 1px dashed rgba(56, 189, 248, 0.5);
        border-radius: 14px;
        padding: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# 2. POMOCNÉ FUNKCE PRO GENEROVÁNÍ 3D MODELU (.STL)
# ---------------------------------------------------------
def image_to_relief_mesh(
    image: Image.Image,
    max_res: int = 120,
    width_mm: float = 80.0,
    max_height_mm: float = 6.0,
    base_thick_mm: float = 2.0,
    invert: bool = False,
) -> trimesh.Trimesh:
    """Převede fotku na uzavřený 3D reliéf / litofánii vhodnou pro 3D tisk."""
    gray = image.convert("L")
    w, h = gray.size
    scale = max_res / max(w, h)
    new_w = max(16, int(w * scale))
    new_h = max(16, int(h * scale))
    gray = gray.resize((new_w, new_h), Image.Resampling.LANCZOS)

    arr = np.asarray(gray, dtype=np.float32) / 255.0
    if invert:
        arr = 1.0 - arr  # Tmavší místa budou silnější (ideální pro litofánii)

    # Výška vrchní plochy v mm
    z_top = base_thick_mm + arr * max_height_mm

    # Přepočet rozměrů na mm
    height_mm = width_mm * (new_h / new_w)
    xs = np.linspace(0, width_mm, new_w)
    ys = np.linspace(height_mm, 0, new_h)  # Obrácení osy Y, aby model nebyl vzhůru nohama
    X, Y = np.meshgrid(xs, ys)

    # Vrcholy (horní plocha + spodní rovná základna)
    n_pts = new_w * new_h
    top_verts = np.column_stack([X.ravel(), Y.ravel(), z_top.ravel()])
    bot_verts = np.column_stack([X.ravel(), Y.ravel(), np.zeros(n_pts, dtype=np.float32)])
    verts = np.vstack([top_verts, bot_verts])

    faces = []

    def idx(r, c, bottom=False):
        return (n_pts if bottom else 0) + r * new_w + c

    # Horní a spodní plocha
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

    # Boční stěny (aby byl model vodotěsný / watertight)
    for c in range(new_w - 1):
        # Horní okraj
        faces.append([idx(0, c), idx(0, c + 1), idx(0, c, True)])
        faces.append([idx(0, c + 1), idx(0, c + 1, True), idx(0, c, True)])
        # Dolní okraj
        faces.append([idx(new_h - 1, c), idx(new_h - 1, c, True), idx(new_h - 1, c + 1)])
        faces.append([idx(new_h - 1, c + 1), idx(new_h - 1, c, True), idx(new_h - 1, c + 1, True)])

    for r in range(new_h - 1):
        # Levý okraj
        faces.append([idx(r, 0), idx(r, 0, True), idx(r + 1, 0)])
        faces.append([idx(r + 1, 0), idx(r, 0, True), idx(r + 1, 0, True)])
        # Pravý okraj
        faces.append([idx(r, new_w - 1), idx(r + 1, new_w - 1), idx(r, new_w - 1, True)])
        faces.append([idx(r + 1, new_w - 1), idx(r + 1, new_w - 1, True), idx(r, new_w - 1, True)])

    mesh = trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int64), process=True)
    return mesh


def plot_mesh_plotly(mesh: trimesh.Trimesh) -> go.Figure:
    """Vykreslí interaktivní 3D náhled modelu v prohlížeči."""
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
                opacity=0.95,
                flatshading=False,
                lighting=dict(ambient=0.45, diffuse=0.8, roughness=0.4, specular=0.3),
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
        height=420,
    )
    return fig


def mesh_to_stl_bytes(mesh: trimesh.Trimesh) -> bytes:
    """Exportuje 3D mesh do binárního STL pro stažení."""
    buffer = io.BytesIO()
    mesh.export(buffer, file_type="stl")
    return buffer.getvalue()


# ---------------------------------------------------------
# 3. HLAVIČKA APLIKACE
# ---------------------------------------------------------
st.markdown(
    """
    <div class="hero-box">
        <h1 class="hero-title">🧊 Photo to STL</h1>
        <p class="hero-subtitle">Nahraj fotku nebo ji vyfoť a během pár sekund z ní vytvoř 3D model připravený pro 3D tisk.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# 4. VÝBĚR REŽIMU A VSTUPU
# ---------------------------------------------------------
mode = st.radio(
    "Zvol způsob převodu:",
    [
        "⚡ Lokální 3D reliéf / litofánie (rychlý, 100% spolehlivý)",
        "🤖 AI 3D objekt (TripoSR přes internet)",
    ],
    horizontal=True,
)

input_type = st.radio(
    "Jak chceš fotku dodat?",
    ["📁 Nahrát ze zařízení", "📷 Vyfotit kamerou (mobil / webcam)"],
    horizontal=True,
)

uploaded = None
if input_type.startswith("📁"):
    uploaded = st.file_uploader("Nahraj fotku (JPG / PNG)", type=["jpg", "jpeg", "png"])
else:
    uploaded = st.camera_input("Vyfoť objekt")

# ---------------------------------------------------------
# 5. ZPRACOVÁNÍ A GENEROVÁNÍ
# ---------------------------------------------------------
if uploaded is not None:
    image = Image.open(uploaded)
    st.image(image, caption="Vybraný obrázek", use_container_width=True)

    # --- REŽIM 1: LOKÁLNÍ 3D RELIÉF ---
    if mode.startswith("⚡"):
        st.markdown("### ⚙️ Nastavení 3D modelu")
        col1, col2 = st.columns(2)
        with col1:
            width_mm = st.slider("Šířka modelu (mm)", 30, 180, 80, step=5)
            max_height = st.slider("Výška reliéfu (mm)", 1.0, 15.0, 5.0, step=0.5)
        with col2:
            base_thick = st.slider("Tloušťka podstavy (mm)", 1.0, 5.0, 2.0, step=0.5)
            detail = st.slider("Rozlišení / detail", 60, 180, 110, step=10)

        invert = st.checkbox(
            "Invertovat výšku (Litofánie — tmavá místa jsou silnější, ideální proti světlu)",
            value=False,
        )

        if st.button("🚀 Vygenerovat 3D model (.STL)"):
            with st.spinner("Vytvářím 3D model..."):
                mesh = image_to_relief_mesh(
                    image=image,
                    max_res=detail,
                    width_mm=float(width_mm),
                    max_height_mm=float(max_height),
                    base_thick_mm=float(base_thick),
                    invert=invert,
                )
                stl_bytes = mesh_to_stl_bytes(mesh)

            st.success(f"Hotovo! Model má {len(mesh.faces):,} trojúhelníků a je připravený k tisku.")
            st.plotly_chart(plot_mesh_plotly(mesh), use_container_width=True)

            st.download_button(
                label="⬇️ Stáhnout STL soubor",
                data=stl_bytes,
                file_name="photo_to_stl_model.stl",
                mime="application/octet-stream",
            )

    # --- REŽIM 2: AI 3D OBJEKT (TripoSR) ---
    else:
        st.info(
            "Tento režim pošle fotku na bezplatný veřejný AI server (TripoSR). "
            "Pokud bude server zrovna přetížený, zkus to později nebo přepni na lokální 3D reliéf."
        )
        if st.button("🤖 Vygenerovat AI 3D objekt"):
            try:
                from gradio_client import Client, handle_file

                with st.spinner("Připojuji se k AI serveru a generuji 3D objekt (může trvat 30–60 s)..."):
                    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                        image.save(tmp.name)
                        tmp_path = tmp.name

                    client = Client("stabilityai/TripoSR")
                    result = client.predict(
                        handle_file(tmp_path),
                        True,   # remove background
                        0.85,   # foreground ratio
                        api_name="/generate",
                    )
                    os.remove(tmp_path)

                model_path = result[1] if isinstance(result, (list, tuple)) and len(result) > 1 else result
                mesh = trimesh.load(model_path, force="mesh")
                stl_bytes = mesh_to_stl_bytes(mesh)

                st.success("AI 3D objekt je hotový!")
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
        <div class="card" style="text-align:center; color:#94a3b8;">
            👆 Nahraj jakoukoli fotku (JPG / PNG) nebo přepni na kameru a objeví se ti nastavení + tlačítko pro generování 3D modelu.
        </div>
        """,
        unsafe_allow_html=True,
    )
