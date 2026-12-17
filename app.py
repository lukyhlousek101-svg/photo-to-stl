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
    page_title="Photo to STL | Pro 3D Generátor",
    page_icon="🧊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at 15% 15%, #19223c 0%, #0c101b 50%, #06080e 100%);
        color: #f1f5f9;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .block-container {
        max-width: 1180px;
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
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.38);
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
        font-size: 1.04rem;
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
        transition: transform 0.15s ease, opacity 0.15s ease !important;
    }
    div.stButton > button:hover, div.stDownloadButton > button:hover {
        transform: translateY(-2px);
        opacity: 0.95;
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
# 2. AI ODSTRANĚNÍ POZADÍ (rembg) S CACHEOVÁNÍM
# ---------------------------------------------------------
@st.cache_data(show_spinner=False)
def cut_out_object(image_bytes: bytes) -> Image.Image:
    """Vyřízne z fotky pouze hlavní objekt pomocí AI (rembg)."""
    from rembg import remove

    input_img = Image.open(io.BytesIO(image_bytes)).convert("RGBA")
    output_img = remove(input_img)

    # Ořízne prázdné průhledné okraje kolem objektu (tight crop)
    bbox = output_img.getbbox()
    if bbox:
        output_img = output_img.crop(bbox)
    return output_img


# ---------------------------------------------------------
# 3. GENEROVÁNÍ ČISTÉHO 3D MODELU JEN Z OBJEKTU (BEZ POZADÍ)
# ---------------------------------------------------------
def rgba_object_to_stl_mesh(
    rgba_image: Image.Image,
    max_res: int = 120,
    width_mm: float = 80.0,
    max_height_mm: float = 6.0,
    base_thick_mm: float = 1.5,
    invert: bool = False,
    alpha_cutoff: int = 128,
) -> trimesh.Trimesh:
    """
    Vytvoří 3D reliéf POUZE z neprůhledných pixelů vyříznutého objektu.
    Okolí/pozadí neexistuje — nevzniká žádná obdélníková deska.
    """
    w, h = rgba_image.size
    scale = max_res / max(w, h)
    new_w = max(20, int(w * scale))
    new_h = max(20, int(h * scale))
    resized = rgba_image.resize((new_w, new_h), Image.Resampling.LANCZOS)

    rgba_arr = np.asarray(resized, dtype=np.float32)
    alpha = rgba_arr[:, :, 3]
    mask = alpha >= alpha_cutoff

    if not np.any(mask):
        mask[:, :] = True  # pojistka, kdyby obrázek neměl alfu

    # Převod RGB na stupně šedi jen pro výškovou mapu objektu
    gray = resized.convert("L")
    lum = np.asarray(gray, dtype=np.float32) / 255.0

    # Normalizace jasu jen uvnitř objektu, aby měl pěknou plastičnost
    obj_vals = lum[mask]
    vmin, vmax = float(obj_vals.min()), float(obj_vals.max())
    if vmax - vmin > 1e-4:
        lum_norm = np.clip((lum - vmin) / (vmax - vmin), 0.0, 1.0)
    else:
        lum_norm = lum

    if invert:
        lum_norm = 1.0 - lum_norm

    z_top = base_thick_mm + lum_norm * max_height_mm

    height_mm = width_mm * (new_h / new_w)
    xs = np.linspace(0, width_mm, new_w)
    ys = np.linspace(height_mm, 0, new_h)
    X, Y = np.meshgrid(xs, ys)

    # Indexování pouze aktivních bodů objektu
    n_pts = new_w * new_h
    top_verts = np.column_stack([X.ravel(), Y.ravel(), z_top.ravel()])
    bot_verts = np.column_stack([X.ravel(), Y.ravel(), np.zeros(n_pts, dtype=np.float32)])
    verts = np.vstack([top_verts, bot_verts])

    def idx(r, c, bottom=False):
        return (n_pts if bottom else 0) + r * new_w + c

    # Rozhodneme, které buňky mřížky patří objektu
    cell_active = np.zeros((new_h - 1, new_w - 1), dtype=bool)
    for r in range(new_h - 1):
        for c in range(new_w - 1):
            if mask[r, c] and mask[r, c + 1] and mask[r + 1, c] and mask[r + 1, c + 1]:
                cell_active[r, c] = True

    faces = []
    for r in range(new_h - 1):
        for c in range(new_w - 1):
            if not cell_active[r, c]:
                continue

            t00, t01 = idx(r, c), idx(r, c + 1)
            t10, t11 = idx(r + 1, c), idx(r + 1, c + 1)
            b00, b01 = idx(r, c, True), idx(r, c + 1, True)
            b10, b11 = idx(r + 1, c, True), idx(r + 1, c + 1, True)

            # Horní plocha
            faces.append([t00, t10, t01])
            faces.append([t01, t10, t11])
            # Spodní rovná plocha
            faces.append([b00, b01, b10])
            faces.append([b01, b11, b10])

            # Uzavření bočních stěn přesně po obrysu objektu
            # Horní hrana buňky
            if r == 0 or not cell_active[r - 1, c]:
                faces.append([t00, t01, b00])
                faces.append([t01, b01, b00])
            # Dolní hrana buňky
            if r == new_h - 2 or not cell_active[r + 1, c]:
                faces.append([t10, b10, t11])
                faces.append([t11, b10, b11])
            # Levá hrana buňky
            if c == 0 or not cell_active[r, c - 1]:
                faces.append([t00, b00, t10])
                faces.append([t10, b00, b10])
            # Pravá hrana buňky
            if c == new_w - 2 or not cell_active[r, c + 1]:
                faces.append([t01, t11, b01])
                faces.append([t11, b11, b01])

    mesh = trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int64), process=True)
    # Odstraní nepoužité vrcholy z okolí (pozadí)
    mesh.remove_unreferenced_vertices()
    return mesh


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
                opacity=0.98,
                flatshading=False,
                lighting=dict(ambient=0.42, diffuse=0.85, roughness=0.32, specular=0.4),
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


def mesh_to_stl_bytes(mesh: trimesh.Trimesh) -> bytes:
    buffer = io.BytesIO()
    mesh.export(buffer, file_type="stl")
    return buffer.getvalue()


# ---------------------------------------------------------
# 4. HLAVIČKA A OVLÁDÁNÍ
# ---------------------------------------------------------
st.markdown(
    """
    <div class="hero-box">
        <h1 class="hero-title">🧊 Photo to STL</h1>
        <p class="hero-subtitle">AI automaticky vyřízne pozadí z jakékoli fotky a vygeneruje čistý 3D model jen ze samotného objektu.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

top_c1, top_c2 = st.columns(2)
with top_c1:
    mode = st.radio(
        "1️⃣ Způsob převodu:",
        [
            "⚡ Vyříznutý 3D reliéf (rychlý, vždy bez pozadí)",
            "🤖 AI 3D objekt (TripoSR — plné 3D ze všech stran)",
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
# 5. HLAVNÍ OBSAH
# ---------------------------------------------------------
if uploaded is not None:
    raw_bytes = uploaded.getvalue()
    orig_image = Image.open(io.BytesIO(raw_bytes))

    left_col, right_col = st.columns([1, 1.25], gap="large")

    # Automatický AI výřez pozadí hned po nahrání
    with st.spinner("✂️ AI odstraňuje pozadí a hledá jen samotný objekt..."):
        try:
            cutout_img = cut_out_object(raw_bytes)
            cutout_ok = True
        except Exception as e:
            cutout_ok = False
            cutout_err = str(e)
            cutout_img = orig_image.convert("RGBA")

    generate_btn = False
    width_mm = 80
    max_height = 6.0
    base_thick = 1.5
    detail = 120
    invert = False

    with left_col:
        img_tab1, img_tab2 = st.tabs(["✂️ Vyříznutý objekt (jde do 3D)", "🖼️ Původní fotka"])
        with img_tab1:
            if cutout_ok:
                st.image(cutout_img, use_container_width=True)
            else:
                st.warning(f"AI výřez se nepodařil ({cutout_err}). Zkontroluj, že máš v requirements.txt `rembg` a `onnxruntime`.")
                st.image(orig_image, use_container_width=True)
        with img_tab2:
            st.image(orig_image, use_container_width=True)

        if mode.startswith("⚡"):
            st.markdown('<div class="panel-title" style="margin-top:14px;">⚙️ Nastavení 3D modelu</div>', unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1:
                width_mm = st.slider("Šířka objektu (mm)", 30, 180, 80, step=5)
                max_height = st.slider("Výška detailů (mm)", 1.0, 15.0, 6.0, step=0.5)
            with c2:
                base_thick = st.slider("Spodní podstava (mm)", 0.5, 6.0, 1.5, step=0.5)
                detail = st.slider("Rozlišení / detail", 60, 180, 120, step=10)

            invert = st.checkbox(
                "🔄 Invertovat výšku (pro černý objekt — tmavá místa vystoupí nahoru)",
                value=True,
            )
            generate_btn = st.button("🚀 Vygenerovat čistý 3D model (.STL)")
        else:
            st.info(
                "AI režim **TripoSR** pošle už vyříznutý objekt na bezplatný server a pokusí se vymodelovat "
                "plnohodnotný 3D tvar ze všech stran (trvá 30–60 s)."
            )
            generate_btn = st.button("🤖 Vygenerovat AI 3D objekt (.STL)")

    with right_col:
        st.markdown('<div class="panel-title">🧊 3D Náhled a stažení</div>', unsafe_allow_html=True)

        if generate_btn:
            if mode.startswith("⚡"):
                with st.spinner("Tvořím 3D model přesně po obrysu objektu..."):
                    mesh = rgba_object_to_stl_mesh(
                        rgba_image=cutout_img,
                        max_res=detail,
                        width_mm=float(width_mm),
                        max_height_mm=float(max_height),
                        base_thick_mm=float(base_thick),
                        invert=invert,
                    )
                    stl_bytes = mesh_to_stl_bytes(mesh)

                st.success(f"Hotovo! Čistý model bez pozadí má {len(mesh.faces):,} trojúhelníků.")
                st.plotly_chart(plot_mesh_plotly(mesh), use_container_width=True)
                st.download_button(
                    label="⬇️ Stáhnout STL soubor",
                    data=stl_bytes,
                    file_name="object_only_3d.stl",
                    mime="application/octet-stream",
                )
            else:
                try:
                    from gradio_client import Client, handle_file

                    with st.spinner("AI modeluje plnohodnotný 3D objekt ze všech stran..."):
                        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                            cutout_img.save(tmp.name)
                            tmp_path = tmp.name

                        client = Client("stabilityai/TripoSR")
                        result = client.predict(
                            handle_file(tmp_path),
                            False,  # pozadí už jsme odstranili přes rembg
                            0.85,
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
                        file_name="ai_3d_object.stl",
                        mime="application/octet-stream",
                    )
                except Exception as e:
                    st.error(f"Veřejný AI server teď neodpověděl nebo je přetížený: {e}")
        else:
            st.markdown(
                """
                <div class="panel-box" style="text-align:center; color:#94a3b8; padding: 80px 24px;">
                    <div style="font-size:2.4rem; margin-bottom:10px;">🧊</div>
                    Zkontroluj vlevo záložku <b>Vyříznutý objekt</b> a klikni na <b>Vygenerovat</b>.<br>
                    Tady se ti zobrazí čistý 3D model bez jakéhokoli pozadí.
                </div>
                """,
                unsafe_allow_html=True,
            )
else:
    st.markdown(
        """
        <div class="panel-box" style="text-align:center; color:#94a3b8; padding: 48px 24px;">
            👆 Nahraj jakoukoli fotku (i se složitým pozadím) a AI sama vyřízne jen samotný objekt.
        </div>
        """,
        unsafe_allow_html=True,
    )
