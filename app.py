import streamlit as st
from PIL import Image
import numpy as np
import trimesh
import plotly.graph_objects as go
import tempfile
import os
import io

st.set_page_config(page_title="Photo to STL", page_icon="🧊", layout="wide")

st.title("Photo to STL")
st.caption("Vyfoť objekt nebo nahraj fotku a vytvoř 3D model (.STL) připravený pro 3D tisk.")

# Funkce pro interaktivní 3D náhled přímo v prohlížeči (Plotly)
def show_3d_preview(mesh: trimesh.Trimesh):
    preview_mesh = mesh
    if len(mesh.faces) > 25000:
        try:
            preview_mesh = mesh.simplify_quadric_decimation(25000)
        except Exception:
            pass

    x, y, z = preview_mesh.vertices.T
    i, j, k = preview_mesh.faces.T

    fig = go.Figure(
        data=[
            go.Mesh3d(
                x=x, y=y, z=z,
                i=i, j=j, k=k,
                color="#3b82f6",
                opacity=1.0,
                flatshading=False,
                lighting=dict(ambient=0.4, diffuse=0.8, specular=0.3, roughness=0.5),
            )
        ]
    )
    fig.update_layout(
        scene=dict(
            aspectmode="data",
            xaxis=dict(title="X (mm)"),
            yaxis=dict(title="Y (mm)"),
            zaxis=dict(title="Z (mm)"),
        ),
        margin=dict(l=0, r=0, b=0, t=0),
        height=420,
    )
    st.plotly_chart(fig, use_container_width=True)

# Funkce pro lokální převod fotky na 3D reliéf (vodotěsné STL)
def image_to_relief_stl(img: Image.Image, width_mm: float = 80.0, max_height_mm: float = 5.0, base_mm: float = 2.0, resolution: int = 120):
    gray = img.convert("L")
    w, h = gray.size
    aspect = h / w
    nx = resolution
    ny = max(10, int(resolution * aspect))
    gray = gray.resize((nx, ny), Image.Resampling.LANCZOS)

    z_map = (np.array(gray, dtype=np.float32) / 255.0) * max_height_mm + base_mm
    xs = np.linspace(0, width_mm, nx)
    ys = np.linspace(0, width_mm * aspect, ny)
    xx, yy = np.meshgrid(xs, ys)

    top_verts = np.column_stack((xx.ravel(), yy.ravel(), z_map.ravel()))
    bot_verts = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(nx * ny)))
    verts = np.vstack((top_verts, bot_verts))

    n_top = nx * ny
    faces = []

    def idx(r, c):
        return r * nx + c

    for r in range(ny - 1):
        for c in range(nx - 1):
            a, b = idx(r, c), idx(r, c + 1)
            d, e = idx(r + 1, c), idx(r + 1, c + 1)
            faces.append([a, e, b])
            faces.append([a, d, e])
            faces.append([n_top + a, n_top + b, n_top + e])
            faces.append([n_top + a, n_top + e, n_top + d])

    for c in range(nx - 1):
        t1, t2 = idx(0, c), idx(0, c + 1)
        b1, b2 = n_top + t1, n_top + t2
        faces.extend([[t1, t2, b2], [t1, b2, b1]])

        t1, t2 = idx(ny - 1, c), idx(ny - 1, c + 1)
        b1, b2 = n_top + t1, n_top + t2
        faces.extend([[t1, b2, t2], [t1, b1, b2]])

    for r in range(ny - 1):
        t1, t2 = idx(r, 0), idx(r + 1, 0)
        b1, b2 = n_top + t1, n_top + t2
        faces.extend([[t1, b2, t2], [t1, b1, b2]])

        t1, t2 = idx(r, nx - 1), idx(r + 1, nx - 1)
        b1, b2 = n_top + t1, n_top + t2
        faces.extend([[t1, t2, b2], [t1, b2, b1]])

    mesh = trimesh.Trimesh(vertices=verts, faces=np.array(faces), process=True)
    mesh.fix_normals()
    return mesh

# --- OVLÁDACÍ ROZHRANÍ ---
mode = st.radio(
    "Zvol způsob převodu:",
    ["Lokální 3D reliéf / litofánie (rychlý, bez AI serveru)", "AI 3D objekt (TripoSR přes internet)"],
    horizontal=True
)

input_type = st.radio(
    "Jak chceš fotku dodat?",
    ["Nahrát ze zařízení", "Vyfotit kamerou (mobil / webcam)"],
    horizontal=True
)

image = None
if input_type == "Nahrát ze zařízení":
    uploaded_file = st.file_uploader("Nahraj fotku (JPG / PNG)", type=["jpg", "jpeg", "png"])
    if uploaded_file:
        image = Image.open(uploaded_file)
else:
    camera_file = st.camera_input("Vyfoť objekt")
    if camera_file:
        image = Image.open(camera_file)

if image is not None:
    col1, col2 = st.columns([1, 1])

    with col1:
        st.image(image, caption="Vstupní fotka", use_container_width=True)

    with col2:
        st.subheader("Nastavení tisku")
        target_size = st.slider("Velikost / šířka modelu (mm)", 30, 180, 80)

        if mode.startswith("Lokální"):
            max_relief = st.slider("Výška reliéfu (mm)", 1.0, 15.0, 5.0, step=0.5)
            base_thick = st.slider("Tloušťka podstavy (mm)", 1.0, 5.0, 2.0,
