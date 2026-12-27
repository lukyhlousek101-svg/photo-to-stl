import base64
import io
import os
import tempfile
import time
import cv2
import numpy as np
import requests
from PIL import Image, ImageFilter, ImageOps
import streamlit as st
import trimesh
import plotly.graph_objects as go
from streamlit_cropper import st_cropper

st.set_page_config(
    page_title="Photo to STL Pro | 3D Scanner Studio",
    page_icon="🧊",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
.stApp {
    background: radial-gradient(circle at 50% -10%, #0f362b 0%, #071612 42%, #030706 100%);
    color: #f1f5f9;
    font-family: 'Inter', sans-serif;
}
header[data-testid="stHeader"] {
    background: transparent;
}
.block-container {
    max-width: 1200px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}
.hero-title {
    text-align: center;
    font-size: 2.6rem;
    font-weight: 800;
    color: #fff;
    margin-bottom: 0.2rem;
}
.hero-title span {
    background: linear-gradient(90deg, #2dd4bf, #c6f34b);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero-sub {
    text-align: center;
    color: #94a3b8;
    font-size: 0.95rem;
    margin-bottom: 1.2rem;
}
div[role="radiogroup"] {
    display: flex;
    justify-content: center;
    gap: 6px;
    background: rgba(10, 22, 19, 0.9);
    border: 1px solid rgba(45, 212, 191, 0.25);
    border-radius: 999px;
    padding: 5px;
    width: fit-content;
    margin: 0 auto 1.2rem auto;
}
[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(6, 15, 13, 0.85);
    border: 1px solid rgba(45, 212, 191, 0.22) !important;
    border-radius: 20px !important;
    padding: 18px !important;
}
[data-testid="stFileUploader"] {
    background: #020504;
    border: 1.5px dashed #2dd4bf;
    border-radius: 14px;
    padding: 10px;
}
.slot-label {
    font-size: 0.8rem;
    font-weight: 700;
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
    width: 100%;
    transition: transform 0.15s ease;
}
div.stButton > button:hover {
    transform: translateY(-1px);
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
    margin-bottom: 8px;
}
</style>
""", unsafe_allow_html=True)


def postprocess_mesh(mesh, size_mm=80.0, rot_ai=False, smooth_iters=4):
    m = mesh.copy()
    try:
        m.update_faces(m.nondegenerate_faces())
    except Exception:
        pass
    try:
        m.update_faces(m.unique_faces())
    except Exception:
        pass
    m.remove_unreferenced_vertices()

    if smooth_iters > 0 and len(m.vertices) > 0:
        try:
            trimesh.smoothing.filter_taubin(m, lamb=0.5, nu=-0.53, iterations=smooth_iters)
        except Exception:
            pass

    if rot_ai:
        rot_mat = trimesh.transformations.rotation_matrix(np.radians(90), [1, 0, 0])
        m.apply_transform(rot_mat)

    if len(m.vertices) > 0:
        max_dim = float(np.max(m.extents))
        if max_dim > 1e-5:
            m.apply_scale(size_mm / max_dim)
        b = m.bounds
        shift = [-(b[0][0] + b[1][0]) / 2.0, -(b[0][1] + b[1][1]) / 2.0, -b[0][2]]
        m.apply_translation(shift)
    return m


def keep_largest(mask):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if num_labels <= 1:
        return mask
    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == largest_label


def fill_holes(mask):
    u8 = (mask.astype(np.uint8)) * 255
    h, w = u8.shape
    flood = u8.copy()
    ff_mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 255)
    flood_inv = cv2.bitwise_not(flood)
    filled = u8 | flood_inv
    return filled >= 128


def otsu(g):
    g_u8 = np.clip(g, 0, 255).astype(np.uint8)
    th, _ = cv2.threshold(g_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(th)


def extract_obj(raw, tol=38, invert=True, rem_bg=True, largest=True, fill=True):
    img = Image.open(io.BytesIO(raw)).convert("RGBA")
    rgb = img.convert("RGB")
    w, h = rgb.size
    a = np.asarray(img)[:, :, 3]

    if np.any(a < 240):
        mask = a >= 128
    elif rem_bg:
        g_img = ImageOps.autocontrast(rgb.convert("L"), cutoff=2)
        g_blur = g_img.filter(ImageFilter.GaussianBlur(1.0))
        g = np.asarray(g_blur, dtype=np.float32)

        th = otsu(g)
        ml = (g < th) if invert else (g > th)

        arr = np.asarray(rgb, dtype=np.float32)
        b = max(3, min(h, w) // 20)
        p1 = arr[:b, :].reshape(-1, 3)
        p2 = arr[-b:, :].reshape(-1, 3)
        p3 = arr[:, :b].reshape(-1, 3)
        p4 = arr[:, -b:].reshape(-1, 3)
        brd = np.concatenate((p1, p2, p3, p4), axis=0)

        bg_col = np.median(brd, axis=0)
        mc = np.linalg.norm(arr - bg_col, axis=2) > tol
        mask = ml & mc

        if np.sum(mask) < 0.02 * h * w:
            mask = ml

        u8 = (mask.astype(np.uint8)) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        u8 = cv2.morphologyEx(u8, cv2.MORPH_OPEN, kernel)
        u8 = cv2.morphologyEx(u8, cv2.MORPH_CLOSE, kernel)
        mask = u8 >= 128

        if largest and np.any(mask):
            mask = keep_largest(mask)
        if fill and np.any(mask):
            mask = fill_holes(mask)
    else:
        mask = np.ones((h, w), dtype=bool)

    ys, xs = np.where(mask)
    if len(ys) > 10 and len(xs) > 10:
        y0 = max(0, int(ys.min()) - 2)
        y1 = min(h, int(ys.max()) + 3)
        x0 = max(0, int(xs.min()) - 2)
        x1 = min(w, int(xs.max()) + 3)
        mask = mask[y0:y1, x0:x1]
        img = img.crop((x0, y0, x1, y1))
    return img, mask


def mask_to_square(mask, n):
    h, w = mask.shape
    scale = (n - 6) / max(h, w)
    nw = max(1, int(w * scale))
    nh = max(1, int(h * scale))
    m_u8 = (mask.astype(np.uint8)) * 255
    resized = cv2.resize(m_u8, (nw, nh), interpolation=cv2.INTER_NEAREST)

    canvas = np.zeros((n, n), dtype=np.uint8)
    y0 = (n - nh) // 2
    x0 = (n - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized

    M = cv2.moments(canvas)
    if M["m00"] > 0:
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        dx = (n // 2) - cx
        dy = (n // 2) - cy
        mat = np.float32([[1, 0, dx], [0, 1, dy]])
        canvas = cv2.warpAffine(canvas, mat, (n, n), flags=cv2.INTER_NEAREST, borderValue=0)

    return canvas >= 128


def extract_sharp_frames(video_bytes, num_frames=8):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(video_bytes)
        tmp_path = tmp.name

    cap = cv2.VideoCapture(tmp_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < num_frames:
        cap.release()
        os.unlink(tmp_path)
        raise RuntimeError("Video je příliš krátké pro zvolený počet snímků.")

    seg = max(1, total // num_frames)
    frames_bytes = []

    for i in range(num_frames):
        start = i * seg
        end = min(total, (i + 1) * seg)
        step = max(1, (end - start) // 6)
        best_score = -1.0
        best_frame = None

        for idx in range(start, end, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frm = cap.read()
            if not ok or frm is None:
                continue
            gray = cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY)
            score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if score > best_score:
                best_score = score
                best_frame = frm

        if best_frame is not None:
            rgb = cv2.cvtColor(best_frame, cv2.COLOR_BGR2RGB)
            buf = io.BytesIO()
            Image.fromarray(rgb).save(buf, format="PNG")
            frames_bytes.append(buf.getvalue())

    cap.release()
    os.unlink(tmp_path)
    if not frames_bytes:
        raise RuntimeError("Nepodařilo se z videa načíst žádné snímky.")
    return frames_bytes


def build_visual_hull_angles(
    frames_with_angles,
    vox_res=64,
    size_mm=80.0,
    inv=True,
    tol=38,
    largest=True,
    fill=True,
    smooth_iters=4,
    vote_ratio=0.80
):
    votes = np.zeros((vox_res, vox_res, vox_res), dtype=np.float32)
    coords = np.linspace(-1.0, 1.0, vox_res, dtype=np.float32)
    X, Y = np.meshgrid(coords, coords, indexing="ij")
    first_mask = None
    total_views = len(frames_with_angles)

    for raw, deg in frames_with_angles:
        _, m = extract_obj(raw, tol, inv, True, largest, fill)
        sq = np.flipud(mask_to_square(m, vox_res))
        if first_mask is None:
            first_mask = np.flipud(sq)

        rad = np.radians(deg)
        u = X * np.cos(rad) + Y * np.sin(rad)
        ui = np.clip(((u + 1.0) * 0.5 * (vox_res - 1)).round().astype(np.int32), 0, vox_res - 1)
        proj = sq[:, ui].transpose(1, 2, 0)
        votes += proj.astype(np.float32)

    min_votes = max(1.0, np.floor(total_views * vote_ratio))
    vol = votes >= min_votes

    if not np.any(vol):
        vol = votes >= max(1.0, np.floor(total_views * 0.5))
    if not np.any(vol):
        raise RuntimeError("Průnik pohledů je prázdný. Zkus upravit citlivost pozadí nebo volbu Invertovat.")

    mesh = trimesh.voxel.VoxelGrid(encoding=vol).marching_cubes
    preview_img = Image.fromarray((first_mask * 255).astype(np.uint8))
    return postprocess_mesh(mesh, size_mm=size_mm, rot_ai=False, smooth_iters=smooth_iters), preview_img


def build_relief_mesh(
    raw,
    size_mm=80.0,
    depth_mm=8.0,
    base_mm=1.5,
    inv=True,
    tol=38,
    largest=True,
    fill=True,
    smooth_iters=1
):
    img, mask = extract_obj(raw, tol, inv, True, largest, fill)
    scale = 240 / max(img.size)
    w = max(50, int(img.size[0] * scale))
    h = max(50, int(img.size[1] * scale))

    m_u8 = (mask.astype(np.uint8)) * 255
    rm = cv2.resize(m_u8, (w, h), interpolation=cv2.INTER_NEAREST) >= 128

    gray = img.resize((w, h), Image.Resampling.LANCZOS).convert("L")
    gray = ImageOps.autocontrast(gray, cutoff=2).filter(ImageFilter.UnsharpMask(1.0, 120, 2))
    lum = np.asarray(gray, dtype=np.float32) / 255.0
    lum = cv2.GaussianBlur(lum, (3, 3), 0.7)
    if inv:
        lum = 1.0 - lum

    z_top = base_mm + np.power(np.clip(lum, 0.0, 1.0), 0.8) * depth_mm
    z_bot = np.zeros_like(z_top)

    xs = np.linspace(0, size_mm * (w / max(w, h)), w)
    ys = np.linspace(size_mm * (h / max(w, h)), 0, h)
    X, Y = np.meshgrid(xs, ys)

    v_top = np.column_stack((X.ravel(), Y.ravel(), z_top.ravel()))
    v_bot = np.column_stack((X.ravel(), Y.ravel(), z_bot.ravel()))
    verts = np.vstack((v_top, v_bot))

    n = w * h
    ri, ci = np.meshgrid(np.arange(h - 1), np.arange(w - 1), indexing="ij")
    act = rm[:-1, :-1] & rm[:-1, 1:] & rm[1:, :-1] & rm[1:, 1:]
    r = ri[act]
    c = ci[act]

    t00 = r * w + c
    t01 = t00 + 1
    t10 = t00 + w
    t11 = t10 + 1
    b00 = t00 + n
    b01 = t01 + n
    b10 = t10 + n
    b11 = t11 + n

    ft = np.vstack((np.column_stack((t00, t10, t01)), np.column_stack((t01, t10, t11))))
    fb = np.vstack((np.column_stack((b00, b01, b10)), np.column_stack((b01, b11, b10))))
    pa = np.pad(act, 1, constant_values=False)

    def make_wall(cnd, a, b, c_, d):
        rr = ri[cnd]
        cc = ci[cnd]
        if len(rr) == 0:
            return np.empty((0, 3), dtype=np.int64)
        bx = rr * w + cc
        return np.vstack((np.column_stack((bx + a, bx + b, bx + c_)), np.column_stack((bx + b, bx + d, bx + c_))))

    w1 = make_wall(act & ~pa[:-2, 1:-1], 0, 1, n, n + 1)
    w2 = make_wall(act & ~pa[2:, 1:-1], w, w + n, w + 1, w + n + 1)
    w3 = make_wall(act & ~pa[1:-1, :-2], 0, n, w, w + n)
    w4 = make_wall(act & ~pa[1:-1, 2:], 1, w + 1, n + 1, w + n + 1)

    faces = np.vstack((ft, fb, w1, w2, w3, w4))
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    preview = np.asarray(img.resize((w, h), Image.Resampling.LANCZOS)).copy()
    preview[:, :, 3] = np.where(rm, 255, 25)
    return postprocess_mesh(mesh, size_mm=size_mm, rot_ai=False, smooth_iters=smooth_iters), Image.fromarray(preview)


def meshy_gen(key, raw, topo="triangle"):
    hd = {"Authorization": f"Bearer {key.strip()}"}
    b64 = base64.b64encode(raw).decode()
    payload = {
        "image_url": f"data:image/png;base64,{b64}",
        "enable_pbr": False,
        "should_remesh": True,
        "topology": topo
    }
    r = requests.post("https://api.meshy.ai/openapi/v1/image-to-3d", headers=hd, json=payload, timeout=30)
    if r.status_code not in (200, 202):
        raise RuntimeError(f"Meshy API chyba ({r.status_code}): {r.text}")

    tid = r.json().get("result")
    p = st.progress(0, text="Odesláno na Meshy AI...")
    for _ in range(120):
        time.sleep(3)
        sr = requests.get(f"https://api.meshy.ai/openapi/v1/image-to-3d/{tid}", headers=hd, timeout=20)
        if sr.status_code != 200:
            continue
        inf = sr.json()
        stt = inf.get("status", "")
        pct = int(inf.get("progress", 0))
        p.progress(min(100, pct), text=f"Meshy AI: {stt} ({pct}%)")
        if stt == "SUCCEEDED":
            glb = requests.get(inf["model_urls"]["glb"], timeout=60).content
            p.empty()
            return trimesh.load(io.BytesIO(glb), file_type="glb", force="mesh")
        if stt in ("FAILED", "CANCELED"):
            raise RuntimeError(f"Selhalo: {stt}")
    raise TimeoutError("Časový limit vypršel.")


def render_3d(mesh, style="Limetkový neon"):
    v = mesh.vertices
    f = mesh.faces
    cmap = {"Limetkový neon": "#c6f34b", "Hlína (Clay)": "#cbd5e1", "Tyrkysový kov": "#2dd4bf"}
    wire = style == "Drátěný (Wireframe)"
    data = [
        go.Mesh3d(
            x=v[:, 0], y=v[:, 1], z=v[:, 2],
            i=f[:, 0], j=f[:, 1], k=f[:, 2],
            color=cmap.get(style, "#c6f34b"),
            opacity=0.22 if wire else 0.98,
            lighting=dict(ambient=0.45, diffuse=0.88, roughness=0.28, specular=0.45)
        )
    ]
    if wire:
        xe, ye, ze = [], [], []
        step = max(1, len(f) // 2500)
        for tri in f[::step]:
            p = v[tri]
            xe += [p[0, 0], p[1, 0], p[2, 0], p[0, 0], None]
            ye += [p[0, 1], p[1, 1], p[2, 1], p[0, 1], None]
            ze += [p[0, 2], p[1, 2], p[2, 2], p[0, 2], None]
        data.append(go.Scatter3d(x=xe, y=ye, z=ze, mode="lines", line=dict(color="#c6f34b", width=1), hoverinfo="none"))

    fig = go.Figure(data=data)
    ax = dict(visible=False)
    fig.update_layout(
        scene=dict(aspectmode="data", xaxis=ax, yaxis=ax, zaxis=ax, bgcolor="rgba(0,0,0,0)"),
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=0, r=0, t=0, b=0),
        height=520,
        showlegend=False
    )
    return fig


st.markdown('<div class="hero-title">Co vytvoříte ve <span>3D</span>?</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">360° sken z videa • Visual Hull (4 fotky) • HD Reliéf • Meshy AI • STL / OBJ / GLB</div>', unsafe_allow_html=True)

mode = st.radio(
    "Režim",
    [
        "🎥 360° Sken z videa",
        "🧊 Fotky (4 pohledy)",
        "🪙 HD Reliéf (1 fotka)",
        "🤖 Meshy AI API"
    ],
    horizontal=True,
    label_visibility="collapsed",
)

left_col, right_col = st.columns([1.08, 1.32], gap="large")

with left_col:
    with st.container(border=True):
        api_key = ""
        if mode.startswith("🤖"):
            api_key = st.text_input("🔑 Meshy AI API klíč (msy_...)", type="password", placeholder="msy_...")

        video_file = None
        img_f = img_b = img_l = img_r = None
        f_bytes = None
        n_frames = 8
        relief_depth = 8.0
        relief_base = 1.5
        vote_ratio = 0.80

        if mode.startswith("🎥"):
            st.markdown("**Natoč mobilem krátké video (5–10 s), jak obcházíš objekt dokola**")
            video_file = st.file_uploader("Nahraj video (MP4 / MOV)", type=["mp4", "mov", "avi"])
            n_frames = st.slider("Počet automaticky vybraných ostrých snímků", 4, 16, 8, 2)
            if video_file is not None:
                st.video(video_file)
        elif mode.startswith("🪙"):
            st.markdown("**Nahraj 1 fotku (skvělé pro loga, mince a vytlačený text)**")
            img_f = st.file_uploader("Nahraj fotku (JPG / PNG)", type=["jpg", "jpeg", "png"], key="rel_f")
            if img_f is not None:
                crop_m = st.radio("Ořez fotky:", ["🤖 Automatický", "📐 Ruční (myší)"], horizontal=True)
                if crop_m.startswith("📐"):
                    st.caption("Táhni a roztahuj rámeček myší:")
                    cr_img = st_cropper(
                        Image.open(io.BytesIO(img_f.getvalue())).convert("RGB"),
                        realtime_update=True,
                        box_color="#c6f34b",
                        aspect_ratio=None,
                        key="crop_rel"
                    )
                    buf = io.BytesIO()
                    cr_img.save(buf, format="PNG")
                    f_bytes = buf.getvalue()
                else:
                    f_bytes = img_f.getvalue()
            rc1, rc2 = st.columns(2)
            with rc1:
                relief_depth = st.slider("Hloubka reliéfu (mm)", 2.0, 20.0, 8.0, 0.5)
            with rc2:
                relief_base = st.slider("Podstava (mm)", 0.5, 5.0, 1.5, 0.5)
        else:
            st.markdown("**Nahraj pohledy na objekt** *(pro přesný 3D tvar nahraj aspoň **Zepředu** + **Zleva**)*")
            m1, m2 = st.columns(2, gap="small")
            with m1:
                st.markdown('<div class="slot-label">📸 Zepředu (hlavní)</div>', unsafe_allow_html=True)
                img_f = st.file_uploader("F", type=["jpg", "jpeg", "png"], key="f", label_visibility="collapsed")
            with m2:
                st.markdown('<div class="slot-label">🔄 Zezadu (volitelné)</div>', unsafe_allow_html=True)
                img_b = st.file_uploader("B", type=["jpg", "jpeg", "png"], key="b", label_visibility="collapsed")
            m3, m4 = st.columns(2, gap="small")
            with m3:
                st.markdown('<div class="slot-label">⬅️ Zleva (hloubka 3D)</div>', unsafe_allow_html=True)
                img_l = st.file_uploader("L", type=["jpg", "jpeg", "png"], key="l", label_visibility="collapsed")
            with m4:
                st.markdown('<div class="slot-label">➡️ Zprava (volitelné)</div>', unsafe_allow_html=True)
                img_r = st.file_uploader("R", type=["jpg", "jpeg", "png"], key="r", label_visibility="collapsed")

            f_bytes = img_f.getvalue() if img_f else None
            if img_f is not None:
                crop_m = st.radio("Ořez hlavní fotky:", ["🤖 Automatický", "📐 Ruční (myší)"], horizontal=True)
                if crop_m.startswith("📐"):
                    st.caption("Táhni a roztahuj rámeček myší:")
                    cr_img = st_cropper(
                        Image.open(io.BytesIO(img_f.getvalue())).convert("RGB"),
                        realtime_update=True,
                        box_color="#c6f34b",
                        aspect_ratio=None,
                        key="crop_f"
                    )
                    buf = io.BytesIO()
                    cr_img.save(buf, format="PNG")
                    f_bytes = buf.getvalue()

        tol = st.slider("Citlivost ořezu pozadí", 10, 110, 38, 2)
        fc1, fc2 = st.columns(2)
        with fc1:
            largest = st.checkbox("Jen největší objekt", value=True)
        with fc2:
            fill = st.checkbox("Zalepit díry uvnitř", value=True)

        c1, c2 = st.columns(2)
        with c1:
            t_mm = st.slider("Velikost modelu (mm)", 30, 200, 80, 5)
        with c2:
            if mode.startswith("🤖"):
                topo = st.selectbox("Síť", ["triangle", "quad"])
                vox_res = 64
            elif mode.startswith("🪙"):
                vox_res = 64
                topo = "triangle"
            else:
                topo = "triangle"
                vox_res = st.selectbox(
                    "Hustota 3D tvaru (Voxel)",
                    [48, 64, 80, 96],
                    index=1,
                    format_func=lambda x: f"{x}×{x}×{x}"
                )

        with st.expander("⚙️ Nastavení vyhlazení a siluety"):
            smooth_it = st.slider("Vyhlazení povrchu (Taubin)", 0, 10, 4, 1)
            inv = st.checkbox("Invertovat (pro tmavý objekt)", value=True)
            if mode.startswith("🎥") or mode.startswith("🧊"):
                vote_ratio = st.slider("Shoda pohledů (proti odřezání částí)", 0.5, 1.0, 0.80, 0.05)

        name = st.text_input("Název souboru", value="muj_3d_model")
        if mode.startswith("🎥"):
            can_gen = video_file is not None
        elif mode.startswith("🤖"):
            can_gen = (img_f is not None) and bool(api_key.strip())
        else:
            can_gen = img_f is not None

        gen = st.button("Generovat 3D model →", disabled=(not can_gen))

with right_col:
    with st.container(border=True):
        vstyle = st.selectbox(
            "Styl",
            ["Limetkový neon", "Hlína (Clay)", "Tyrkysový kov", "Drátěný (Wireframe)"],
            label_visibility="collapsed"
        )

        if gen:
            try:
                if mode.startswith("🎥") and video_file is not None:
                    with st.spinner(f"Vybírám {n_frames} nejostřejších snímků z videa a skládám 3D tvar..."):
                        extracted = extract_sharp_frames(video_file.getvalue(), num_frames=int(n_frames))
                        angles = np.linspace(0, 360, len(extracted), endpoint=False)
                        pairs = list(zip(extracted, angles))
                        mesh, mk = build_visual_hull_angles(
                            pairs, int(vox_res), float(t_mm), inv, int(tol),
                            largest, fill, int(smooth_it), float(vote_ratio)
                        )
                        st.session_state.update({
                            "m": mesh,
                            "n": name,
                            "e": f"360° Video ({len(extracted)} snímků)",
                            "mk": mk,
                            "frames": extracted
                        })
                elif mode.startswith("🪙") and f_bytes is not None:
                    with st.spinner("Generuji HD Reliéf z fotky..."):
                        mesh, mk = build_relief_mesh(
                            f_bytes, float(t_mm), float(relief_depth), float(relief_base),
                            inv, int(tol), largest, fill, int(smooth_it)
                        )
                        st.session_state.update({
                            "m": mesh,
                            "n": name,
                            "e": "HD Reliéf (1 fotka)",
                            "mk": mk,
                            "frames": None
                        })
                elif mode.startswith("🤖") and api_key.strip() and f_bytes is not None:
                    raw_mesh = meshy_gen(api_key, f_bytes, topo)
                    mesh = postprocess_mesh(raw_mesh, float(t_mm), True, smooth_iters=0)
                    st.session_state.update({
                        "m": mesh,
                        "n": name,
                        "e": "Meshy AI",
                        "mk": None,
                        "frames": None
                    })
                elif f_bytes is not None:
                    pairs = [(f_bytes, 0)]
                    if img_l is not None:
                        pairs.append((img_l.getvalue(), 90))
                    if img_b is not None:
                        pairs.append((img_b.getvalue(), 180))
                    if img_r is not None:
                        pairs.append((img_r.getvalue(), 270))
                    with st.spinner(f"Počítám 3D Visual Hull ({len(pairs)} pohledů)..."):
                        mesh, mk = build_visual_hull_angles(
                            pairs, int(vox_res), float(t_mm), inv, int(tol),
                            largest, fill, int(smooth_it), float(vote_ratio)
                        )
                        st.session_state.update({
                            "m": mesh,
                            "n": name,
                            "e": f"Visual Hull ({len(pairs)} pohledů)",
                            "mk": mk,
                            "frames": None
                        })
            except Exception as ex:
                st.error(f"Chyba: {ex}")

        if "m" in st.session_state:
            m = st.session_state["m"]
            e = m.extents
            st.markdown(
                f'<span class="stat-pill">✅ {st.session_state["e"]}</span>'
                f'<span class="stat-pill">📐 {e[0]:.1f} × {e[1]:.1f} × {e[2]:.1f} mm</span>'
                f'<span class="stat-pill">🔺 {len(m.faces):,} trojúhelníků</span>',
                unsafe_allow_html=True
            )
            st.plotly_chart(render_3d(m, vstyle), use_container_width=True)

            if st.session_state.get("frames"):
                with st.expander("Zobrazit automaticky vybrané ostré snímky z videa"):
                    cols = st.columns(4)
                    for idx, fb in enumerate(st.session_state["frames"]):
                        cols[idx % 4].image(fb, use_container_width=True, caption=f"#{idx + 1}")
            elif st.session_state.get("mk") is not None:
                with st.expander("Zobrazit použitou siluetu"):
                    st.image(st.session_state["mk"], width=220)

            sb = io.BytesIO()
            ob = io.BytesIO()
            gb = io.BytesIO()
            m.export(sb, file_type="stl")
            m.export(ob, file_type="obj")
            m.export(gb, file_type="glb")

            fn = st.session_state.get("n", "muj_3d_model")
            d1, d2, d3 = st.columns(3)
            with d1:
                st.download_button("⬇️ .STL", sb.getvalue(), f"{fn}.stl", "application/octet-stream")
            with d2:
                st.download_button("⬇️ .OBJ", ob.getvalue(), f"{fn}.obj", "text/plain")
            with d3:
                st.download_button("⬇️ .GLB", gb.getvalue(), f"{fn}.glb", "model/gltf-binary")
        else:
            st.markdown(
                '<div style="text-align:center;color:#94a3b8;padding:140px 20px;">'
                '<div style="font-size:3rem;margin-bottom:12px;">🎥</div>'
                'Vyber nahoře režim, nahraj video nebo fotky a klikni na <b>Generovat 3D model →</b>.'
                '</div>',
                unsafe_allow_html=True
            )
