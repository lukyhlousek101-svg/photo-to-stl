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
    page_title="3D Scanner Pro | Studio",
    page_icon="🧊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp { background: #0b0f19; color: #f1f5f9; font-family: 'Inter', sans-serif; }
    .main-header { font-size: 2.8rem; font-weight: 900; background: linear-gradient(90deg, #3b82f6, #10b981); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 0px; }
    .sub-header { color: #64748b; font-size: 1.1rem; margin-bottom: 2.5rem; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; background-color: #1e293b; padding: 10px; border-radius: 12px; }
    .stTabs [data-baseweb="tab"] { background-color: transparent; border-radius: 8px; padding: 10px 20px; color: #94a3b8; }
    .stTabs [aria-selected="true"] { background-color: #3b82f6 !important; color: white !important; font-weight: bold; }
    div.stButton > button { background: #10b981 !important; color: #fff !important; border: none !important; border-radius: 8px !important; padding: 0.8rem !important; font-weight: bold !important; width: 100%; transition: all 0.3s; }
    div.stButton > button:hover { background: #059669 !important; transform: translateY(-2px); }
    div.stDownloadButton > button { background: #1e293b !important; color: #38bdf8 !important; border: 1px solid #38bdf8 !important; border-radius: 8px !important; width: 100%; }
    .metric-box { background: #1e293b; padding: 15px; border-radius: 10px; text-align: center; border: 1px solid #334155; }
    .metric-val { font-size: 1.5rem; font-weight: bold; color: #10b981; }
    .metric-lbl { font-size: 0.8rem; color: #94a3b8; text-transform: uppercase; }
    .slot-label { font-size: 0.85rem; font-weight: 700; color: #cbd5e1; margin-bottom: 4px; }
</style>
""", unsafe_allow_html=True)

def fill_mask_holes(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    pad = np.pad(mask, 1, constant_values=False)
    visited = np.zeros_like(pad, dtype=bool)
    stack = [(0, 0)]
    visited[0, 0] = True
    while stack:
        r, c = stack.pop()
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= nr < h + 2 and 0 <= nc < w + 2 and not pad[nr, nc] and not visited[nr, nc]:
                visited[nr, nc] = True
                stack.append((nr, nc))
    return ~visited[1:-1, 1:-1]

def get_clean_mask(raw_bytes: bytes, tol: int, inv: bool, fill: bool) -> tuple:
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    gray = ImageOps.autocontrast(img.convert("L"), cutoff=2).filter(ImageFilter.GaussianBlur(1.0))
    g_arr = np.asarray(gray, dtype=np.float32)
    hist, _ = np.histogram(g_arr.ravel(), bins=256, range=(0, 256))
    total = g_arr.size
    sum_total = np.dot(np.arange(256), hist)
    sum_b, w_b, max_var, threshold = 0.0, 0.0, 0.0, 128.0
    for i in range(256):
        w_b += hist[i]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += i * hist[i]
        var_between = w_b * w_f * ((sum_b / w_b) - ((sum_total - sum_b) / w_f)) ** 2
        if var_between > max_var:
            max_var = var_between
            threshold = float(i)
    mask_lum = (g_arr < threshold) if inv else (g_arr > threshold)
    b = max(3, min(h, w) // 20)
    p1 = arr[:b, :].reshape(-1, 3)
    p2 = arr[-b:, :].reshape(-1, 3)
    p3 = arr[:, :b].reshape(-1, 3)
    p4 = arr[:, -b:].reshape(-1, 3)
    border = np.concatenate((p1, p2, p3, p4), axis=0)
    mask_col = np.linalg.norm(arr - np.median(border, axis=0), axis=2) > tol
    mask = mask_lum & mask_col
    if np.sum(mask) < 0.02 * h * w:
        mask = mask_lum
    mask = np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.MedianFilter(5))) >= 128
    if fill:
        mask = fill_mask_holes(mask)
    ys, xs = np.where(mask)
    if len(ys) > 10 and len(xs) > 10:
        y0, y1 = max(0, ys.min() - 2), min(h, ys.max() + 3)
        x0, x1 = max(0, xs.min() - 2), min(w, xs.max() + 3)
        return img.crop((x0, y0, x1, y1)), mask[y0:y1, x0:x1]
    return img, mask

def extract_video_frames(video_bytes: bytes, num_frames: int) -> list:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(video_bytes)
        tmp_path = tmp.name
    cap = cv2.VideoCapture(tmp_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < num_frames:
        cap.release()
        os.unlink(tmp_path)
        raise RuntimeError("Video je prilis kratke.")
    segment_length = total_frames // num_frames
    frames_bytes = []
    for i in range(num_frames):
        start_idx = i * segment_length
        end_idx = min(total_frames, (i + 1) * segment_length)
        best_score = -1.0
        best_frame = None
        for idx in range(start_idx, end_idx, max(1, (end_idx - start_idx) // 5)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            success, frame = cap.read()
            if not success:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if score > best_score:
                best_score = score
                best_frame = frame
        if best_frame is not None:
            rgb = cv2.cvtColor(best_frame, cv2.COLOR_BGR2RGB)
            buf = io.BytesIO()
            Image.fromarray(rgb).save(buf, format="PNG")
            frames_bytes.append(buf.getvalue())
    cap.release()
    os.unlink(tmp_path)
    return frames_bytes

def postprocess_mesh(mesh: trimesh.Trimesh, size_mm: float, rot_ai: bool = False, smooth_iters: int = 0) -> trimesh.Trimesh:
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
            trimesh.smoothing.filter_laplacian(m, lamb=0.45, iterations=smooth_iters)
        except Exception:
            pass
    if rot_ai:
        m.apply_transform(trimesh.transformations.rotation_matrix(np.radians(90), [1, 0, 0]))
    max_dim = float(np.max(m.extents))
    if max_dim > 1e-5:
        m.apply_scale(size_mm / max_dim)
    if len(m.vertices) > 0:
        b = m.bounds
        m.apply_translation([-(b[0][0] + b[1][0]) / 2.0, -(b[0][1] + b[1][1]) / 2.0, -b[0][2]])
    return m

def build_visual_hull_3d(frames_with_angles: list, vox_res: int, size_mm: float, inv: bool, tol: int, fill: bool, smooth: int):
    vol = np.ones((vox_res, vox_res, vox_res), dtype=bool)
    coords = np.linspace(-1.0, 1.0, vox_res, dtype=np.float32)
    X, Y = np.meshgrid(coords, coords, indexing="ij")
    preview_img = None
    for raw_bytes, angle_deg in frames_with_angles:
        _, mask = get_clean_mask(raw_bytes, tol, inv, fill)
        scale = (vox_res - 4) / max(mask.shape)
        nw, nh = max(1, int(mask.shape[1] * scale)), max
