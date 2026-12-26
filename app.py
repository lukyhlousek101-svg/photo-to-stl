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

# ==========================================
# 1. NASTAVENÍ STRÁNKY A STYLY
# ==========================================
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


# ==========================================
# 2. POMOCNÉ FUNKCE PRO ZPRACOVÁNÍ OBRAZU
# ==========================================
def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    """Najde největší souvislý objekt a odstraní šum okolo."""
    h, w = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    best_pixels = []
    for r in range(h):
        for c in range(w):
            if mask[r, c] and not visited[r, c]:
                stack = [(r, c)]
                visited[r, c] = True
                comp = []
                while stack:
                    cr, cc = stack.pop()
                    comp.append((cr, cc))
                    for nr, nc in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)):
                        if 0 <= nr < h and 0 <= nc < w and mask[nr, nc] and not visited[nr, nc]:
                            visited[nr, nc] = True
                            stack.append((nr, nc))
                if len(comp) > len(best_pixels):
                    best_pixels = comp
    clean = np.zeros_like(mask, dtype=bool)
    if best_pixels:
        rr, cc = zip(*best_pixels)
        clean[list(rr), list(cc)] = True
    return clean

def fill_mask_holes(mask: np.ndarray) -> np.ndarray:
    """Zalepí prázdné díry uvnitř siluety objektu."""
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
    """Vytáhne z obrázku přesnou siluetu objektu pomocí adaptivního prahování."""
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    
    # Detekce hran a jasu
    gray = ImageOps.autocontrast(img.convert("L"), cutoff=2).filter(ImageFilter.GaussianBlur(1.0))
    g_arr = np.asarray(gray, dtype=np.float32)
    
    # Otsu thresholding pro jasovou složku
    hist, _ = np.histogram(g_arr.ravel(), bins=256, range=(0, 256))
    total = g_arr.size
    sum_total = np.dot(np.arange(256), hist)
    sum_b, w_b, max_var, threshold = 0.0, 0.0, 0.0, 128.0
    for i in range(256):
        w_b += hist[i]
        if w_b == 0: continue
        w_f = total - w_b
        if w_f == 0: break
        sum_b += i * hist[i]
        var_between = w_b * w_f * ((sum_b / w_b) - ((sum_total - sum_b) / w_f)) ** 2
        if var_between > max_var:
            max_var = var_between
            threshold = float(i)
            
    mask_lum = (g_arr < threshold) if inv else (g_arr > threshold)
    
    # Barevná vzdálenost od okrajů
    b = max(3, min(h, w) // 20)
    border = np.concatenate([arr[:b,:].reshape(-1,3), arr[-b:,:].reshape(-1,3), arr[:,:b].reshape(-1,3), arr[:,-b:].reshape(-1,3)], axis=0)
    mask_col = np.linalg.norm(arr - np.median(border, axis=0), axis=2) > tol
    
    # Kombinace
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
    """Rozřeže video a vybere z každého segmentu nejostřejší snímek."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(video_bytes)
        tmp_path = tmp.name
        
    cap = cv2.VideoCapture(tmp_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < num_frames:
        cap.release()
        os.unlink(tmp_path)
        raise RuntimeError("Video je příliš krátké pro tento počet snímků.")
        
    segment_length = total_frames // num_frames
    frames_bytes = []
    
    for i in range(num_frames):
        start_idx = i * segment_length
        end_idx = min(total_frames, (i + 1) * segment_length)
        best_score = -1.0
        best_frame = None
        
        # Procházíme segment a hledáme nejostřejší fotku pomocí Laplaceova operátoru
        for idx in range(start_idx, end_idx, max(1, (end_idx - start_idx) // 5)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            success, frame = cap.read()
            if not success: continue
            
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


# ==========================================
# 3. GENERÁTORY 3D SÍTÍ
# ==========================================
def postprocess_mesh(mesh: trimesh.Trimesh, size_mm: float, rot_ai: bool = False, smooth_iters: int = 0) -> trimesh.Trimesh:
    """Čištění, vyhlazování a přesné škálování finální 3D sítě."""
    m = mesh.copy()
    try: m.update_faces(m.nondegenerate_faces())
    except: pass
    try: m.update_faces(m.unique_faces())
    except: pass
    m.remove_unreferenced_vertices()
    
    if smooth_iters > 0 and len(m.vertices) > 0:
        try: trimesh.smoothing.filter_laplacian(m, lamb=0.45, iterations=smooth_iters)
        except: pass
        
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
    """Skutečný 3D objem (Visual Hull) vzniklý průnikem siluet z různých úhlů."""
    vol = np.ones((vox_res, vox_res, vox_res), dtype=bool)
    coords = np.linspace(-1.0, 1.0, vox_res, dtype=np.float32)
    X, Y = np.meshgrid(coords, coords, indexing="ij")
    preview_img = None
    
    for raw_bytes, angle_deg in frames_with_angles:
        _, mask = get_clean_mask(raw_bytes, tol, inv, fill)
        
        # Zarovnání masky do čtvercové sítě pro voxely
        scale = (vox_res - 4) / max(mask.shape)
        nw, nh = max(1, int(mask.shape[1] * scale)), max(1, int(mask.shape[0] * scale))
        resized_mask = np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).resize((nw, nh), Image.Resampling.NEAREST)) >= 128
        
        square_mask = np.zeros((vox_res, vox_res), dtype=bool)
        y0, x0 = (vox_res - nh) // 2, (vox_res - nw) // 2
        square_mask[y0:y0+nh, x0:x0+nw] = resized_mask
        square_mask = np.flipud(square_mask)
        
        if preview_img is None:
            preview_img = square_mask
            
        # Promítnutí do 3D prostoru pod daným úhlem
        rad = np.radians(angle_deg)
        u = X * np.cos(rad) + Y * np.sin(rad)
        u_idx = np.clip(((u + 1.0) * 0.5 * (vox_res - 1)).round().astype(np.int32), 0, vox_res - 1)
        
        vol &= square_mask[:, u_idx].transpose(1, 2, 0)
        
    if not np.any(vol):
        raise RuntimeError("Průnik je prázdný. Objekt pravděpodobně měnil pozici nebo je ořez příliš agresivní.")
        
    mesh = trimesh.voxel.VoxelGrid(encoding=vol).marching_cubes
    clean_mesh = postprocess_mesh(mesh, size_mm, rot_ai=False, smooth_iters=smooth)
    return clean_mesh, Image.fromarray((np.flipud(preview_img) * 255).astype(np.uint8))

def build_heightmap_relief(raw_bytes: bytes, size_mm: float, depth_mm: float, base_mm: float, inv: bool, tol: int, fill: bool, smooth: int):
    """2.5D Reliéf - vytažení pixelů do výšky. Zachovává texty a detaily."""
    img, mask = get_clean_mask(raw_bytes, tol, inv, fill)
    
    scale = 240 / max(img.size)
    w, h = max(50, int(img.size[0] * scale)), max(50, int(img.size[1] * scale))
    resized_mask = np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).resize((w, h), Image.Resampling.NEAREST)) >= 128
    
    gray = ImageOps.autocontrast(img.resize((w, h), Image.Resampling.LANCZOS).convert("L"), cutoff=2)
    lum = np.asarray(gray.filter(ImageFilter.UnsharpMask(1.0, 120, 2)), dtype=np.float32) / 255.0
    
    if inv: lum = 1.0 - lum
    heights = np.power(np.clip(lum, 0.0, 1.0), 0.78)
    
    z_top = base_mm + heights * depth_mm
    z_bot = np.zeros_like(z_top)
    
    X, Y = np.meshgrid(np.linspace(0, size_mm * (w / max(w, h)), w), np.linspace(size_mm * (h / max(w, h)), 0, h))
    verts = np.vstack([
        np.column_stack([X.ravel(), Y.ravel(), z_top.ravel()]),
        np.column_stack([X.ravel(), Y.ravel(), z_bot.ravel()])
    ])
    
    n = w * h
    r_idx, c_idx = np.meshgrid(np.arange(h - 1), np.arange(w - 1), indexing="ij")
    act = resized_mask[:-1, :-1] & resized_mask[:-1, 1:] & resized_mask[1:, :-1] & resized_mask[1:, 1:]
    r, c = r_idx[act], c_idx[act]
    
    t00, t01, t10, t11 = r * w + c, r * w + c + 1, r * w + c + w, r * w + c + w + 1
    b00, b01, b10, b11 = t00 + n, t01 + n, t10 + n, t11 + n
    
    faces_top = np.vstack([np.column_stack([t00, t10, t01]), np.column_stack([t01, t10, t11])])
    faces_bot = np.vstack([np.column_stack([b00, b01, b10]), np.column_stack([b01, b11, b10])])
    
    pad_act = np.pad(act, 1, constant_values=False)
    def create_wall(cond, a, b, c_, d):
        rr, cc = r_idx[cond], c_idx[cond]
        if len(rr) == 0: return np.empty((0, 3), dtype=np.int64)
        base = rr * w + cc
        return np.vstack([np.column_stack([base + a, base + b, base + c_]), np.column_stack([base + b, base + d, base + c_])])
        
    walls = [
        create_wall(act & ~pad_act[:-2, 1:-1], 0, 1, n, n + 1),
        create_wall(act & ~pad_act[2:, 1:-1], w, w + n, w + 1, w + n + 1),
        create_wall(act & ~pad_act[1:-1, :-2], 0
