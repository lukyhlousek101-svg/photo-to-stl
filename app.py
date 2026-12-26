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
        if w_b == 0: continue
        w_f = total - w_b
        if w_f == 0: break
        sum_b += i * hist[i]
        var_between = w_b * w_f * ((sum_b / w_b) - ((sum_total - sum_b) / w_f)) ** 2
        if var_between > max_var:
            max_var = var_between
            threshold = float(i)
            
    mask_lum = (g_arr < threshold) if inv else (g_arr > threshold)
    
    b = max(3, min(h, w) // 20)
    border = np.concatenate([arr[:b,:].reshape(-1,3), arr[-b:,:].reshape(-1,3), arr[:,:b].reshape(-1,3), arr[:,-b:].reshape(-1,3)], axis=0)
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
        return img.crop((x0
