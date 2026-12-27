import base64
import io
import os
import tempfile
import time
import cv2
import requests
import numpy as np
import plotly.graph_objects as go
import streamlit as st
import trimesh
from PIL import Image, ImageFilter, ImageOps
from streamlit_cropper import st_cropper

st.set_page_config(page_title="3D Scanner Pro", page_icon="🧊", layout="wide")

st.markdown("""
<style>
.stApp { background: #0b0f19; color: #f1f5f9; font-family: 'Inter', sans-serif; }
.main-header { font-size: 2.5rem; font-weight: 800; background: linear-gradient(90deg, #3b82f6, #10b981); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 0; }
.sub-header { color: #64748b; font-size: 1rem; margin-bottom: 1.5rem; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; background-color: #1e293b; padding: 8px; border-radius: 10px; }
.stTabs [data-baseweb="tab"] { background-color: transparent; border-radius: 6px; color: #94a3b8; }
.stTabs [aria-selected="true"] { background-color: #3b82f6 !important; color: white !important; font-weight: 700; }
div.stButton > button { background: #10b981 !important; color: #fff !important; border: none !important; border-radius: 8px !important; padding: 0.75rem !important; font-weight: 700 !important; width: 100%; }
div.stDownloadButton > button { background: #1e293b !important; color: #38bdf8 !important; border: 1px solid #38bdf8 !important; border-radius: 8px !important; width: 100%; }
.metric-box { background: #1e293b; padding: 12px; border-radius: 10px; text-align: center; border: 1px solid #334155; }
.metric-val { font-size: 1.35rem; font-weight: 700; color: #10b981; }
.metric-lbl { font-size: 0.75rem; color: #94a3b8; text-transform: uppercase; }
.slot-label { font-size: 0.85rem; font-weight: 700; color: #cbd5e1; margin-bottom: 4px; }
</style>
""", unsafe_allow_html=True)

def fill_holes(m):
    h, w = m.shape
    p = np.pad(m, 1, constant_values=False)
    v = np.zeros_like(p, dtype=bool)
    s = [(0, 0)]
    v[0, 0] = True
    while s:
        r, c = s.pop()
        for nr, nc in ((r-1, c), (r+1, c), (r, c-1), (r, c+1)):
            if 0 <= nr < h+2 and 0 <= nc < w+2 and not p[nr, nc] and not v[nr, nc]:
                v[nr, nc] = True
                s.append((nr, nc))
    return ~v[1:-1, 1:-1]

def get_mask(raw, tol, inv, fill):
    img = Image.open(io.BytesIO(raw)).convert("RGBA")
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    
    gray_img = ImageOps.autocontrast(img.convert("L"), cutoff=2)
    gray_blur = gray_img.filter(ImageFilter.GaussianBlur(1.0))
    gray = np.asarray(gray_blur, dtype=np.float32)
    
    hist, _ = np.histogram(gray.ravel(), bins=256, range=(0, 256))
    tot = gray.size
    stot = np.dot(np.arange(256), hist)
    
    sb, wb, mv, th = 0.0, 0.0, 0.0, 128.0
    
    for i in range(256):
        wb += hist[i]
        if wb == 0: continue
        wf = tot - wb
        if wf == 0: break
        sb += i * hist[i]
        vb = wb * wf * ((sb/wb) - ((stot-sb)/wf))**2
        if vb > mv:
            mv = vb
            th = float(i)
            
    ml = (gray < th) if inv else (gray > th)
    b = max(3, min(h, w) // 20)
    
    # Vše na jednom řádku, aby to při kopírování neztratilo závorku!
    brd = np.concatenate([arr[:b, :].reshape(-1, 3), arr[-b:, :].reshape(-1, 3), arr[:, :b].reshape(-1, 3), arr[:, -b:].reshape(-1, 3)], axis=0)
    
    mc = np.linalg.norm(arr - np.median(brd, axis=0), axis=2) > tol
    m = ml & mc
    
    if np.sum(m) < 0.02 * h * w: m = ml
        
    m_img = Image.fromarray((m*255).astype(np.uint8))
    m = np.asarray(m_img.filter(ImageFilter.MedianFilter(5))) >= 128
    
    if fill: m = fill_holes(m)
        
    ys, xs = np.where(m)
    if len(ys) > 10 and len(xs) > 10:
        y0, y1, x0, x1 = max(0, ys.min()-2), min(h, ys.max()+3), max(0, xs.min()-2), min(w, xs.max()+3)
        return img.crop((x0, y0, x1, y1)), m[y0:y1, x0:x1]
        
    return img, m

def ext_vid(vid_bytes, num):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(vid_bytes)
        tp = tmp.name
        
    cap = cv2.VideoCapture(tp)
    tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if tot < num: 
        cap.release()
        os.unlink(tp)
        raise RuntimeError("Video je moc kratke.")
        
    seg = tot // num
    frames = []
    
    for i in range
