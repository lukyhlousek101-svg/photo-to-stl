import base64
import io
import time
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFilter, ImageOps
import streamlit as st
import trimesh
import plotly.graph_objects as go

st.set_page_config(page_title="Photo to STL Pro | Multi-View 3D Studio", page_icon="🧊", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
.stApp { background: radial-gradient(circle at 50% -10%, #0f362b 0%, #071612 42%, #030706 100%); color: #f1f5f9; font-family: 'Inter', sans-serif; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1200px; padding-top: 1.5rem; padding-bottom: 3rem; }
.hero-title { text-align: center; font-size: 2.6rem; font-weight: 800; color: #fff; margin-bottom: 0.2rem; }
.hero-title span { background: linear-gradient(90deg, #2dd4bf, #c6f34b); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.hero-sub { text-align: center; color: #94a3b8; font-size: 0.95rem; margin-bottom: 1.2rem; }
div[role="radiogroup"] { display: flex; justify-content: center; gap: 6px; background: rgba(10,22,19,0.9); border: 1px solid rgba(45,212,191,0.25); border-radius: 999px; padding: 5px; width: fit-content; margin: 0 auto 1rem auto; }
.studio-card { background: rgba(6,15,13,0.85); border: 1px solid rgba(45,212,191,0.2); border-radius: 20px; padding: 18px; margin-bottom: 1rem; }
[data-testid="stFileUploader"] { background: #020504; border: 1.5px dashed #2dd4bf; border-radius: 14px; padding: 10px; }
.slot-label { font-size: 0.8rem; font-weight: 700; color: #cbd5e1; margin-bottom: 4px; text-align: center; }
div.stButton > button { background: #c6f34b !important; color: #050a08 !important; border: none !important; border-radius: 999px !important; padding: 0.72rem 1.8rem !important; font-weight: 800 !important; width: 100%; }
div.stDownloadButton > button { background: rgba(198,243,75,0.12) !important; color: #c6f34b !important; border: 1px solid rgba(198,243,75,0.7) !important; border-radius: 999px !important; font-weight: 700 !important; width: 100%; }
.stat-pill { display: inline-block; background: rgba(45,212,191,0.1); border: 1px solid rgba(45,212,191,0.25); color: #a7f3d0; border-radius: 999px; padding: 4px 12px; font-size: 0.82rem; margin-right: 6px; margin-bottom: 6px; }
</style>
""", unsafe_allow_html=True)

def postprocess_mesh(mesh, size_mm=80.0, rot_ai=False):
    m = mesh.copy()
    try: m.update_faces(m.nondegenerate_faces())
    except Exception: pass
    try: m.update_faces(m.unique_faces())
    except Exception: pass
    m.remove_unreferenced_vertices()
    if rot_ai: m.apply_transform(trimesh.transformations.rotation_matrix(np.radians(90), [1, 0, 0]))
    md = float(np.max(m.extents))
    if md > 1e-5: m.apply_scale(size_mm / md)
    if len(m.vertices) > 0:
        b = m.bounds
        m.apply_translation([-(b[0][0]+b[1][0])/2.0, -(b[0][1]+b[1][1])/2.0, -b[0][2]])
    return m

def keep_largest(mask):
    h, w = mask.shape
    vis, best = np.zeros_like(mask, dtype=bool), []
    for r in range(h):
        for c in range(w):
            if mask[r, c] and not vis[r, c]:
                stck, comp = [(r, c)], []
                vis[r, c] = True
                while stck:
                    cr, cc = stck.pop()
                    comp.append((cr, cc))
                    for nr, nc in ((cr-1,cc),(cr+1,cc),(cr,cc-1),(cr,cc+1)):
                        if 0 <= nr < h and 0 <= nc < w and mask[nr, nc] and not vis[nr, nc]:
                            vis[nr, nc] = True; stck.append((nr, nc))
                if len(comp) > len(best): best = comp
    if not best: return mask
    out = np.zeros_like(mask, dtype=bool)
    rr, cc = zip(*best)
    out[list(rr), list(cc)] = True
    return out

def fill_holes(mask):
    h, w = mask.shape
    pad = np.pad(mask, 1, constant_values=False)
    vis, stck = np.zeros_like(pad, dtype=bool), [(0, 0)]
    vis[0, 0] = True
    while stck:
        r, c = stck.pop()
        for nr, nc in ((r-1,c),(r+1,c),(r,c-1),(r,c+1)):
            if 0 <= nr < h+2 and 0 <= nc < w+2 and not pad[nr, nc] and not vis[nr, nc]:
                vis[nr, nc] = True; stck.append((nr, nc))
    return ~vis[1:-1, 1:-1]

def otsu(g):
    hist, _ = np.histogram(g.ravel(), bins=256, range=(0, 256))
    tot, stot, sb, wb, mv, th = g.size, np.dot(np.arange(256), hist), 0.0, 0.0, 0.0, 128.0
    for i in range(256):
        wb += hist[i]
        if wb == 0: continue
        wf = tot - wb
        if wf == 0: break
        sb += i * hist[i]
        v = wb * wf * ((sb/wb) - ((stot-sb)/wf))**2
        if v > mv: mv, th = v, float(i)
    return th

def extract_obj(raw, tol=38, invert=True, rem_bg=True, largest=True, fill=True):
    img = Image.open(io.BytesIO(raw)).convert("RGBA")
    rgb = img.convert("RGB")
    h, w = rgb.size[1], rgb.size[0]
    a = np.asarray(img)[:, :, 3]
    if np.any(a < 240):
        mask = a >= 128
    elif rem_bg:
        g = np.asarray(ImageOps.autocontrast(rgb.convert("L"), cutoff=2).filter(ImageFilter.GaussianBlur(1.0)), dtype=np.float32)
        th = otsu(g)
        ml = (g < th) if invert else (g > th)
        arr = np.asarray(rgb, dtype=np.float32)
        b = max(3, min(h, w) // 20)
        brd = np.concatenate([arr[:b,:].reshape(-1,3), arr[-b:,:].reshape(-1,3), arr[:,:b].reshape(-1,3), arr[:,-b:].reshape(-1,3)], axis=0)
        mc = np.linalg.norm(arr - np.median(brd, axis=0), axis=2) > tol
        mask = ml & mc
        if np.sum(mask) < 0.02 * h * w: mask = ml
        mask = np.asarray(Image.fromarray((mask*255).astype(np.uint8)).filter(ImageFilter.MedianFilter(5))) >= 128
        if largest and np.any(mask):
            sm = keep_largest(np.asarray(Image.fromarray((mask*255).astype(np.uint8)).resize((min(100,w), min(100,h)), Image.Resampling.NEAREST)) >= 128)
            mask = np.asarray(Image.fromarray((sm*255).astype(np.uint8)).resize((w, h), Image.Resampling.NEAREST)) >= 128
        if fill and np.any(mask):
            sm = fill_holes(np.asarray(Image.fromarray((mask*255).astype(np.uint8)).resize((min(120,w), min(120,h)), Image.Resampling.NEAREST)) >= 128)
            mask = np.asarray(Image.fromarray((sm*255).astype(np.uint8)).resize((w, h), Image.Resampling.NEAREST)) >= 128
    else:
        mask = np.ones((h, w), dtype=bool)
    ys, xs = np.where(mask)
    if len(ys) > 10 and len(xs) > 10:
        y0, y1, x0, x1 = max(0, ys.min()-2), min(h, ys.max()+3), max(0, xs.min()-2), min(w, xs.max()+3)
        mask, img = mask[y0:y1, x0:x1], img.crop((x0, y0, x1, y1))
    return img, mask

def crop_bytes(raw, l, r, t, b):
    img = Image.open(io.BytesIO(raw)).convert("RGBA")
    w, h = img.size
    x1, x2, y1, y2 = int(w*l/100), int(w*(100-r)/100), int(h*t/100), int(h*(100-b)/100)
    x2, y2 = max(x1+10, x2), max(y1+10, y2)
    prv = img.convert("RGB").copy()
    ImageDraw.Draw(prv).rectangle([x1, y1, x2, y2], outline="#c6f34b", width=max(4, min(w, h)//120))
    buf = io.BytesIO(); img.crop((x1, y1, x2, y2)).save(buf, format="PNG")
    return buf.getvalue(), prv

def hmap(img, tw, th, inv, gamma, smooth, sharp):
    g = ImageOps.autocontrast(img.resize((tw, th), Image.Resampling.LANCZOS).convert("L"), cutoff=2)
    if sharp > 0: g = g.filter(ImageFilter.UnsharpMask(1.0, sharp, 2))
    if smooth > 0: g = g.filter(ImageFilter.GaussianBlur(smooth))
    lum = np.asarray(g, dtype=np.float32) / 255.0
    return np.power(np.clip(1.0 - lum if inv else lum, 0.0, 1.0), gamma)

def build_mv(f_raw, b_raw=None, l_raw=None, r_raw=None, res=240, w_mm=80.0, h_mm=14.0, base_mm=2.0, inv=True, rem_bg=True, tol=38, gamma=0.78, smooth=0.7, sharp=120, bevel=True, dbl=True, largest=True, fill=True):
    f_img, f_mask = extract_obj(f_raw, tol, inv, rem_bg, largest, fill)
    sc = res / max(f_img.size)
    w, h = max(56, int(f_img.size[0]*sc)), max(56, int(f_img.size[1]*sc))
    mask = np.asarray(Image.fromarray((f_mask*255).astype(np.uint8)).resize((w, h), Image.Resampling.NEAREST)) >= 128
    lf = hmap(f_img, w, h, inv, gamma, smooth, sharp)
    if bevel and rem_bg:
        ew = np.asarray(Image.fromarray((mask*255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.6)), dtype=np.float32) / 255.0
        lf *= np.clip(ew * 1.15, 0.0, 1.0)
    sp = np.ones((h, 1), dtype=np.float32)
    if l_raw or r_raw:
        _, sm = extract_obj(l_raw or r_raw, tol, inv, rem_bg, largest, fill)
        rw = np.sum(np.asarray(Image.fromarray((sm*255).astype(np.uint8)).resize((w, h), Image.Resampling.NEAREST)) >= 128, axis=1).astype(np.float32)
        if np.max(rw) > 0: sp = np.clip(rw / np.max(rw), 0.2, 1.0)[:, None]
    if b_raw:
        b_img, _ = extract_obj(b_raw, tol, inv, rem_bg, largest, fill)
        lb = np.fliplr(hmap(b_img, w, h, inv, gamma, smooth, sharp))
        zt, zb = (base_mm*0.5 + lf*h_mm)*sp, -(base_mm*0.5 + lb*h_mm)*sp
    elif dbl:
        zt, zb = (base_mm*0.5 + lf*h_mm)*sp, -(base_mm*0.5 + lf*h_mm)*sp
    else:
        zt, zb = (base_mm + lf*h_mm)*sp, np.zeros_like(lf)
    X, Y = np.meshgrid(np.linspace(0, w_mm*(w/max(w,h)), w), np.linspace(w_mm*(h/max(w,h)), 0, h))
    n = w * h
    verts = np.vstack([np.column_stack([X.ravel(), Y.ravel(), zt.ravel()]), np.column_stack([X.ravel(), Y.ravel(), zb.ravel()])])
    ri, ci = np.meshgrid(np.arange(h-1), np.arange(w-1), indexing="ij")
    act = mask[:-1,:-1] & mask[:-1,1:] & mask[1:,:-1] & mask[1:,1:]
    r, c = ri[act], ci[act]
    t00, t01, t10, t11 = r*w+c, r*w+c+1, r*w+c+w, r*w+c+w+1
    b00, b01, b10, b11 = t00+n, t01+n, t10+n, t11+n
    ft = np.vstack([np.column_stack([t00,t10,t01]), np.column_stack([t01,t10,t11])])
    fb = np.vstack([np.column_stack([b00,b01,b10]), np.column_stack([b01,b11,b10])])
    pa = np.pad(act, 1, constant_values=False)
    def wl(cond, a, b, c_, d):
        rr, cc = ri[cond], ci[cond]
        if len(rr) == 0: return np.empty((0, 3), dtype=np.int64)
        bs = rr*w+cc
        return np.vstack(
