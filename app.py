import base64
import io
import os
import tempfile
import time
import cv2
import numpy as np
import plotly.graph_objects as go
import requests
import streamlit as st
import trimesh
from PIL import Image, ImageFilter, ImageOps
from streamlit_cropper import st_cropper

st.set_page_config(
    page_title="3D Scanner Pro",
    page_icon="🧊",
    layout="wide",
)

st.markdown("""
<style>
.stApp { background: #0b0f19; color: #f1f5f9; }
.main-header {
    font-size: 2.4rem;
    font-weight: 800;
    background: linear-gradient(90deg, #3b82f6, #10b981);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0;
}
.sub-header { color: #94a3b8; font-size: 1rem; margin-bottom: 1.5rem; }
div.stButton > button {
    background: #10b981 !important;
    color: #fff !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.75rem !important;
    font-weight: 700 !important;
    width: 100%;
}
div.stDownloadButton > button {
    background: #1e293b !important;
    color: #38bdf8 !important;
    border: 1px solid #38bdf8 !important;
    border-radius: 8px !important;
    width: 100%;
}
.metric-box {
    background: #1e293b;
    padding: 12px;
    border-radius: 10px;
    text-align: center;
    border: 1px solid #334155;
}
.metric-val { font-size: 1.25rem; font-weight: 700; color: #10b981; }
.metric-lbl { font-size: 0.75rem; color: #94a3b8; text-transform: uppercase; }
</style>
""", unsafe_allow_html=True)


def fill_holes(m):
    h, w = m.shape
    pad = np.pad(m, 1, constant_values=False)
    vis = np.zeros_like(pad, dtype=bool)
    stack = [(0, 0)]
    vis[0, 0] = True
    while stack:
        r, c = stack.pop()
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= nr < h + 2 and 0 <= nc < w + 2:
                if not pad[nr, nc] and not vis[nr, nc]:
                    vis[nr, nc] = True
                    stack.append((nr, nc))
    return ~vis[1:-1, 1:-1]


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
    sb = 0.0
    wb = 0.0
    mv = 0.0
    th = 128.0

    for i in range(256):
        wb += hist[i]
        if wb == 0:
            continue
        wf = tot - wb
        if wf == 0:
            break
        sb += i * hist[i]
        vb = wb * wf * ((sb / wb) - ((stot - sb) / wf)) ** 2
        if vb > mv:
            mv = vb
            th = float(i)

    ml = (gray < th) if inv else (gray > th)
    b = max(3, min(h, w) // 20)

    p1 = arr[:b, :].reshape(-1, 3)
    p2 = arr[-b:, :].reshape(-1, 3)
    p3 = arr[:, :b].reshape(-1, 3)
    p4 = arr[:, -b:].reshape(-1, 3)
    brd = np.concatenate((p1, p2, p3, p4), axis=0)

    mc = np.linalg.norm(arr - np.median(brd, axis=0), axis=2) > tol
    m = ml & mc
    if np.sum(m) < 0.02 * h * w:
        m = ml

    m_img = Image.fromarray((m * 255).astype(np.uint8))
    m = np.asarray(m_img.filter(ImageFilter.MedianFilter(5))) >= 128
    if fill:
        m = fill_holes(m)

    ys, xs = np.where(m)
    if len(ys) > 10 and len(xs) > 10:
        y0 = max(0, ys.min() - 2)
        y1 = min(h, ys.max() + 3)
        x0 = max(0, xs.min() - 2)
        x1 = min(w, xs.max() + 3)
        return img.crop((x0, y0, x1, y1)), m[y0:y1, x0:x1]
    return img, m


def extract_video(vid_bytes, num):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(vid_bytes)
        tp = tmp.name

    cap = cv2.VideoCapture(tp)
    tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if tot < num:
        cap.release()
        os.unlink(tp)
        raise RuntimeError("Video je kratke.")

    seg = tot // num
    frames = []
    for i in range(num):
        bs = -1.0
        bf = None
        start_f = i * seg
        end_f = min(tot, (i + 1) * seg)
        step = max(1, seg // 5)
        for idx in range(start_f, end_f, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, f = cap.read()
            if not ok:
                continue
            gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            sc = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if sc > bs:
                bs = sc
                bf = f
        if bf is not None:
            rgb = cv2.cvtColor(bf, cv2.COLOR_BGR2RGB)
            buf = io.BytesIO()
            Image.fromarray(rgb).save(buf, format="PNG")
            frames.append(buf.getvalue())

    cap.release()
    os.unlink(tp)
    return frames


def postprocess(m, size, rot=False, sm=0):
    try:
        m.update_faces(m.nondegenerate_faces())
        m.update_faces(m.unique_faces())
    except Exception:
        pass
    m.remove_unreferenced_vertices()
    if sm > 0 and len(m.vertices) > 0:
        try:
            trimesh.smoothing.filter_laplacian(m, lamb=0.45, iterations=sm)
        except Exception:
            pass
    if rot:
        mat = trimesh.transformations.rotation_matrix(np.radians(90), [1, 0, 0])
        m.apply_transform(mat)
    md = float(np.max(m.extents))
    if md > 1e-5:
        m.apply_scale(size / md)
    if len(m.vertices) > 0:
        b = m.bounds
        shift = [-(b[0][0] + b[1][0]) / 2, -(b[0][1] + b[1][1]) / 2, -b[0][2]]
        m.apply_translation(shift)
    return m


def build_hull(prs, res, sz, inv, tol, fil, sm):
    vol = np.ones((res, res, res), dtype=bool)
    coords = np.linspace(-1.0, 1.0, res, dtype=np.float32)
    X, Y = np.meshgrid(coords, coords, indexing="ij")
    prv = None

    for raw, deg in prs:
        _, m = get_mask(raw, tol, inv, fil)
        sc = (res - 4) / max(m.shape)
        nw = max(1, int(m.shape[1] * sc))
        nh = max(1, int(m.shape[0] * sc))
        m_img = Image.fromarray((m * 255).astype(np.uint8))
        rm = np.asarray(m_img.resize((nw, nh), Image.Resampling.NEAREST)) >= 128

        sq = np.zeros((res, res), dtype=bool)
        ys = (res - nh) // 2
        xs = (res - nw) // 2
        sq[ys:ys + nh, xs:xs + nw] = rm
        sq = np.flipud(sq)
        if prv is None:
            prv = sq

        rad = np.radians(deg)
        u = X * np.cos(rad) + Y * np.sin(rad)
        ui = np.clip(((u + 1.0) * 0.5 * (res - 1)).round().astype(np.int32), 0, res - 1)
        vol &= sq[:, ui].transpose(1, 2, 0)

    if not np.any(vol):
        raise RuntimeError("Prazdny tvar. Uprav citlivost pozadi.")
    m = trimesh.voxel.VoxelGrid(encoding=vol).marching_cubes
    prv_img = Image.fromarray((np.flipud(prv) * 255).astype(np.uint8))
    return postprocess(m, sz, False, sm), prv_img


def build_relief(raw, sz, dp, bs, inv, tol, fil, sm):
    img, m = get_mask(raw, tol, inv, fil)
    sc = 240 / max(img.size)
    w = max(50, int(img.size[0] * sc))
    h = max(50, int(img.size[1] * sc))
    m_img = Image.fromarray((m * 255).astype(np.uint8))
    rm = np.asarray(m_img.resize((w, h), Image.Resampling.NEAREST)) >= 128

    g = img.resize((w, h), Image.Resampling.LANCZOS).convert("L")
    g = ImageOps.autocontrast(g, cutoff=2).filter(ImageFilter.UnsharpMask(1.0, 120, 2))
    lum = np.asarray(g, dtype=np.float32) / 255.0
    if inv:
        lum = 1.0 - lum

    zt = bs + np.power(np.clip(lum, 0.0, 1.0), 0.78) * dp
    zb = np.zeros_like(zt)
    xs = np.linspace(0, sz * (w / max(w, h)), w)
    ys = np.linspace(sz * (h / max(w, h)), 0, h)
    X, Y = np.meshgrid(xs, ys)

    v_top = np.column_stack((X.ravel(), Y.ravel(), zt.ravel()))
    v_bot = np.column_stack((X.ravel(), Y.ravel(), zb.ravel()))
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

    def wall(cnd, a, b, c_, d):
        rr = ri[cnd]
        cc = ci[cnd]
        if len(rr) == 0:
            return np.empty((0, 3), dtype=np.int64)
        bx = rr * w + cc
        return np.vstack((np.column_stack((bx + a, bx + b, bx + c_)), np.column_stack((bx + b, bx + d, bx + c_))))

    w1 = wall(act & ~pa[:-2, 1:-1], 0, 1, n, n + 1)
    w2 = wall(act & ~pa[2:, 1:-1], w, w + n, w + 1, w + n + 1)
    w3 = wall(act & ~pa[1:-1, :-2], 0, n, w, w + n)
    w4 = wall(act & ~pa[1:-1, 2:], 1, w + 1, n + 1, w + n + 1)

    faces = np.vstack((ft, fb, w1, w2, w3, w4))
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    prv = np.asarray(img.resize((w, h), Image.Resampling.LANCZOS)).copy()
    prv[:, :, 3] = np.where(rm, 255, 25)
    return postprocess(mesh, sz, False, sm), Image.fromarray(prv)


def render_3d(m):
    v = m.vertices
    f = m.faces
    lgt = dict(ambient=0.5, diffuse=0.8, roughness=0.3, specular=0.2)
    m3d = go
