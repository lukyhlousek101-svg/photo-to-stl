import base64, io, os, tempfile, time, cv2, requests
import numpy as np, plotly.graph_objects as go, streamlit as st, trimesh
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
        for nr, nc in ((r-1,c), (r+1,c), (r,c-1), (r,c+1)):
            if 0<=nr<h+2 and 0<=nc<w+2 and not p[nr,nc] and not v[nr,nc]:
                v[nr,nc] = True; s.append((nr,nc))
    return ~v[1:-1, 1:-1]

def get_mask(raw, tol, inv, fill):
    img = Image.open(io.BytesIO(raw)).convert("RGBA")
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    gray = np.asarray(ImageOps.autocontrast(img.convert("L"), cutoff=2).filter(ImageFilter.GaussianBlur(1.0)), dtype=np.float32)
    hist, _ = np.histogram(gray.ravel(), bins=256, range=(0, 256))
    tot, stot = gray.size, np.dot(np.arange(256), hist)
    sb = wb = mv = 0.0; th = 128.0
    for i in range(256):
        wb += hist[i]
        if wb == 0: continue
        wf = tot - wb
        if wf == 0: break
        sb += i * hist[i]
        vb = wb * wf * ((sb/wb) - ((stot-sb)/wf))**2
        if vb > mv: mv, th = vb, float(i)
    ml = (gray < th) if inv else (gray > th)
    b = max(3, min(h, w) // 20)
    brd = np.concatenate([arr[:b,:].reshape(-1,3), arr[-b:,:].reshape(-1,3), arr[:,:b].reshape(-1,3), arr[:,-b:].reshape(-1,3)], axis=0)
    mc = np.linalg.norm(arr - np.median(brd, axis=0), axis=2) > tol
    m = ml & mc
    if np.sum(m) < 0.02 * h * w: m = ml
    m = np.asarray(Image.fromarray((m*255).astype(np.uint8)).filter(ImageFilter.MedianFilter(5))) >= 128
    if fill: m = fill_holes(m)
    ys, xs = np.where(m)
    if len(ys)>10 and len(xs)>10:
        y0, y1, x0, x1 = max(0, ys.min()-2), min(h, ys.max()+3), max(0, xs.min()-2), min(w, xs.max()+3)
        return img.crop((x0, y0, x1, y1)), m[y0:y1, x0:x1]
    return img, m

def ext_vid(vid_bytes, num):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(vid_bytes); tp = tmp.name
    cap = cv2.VideoCapture(tp)
    tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if tot < num: 
        cap.release()
        os.unlink(tp)
        raise RuntimeError("Video moc kratke.")
    seg = tot // num; frames = []
    for i in range(num):
        bs, bf = -1.0, None
        for idx in range(i*seg, min(tot, (i+1)*seg), max(1, seg//5)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx); ok, f = cap.read()
            if not ok: continue
            sc = float(cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
            if sc > bs: bs, bf = sc, f
        if bf is not None:
            b = io.BytesIO(); Image.fromarray(cv2.cvtColor(bf, cv2.COLOR_BGR2RGB)).save(b, format="PNG")
            frames.append(b.getvalue())
    cap.release(); os.unlink(tp)
    return frames

def post_m(m, size, rot=False, sm=0):
    try: m.update_faces(m.nondegenerate_faces()); m.update_faces(m.unique_faces())
    except: pass
    m.remove_unreferenced_vertices()
    if sm > 0 and len(m.vertices) > 0:
        try: trimesh.smoothing.filter_laplacian(m, lamb=0.45, iterations=sm)
        except: pass
    if rot: m.apply_transform(trimesh.transformations.rotation_matrix(np.radians(90), [1,0,0]))
    md = float(np.max(m.extents))
    if md > 1e-5: m.apply_scale(size / md)
    if len(m.vertices) > 0:
        b = m.bounds; m.apply_translation([-(b[0][0]+b[1][0])/2, -(b[0][1]+b[1][1])/2, -b[0][2]])
    return m

def b_hull(prs, res, sz, inv, tol, fil, sm):
    vol = np.ones((res, res, res), dtype=bool)
    X, Y = np.meshgrid(np.linspace(-1.0, 1.0, res, dtype=np.float32), np.linspace(-1.0, 1.0, res, dtype=np.float32), indexing="ij")
    prv = None
    for raw, deg in prs:
        _, m = get_mask(raw, tol, inv, fil)
        sc = (res - 4) / max(m.shape)
        nw, nh = max(1, int(m.shape[1]*sc)), max(1, int(m.shape[0]*sc))
        rm = np.asarray(Image.fromarray((m*255).astype(np.uint8)).resize((nw, nh), Image.Resampling.NEAREST)) >= 128
        sq = np.zeros((res, res), dtype=bool)
        sq[(res-nh)//2:(res-nh)//2+nh, (res-nw)//2:(res-nw)//2+nw] = rm
        sq = np.flipud(sq)
        if prv is None: prv = sq
        rad = np.radians(deg)
        ui = np.clip((((X*np.cos(rad)+Y*np.sin(rad)) + 1.0)*0.5*(res-1)).round().astype(np.int32), 0, res-1)
        vol &= sq[:, ui].transpose(1, 2, 0)
    if not np.any(vol): raise RuntimeError("Prazdne")
    m = trimesh.voxel.VoxelGrid(encoding=vol).marching_cubes
    return post_m(m, sz, False, sm), Image.fromarray((np.flipud(prv)*255).astype(np.uint8))

def b_rel(raw, sz, dp, bs, inv, tol, fil, sm):
    img, m = get_mask(raw, tol, inv, fil)
    sc = 240 / max(img.size)
    w, h = max(50, int(img.size[0]*sc)), max(50, int(img.size[1]*sc))
    rm = np.asarray(Image.fromarray((m*255).astype(np.uint8)).resize((w, h), Image.Resampling.NEAREST)) >= 128
    lum = np.asarray(ImageOps.autocontrast(img.resize((w, h), Image.Resampling.LANCZOS).convert("L"), cutoff=2).filter(ImageFilter.UnsharpMask(1.0, 120, 2)), dtype=np.float32) / 255.0
    if inv: lum = 1.0 - lum
    zt = bs + np.power(np.clip(lum, 0.0, 1.0), 0.78) * dp
    zb = np.zeros_like(zt)
    X, Y = np.meshgrid(np.linspace(0, sz*(w/max(w,h)), w), np.linspace(sz*(h/max(w,h)), 0, h))
    v = np.vstack([np.column_stack([X.ravel(), Y.ravel(), zt.ravel()]), np.column_stack([X.ravel(), Y.ravel(), zb.ravel()])])
    n = w * h
    ri, ci = np.meshgrid(np.arange(h-1), np.arange(w-1), indexing="ij")
    act = rm[:-1,:-1] & rm[:-1,1:] & rm[1:,:-1] & rm[1:,1:]
    r, c = ri[act], ci[act]
    t00, t01, t10, t11 = r*w+c, r*w+c+1, r*w+c+w, r*w+c+w+1
    b00, b01, b10, b11 = t00+n, t01+n, t10+n, t11+n
    ft = np.vstack([np.column_stack([t00,t10,t01]), np.column_stack([t01,t10,t11])])
    fb = np.vstack([np.column_stack([b00,b01,b10]), np.column_stack([b01,b11,b10])])
    pa = np.pad(act, 1, constant_values=False)
    def wl(cnd, a, b, c_, d):
        rr, cc = ri[cnd], ci[cnd]
        if len(rr)==0: return np.empty((0,3), dtype=np.int64)
        bx = rr*w+cc
        return np.vstack([np.column_stack([bx+a, bx+b, bx+c_]), np.column_stack([bx+b, bx+d, bx+c_])])
    ws = [wl(act & ~pa[:-2,1:-1],0,1,n,n+1), wl(act & ~pa[2:,1:-1],w,w+n,w+1,w+n+1), wl(act & ~pa[1:-1,:-2],0,n,w,w+n), wl(act & ~pa[1:-1,2:],1,w+1,n+1,w+n+1)]
    m = trimesh.Trimesh(vertices=v, faces=np.vstack([ft, fb] + ws), process=True)
    prv = np.asarray(img.resize((w,h), Image.Resampling.LANCZOS)).copy(); prv[:,:,3] = np.where(rm, 255, 25)
    return post_m(m, sz, False, sm), Image.fromarray(prv)

def rndr(m):
    v, f = m.vertices, m.faces
    fig = go.Figure(data=[go.Mesh3d(x=v[:,0], y=v[:,1], z=v[:,2], i=f[:,0], j=f[:,1], k=f[:,2], color="#38bdf8", flatshading=True, lighting=dict(ambient=0.5, diffuse=0.8, roughness=0.3, specular=0.2))])
    fig.update_layout(scene=dict(aspectmode="data", xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False)), paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=0, r=0, t=0, b=0), height=460)
    return fig

st.markdown('<div class="main-header">3D Scanner Pro</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Profesionální digitalizace objektů do STL / OBJ / GLB</div>', unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ Expertní nastavení")
    c_sz = st.number_input("Cílová velikost (mm)", 10, 300, 80)
    c_tol = st.slider("Citlivost detekce pozadí", 10, 100, 45)
    c_inv = st.checkbox("Invertovat (pro tmavé objekty)", value=True)
    c_fill = st.checkbox("Zalepit díry uvnitř (text)", value=True)
    c_sm = st.slider("Vyhlazení sítě", 0, 8, 2)
    st.markdown("---")
    st.subheader("Jen pro HD Reliéf")
    c_dp = st.slider("Hloubka reliéfu (mm)", 2.0, 20.0, 8.0)
    c_bs = st.slider("Tloušťka podstavy (mm)", 0.5, 5.0, 1.5)
    st.markdown("---")
    c_api = st.
