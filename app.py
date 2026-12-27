import base64, io, os, tempfile, time, cv2, requests
import numpy as np
from PIL import Image, ImageFilter, ImageOps
import streamlit as st
import trimesh
import plotly.graph_objects as go
from streamlit_cropper import st_cropper

st.set_page_config(page_title="3D Scanner Pro", page_icon="🧊", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
.stApp { background: #0b0f19; color: #f1f5f9; font-family: 'Inter', sans-serif; }
.main-header { font-size: 2.4rem; font-weight: 800; background: linear-gradient(90deg, #3b82f6, #10b981); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 0px; }
.sub-header { color: #64748b; font-size: 1rem; margin-bottom: 2rem; }
.stTabs [data-baseweb="tab-list"] { gap: 8px; background-color: #1e293b; padding: 10px; border-radius: 12px; }
.stTabs [data-baseweb="tab"] { background-color: transparent; border-radius: 8px; padding: 10px 20px; color: #94a3b8; }
.stTabs [aria-selected="true"] { background-color: #3b82f6 !important; color: white !important; font-weight: bold; }
div.stButton > button { background: #10b981 !important; color: #fff !important; border: none !important; border-radius: 8px !important; padding: 0.8rem !important; font-weight: bold !important; width: 100%; transition: all 0.3s; }
div.stButton > button:hover { background: #059669 !important; transform: translateY(-2px); }
div.stDownloadButton > button { background: #1e293b !important; color: #38bdf8 !important; border: 1px solid #38bdf8 !important; border-radius: 8px !important; width: 100%; }
.metric-box { background: #1e293b; padding: 15px; border-radius: 10px; text-align: center; border: 1px solid #334155; }
.metric-val { font-size: 1.5rem; font-weight: bold; color: #10b981; }
.metric-lbl { font-size: 0.8rem; color: #94a3b8; text-transform: uppercase; }
</style>
""", unsafe_allow_html=True)

# --- JÁDRO A VÝPOČTY ---
def postprocess(m, size_mm, rot_ai=False, smooth=0):
    try: m.update_faces(m.nondegenerate_faces()); m.update_faces(m.unique_faces())
    except: pass
    m.remove_unreferenced_vertices()
    if smooth > 0 and len(m.vertices) > 0:
        try: trimesh.smoothing.filter_laplacian(m, lamb=0.4, iterations=smooth)
        except: pass
    if rot_ai: m.apply_transform(trimesh.transformations.rotation_matrix(np.radians(90), [1, 0, 0]))
    if float(np.max(m.extents)) > 1e-5: m.apply_scale(size_mm / float(np.max(m.extents)))
    b = m.bounds
    if len(m.vertices) > 0: m.apply_translation([-(b[0][0]+b[1][0])/2, -(b[0][1]+b[1][1])/2, -b[0][2]])
    return m

def get_mask(raw, tol, inv, fill):
    img = Image.open(io.BytesIO(raw)).convert("RGBA")
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    g = np.asarray(ImageOps.autocontrast(img.convert("L"), cutoff=2).filter(ImageFilter.GaussianBlur(1.0)), dtype=np.float32)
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
    ml = (g < th) if inv else (g > th)
    b = max(3, min(h, w) // 20)
    brd = np.concatenate([arr[:b,:].reshape(-1,3), arr[-b:,:].reshape(-1,3), arr[:,:b].reshape(-1,3), arr[:,-b:].reshape(-1,3)], axis=0)
    mc = np.linalg.norm(arr - np.median(brd, axis=0), axis=2) > tol
    mask = ml & mc
    if np.sum(mask) < 0.02 * h * w: mask = ml
    mask = np.asarray(Image.fromarray((mask*255).astype(np.uint8)).filter(ImageFilter.MedianFilter(5))) >= 128
    if fill:
        pad = np.pad(mask, 1, constant_values=False)
        vis, stck = np.zeros_like(pad, dtype=bool), [(0, 0)]
        vis[0, 0] = True
        while stck:
            r, c = stck.pop()
            for nr, nc in ((r-1,c),(r+1,c),(r,c-1),(r,c+1)):
                if 0 <= nr < h+2 and 0 <= nc < w+2 and not pad[nr, nc] and not vis[nr, nc]:
                    vis[nr, nc] = True; stck.append((nr, nc))
        mask = ~vis[1:-1, 1:-1]
    ys, xs = np.where(mask)
    if len(ys) > 10 and len(xs) > 10:
        y0, y1, x0, x1 = max(0, ys.min()-2), min(h, ys.max()+3), max(0, xs.min()-2), min(w, xs.max()+3)
        return img.crop((x0, y0, x1, y1)), mask[y0:y1, x0:x1]
    return img, mask

def build_visual_hull(frames, res, size, inv, tol, fill, smooth):
    vol = np.ones((res, res, res), dtype=bool)
    coords = np.linspace(-1.0, 1.0, res, dtype=np.float32)
    X, Y = np.meshgrid(coords, coords, indexing="ij")
    prv = None
    for raw, deg in frames:
        _, m = get_mask(raw, tol, inv, fill)
        sc = (res - 4) / max(m.shape)
        nw, nh = max(1, int(m.shape[1]*sc)), max(1, int(m.shape[0]*sc))
        sq = np.zeros((res, res), dtype=bool)
        y0, x0 = (res - nh)//2, (res - nw)//2
        sq[y0:y0+nh, x0:x0+nw] = np.asarray(Image.fromarray((m*255).astype(np.uint8)).resize((nw, nh), Image.Resampling.NEAREST)) >= 128
        sq = np.flipud(sq)
        if prv is None: prv = sq
        rad = np.radians(deg)
        u = X * np.cos(rad) + Y * np.sin(rad)
        ui = np.clip(((u + 1.0) * 0.5 * (res - 1)).round().astype(np.int32), 0, res - 1)
        vol &= sq[:, ui].transpose(1, 2, 0)
    if not np.any(vol): raise RuntimeError("Prázdný průnik. Zkus snížit citlivost pozadí.")
    mesh = trimesh.voxel.VoxelGrid(encoding=vol).marching_cubes
    return postprocess(mesh, size, False, smooth), Image.fromarray((np.flipud(prv)*255).astype(np.uint8))

def build_relief(raw, size, h_mm, base_mm, inv, tol, fill, smooth):
    img, m = get_mask(raw, tol, inv, fill)
    sc = 240 / max(img.size)
    w, h = max(50, int(img.size[0]*sc)), max(50, int(img.size[1]*sc))
    mask = np.asarray(Image.fromarray((m*255).astype(np.uint8)).resize((w, h), Image.Resampling.NEAREST)) >= 128
    g = ImageOps.autocontrast(img.resize((w, h), Image.Resampling.LANCZOS).convert("L"), cutoff=2)
    lum = np.asarray(g.filter(ImageFilter.UnsharpMask(1.0, 120, 2)), dtype=np.float32) / 255.0
    lf = np.power(np.clip(1.0 - lum if inv else lum, 0.0, 1.0), 0.78)
    zt = base_mm + lf * h_mm
    zb = np.zeros_like(zt)
    X, Y = np.meshgrid(np.linspace(0, size*(w/max(w,h)), w), np.linspace(size*(h/max(w,h)), 0, h))
    verts = np.vstack([np.column_stack([X.ravel(), Y.ravel(), zt.ravel()]), np.column_stack([X.ravel(), Y.ravel(), zb.ravel()])])
    n = w * h
    ri, ci = np.meshgrid(np.arange(h-1), np.arange(w-1), indexing="ij")
    act = mask[:-1,:-1] & mask[:-1,1:] & mask[1:,:-1] & mask[1:,1:]
    r, c = ri[act], ci[act]
    t00, t01, t10, t11 = r*w+c, r*w+c+1, r*w+c+w, r*w+c+w+1
    b00, b01, b10, b11 = t00+n, t01+n, t10+n, t11+n
    ft = np.vstack([np.column_stack([t00,t10,t01]), np.column_stack([t01,t10,t11])])
    fb = np.vstack([np.column_stack([b00,b01,b10]), np.column_stack([b01,b11,b10])])
    pa = np.pad(act, 1, constant_values=False)
    def wl(cnd, a, b, c_, d):
        rr, cc = ri[cnd], ci[cnd]
        if len(rr)==0: return np.empty((0,3), dtype=np.int64)
        bs = rr*w+cc
        return np.vstack([np.column_stack([bs+a,bs+b,bs+c_]), np.column_stack([bs+b,bs+d,bs+c_])])
    walls = [wl(act & ~pa[:-2,1:-1],0,1,n,n+1), wl(act & ~pa[2:,1:-1],w,w+n,w+1,w+n+1), wl(act & ~pa[1:-1,:-2],0,n,w,w+n), wl(act & ~pa[1:-1,2:],1,w+1,n+1,w+n+1)]
    mesh = trimesh.Trimesh(vertices=verts, faces=np.vstack([ft, fb]+walls), process=True)
    prv = np.asarray(img.resize((w, h), Image.Resampling.LANCZOS)).copy()
    prv[:, :, 3] = np.where(mask, 255, 25)
    return postprocess(mesh, size, False, smooth), Image.fromarray(prv)

def extract_vid(vid, n_frames):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(vid); tp = tmp.name
    cap = cv2.VideoCapture(tp)
    tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if tot < n_frames: cap.release(); os.unlink(tp); raise RuntimeError("Video je příliš krátké.")
    seg, frames = tot // n_frames, []
    for i in range(n_frames):
        st, en = i*seg, min(tot, (i+1)*seg)
        best_sc, best_f = -1.0, None
        for idx in range(st, en, max(1, (en-st)//5)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx); ok, frm = cap.read()
            if not ok: continue
            sc = float(cv2.Laplacian(cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
            if sc > best_sc: best_sc, best_f = sc, frm
        if best_f is not None:
            buf = io.BytesIO(); Image.fromarray(cv2.cvtColor(best_f, cv2.COLOR_BGR2RGB)).save(buf, format="PNG")
            frames.append(buf.getvalue())
    cap.release(); os.unlink(tp)
    return frames

def render_3d(mesh):
    v, f = mesh.vertices, mesh.faces
    return go.Figure(data=[go.Mesh3d(x=v[:,0], y=v[:,1], z=v[:,2], i=f[:,0], j=f[:,1], k=f[:,2], color="#38bdf8", flatshading=True, lighting=dict(ambient=0.5, diffuse=0.8, roughness=0.3, specular=0.2))]).update_layout(scene=dict(aspectmode="data", xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False)), paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=0,r=0,t=0,b=0), height=450)

# --- UI APP ---
st.markdown('<div class="main-header">3D Scanner Pro</div><div class="sub-header">Profesionální digitalizace objektů pro 3D tisk</div>', unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ Expertní nastavení")
    t_mm = st.number_input("Cílová velikost (mm)", min_value=10, max_value=300, value=80)
    tol = st.slider("Citlivost ořezu pozadí", 10, 100, 45)
    inv = st.checkbox("Tmavý objekt (Invertovat logiku)", value=True)
    fill = st.checkbox("Ignorovat vnitřní díry (text)", value=True)
    smooth = st.slider("Vyhlazení sítě (Laplacian)", 0, 5, 2)
    st.markdown("---")
    st.subheader("Jen pro Reliéf (Záložka 2)")
    r_h = st.slider("Hloubka reliéfu (mm)", 2.0, 20.0, 8.0)
    r_b = st.slider("Tloušťka podstavy (mm)", 0.5, 5.0, 1.5)
    st.markdown("---")
    api_key = st.text_input("🔑 Meshy AI API klíč", type="password")

col1, col2 = st.columns([1.1, 1.4], gap="large")

with col1:
    t1, t2, t3 = st.tabs(["🎥 360° Video Sken", "🪙 HD Reliéf (s textem)", "🤖 Meshy AI"])
    f_bytes, eng, gen_btn = None, "", False
    
    with t1:
        st.info("Natoč objekt ze všech stran (5–10 s). Aplikace z videa vyřeže skutečný prostorový 3D tvar.")
        vf = st.file_uploader("Nahrát video (MP4/MOV)", type=["mp4", "mov"], key="v")
        n_fr = st.slider("Počet úhlů (kvalita tvaru)", 4, 16, 8)
        if st.button("🚀 Spustit 3D Video Sken", type="primary", use_container_width=True, disabled=not vf):
            eng, f_bytes = "video", vf.getvalue(); gen_btn = True

    with t2:
        st.info("Ideální pro mince, loga, nebo zachování nápisů (např. baterka). Vytlačí hloubku z fotky.")
        im_r = st.file_uploader("Nahrát 1 fotku (JPG/PNG)", type=["jpg", "png"], key="r1")
        if im_r:
            st.caption("Ořízni přesně objekt:")
            crp = st_cropper(Image.open(io.BytesIO(im_r.getvalue())).convert("RGB"), realtime_update=True, box_color="#38bdf8")
            b = io.BytesIO(); crp.save(b, format="PNG"); f_bytes = b.getvalue()
        if st.button("🚀 Vytvořit HD Reliéf", type="primary", use_container_width=True, disabled=not f_bytes):
            eng = "relief"; gen_btn = True

    with t3:
        st.info("Vysoce detailní AI model v cloudu.")
        im_ai = st.file_uploader("Nahrát fotku pro AI", type=["jpg", "png"], key="a1")
        if st.button("🚀 Odeslat do Meshy AI", type="primary", use_container_width=True, disabled=(not im_ai or not api_key)):
            eng, f_bytes = "ai", im_ai.getvalue(); gen_btn = True

with col2:
    if gen_btn:
        try:
            if eng == "video":
                with st.spinner("1/2: Analyzuji video a vybírám nejostřejší snímky..."):
                    frs = extract_vid(f_bytes, n_fr)
                with st.spinner(f"2/2: Sestavuji 3D Visual Hull z {len(frs)} úhlů..."):
                    pairs = list(zip(frs, np.linspace(0, 360, len(frs), endpoint=False)))
                    mesh, prv = build_visual_hull(pairs, 64, float(t_mm), inv, int(tol), fill, int(smooth))
                    st.session_state.update({"m": mesh, "p": prv, "stat": f"360° Sken ({len(frs)} úhlů)"})
            elif eng == "relief":
                with st.spinner("Generuji HD Reliéf..."):
                    mesh, prv = build_relief(f_bytes, float(t_mm), float(r_h), float(r_b), inv, int(tol), fill, int(smooth))
                    st.session_state.update({"m": mesh, "p": prv, "stat": "HD Reliéf"})
            elif eng == "ai":
                with st.spinner("AI pracuje (může trvat 2 minuty)..."):
                    hd = {"Authorization": f"Bearer {api_key.strip()}"}
                    r = requests.post("https://api.meshy.ai/openapi/v1/image-to-3d", headers=hd, json={"image_url": f"data:image/png;base64,{base64.b64encode(f_bytes).decode()}", "enable_pbr": False, "should_remesh": True, "topology": "triangle"}, timeout=30)
                    tid = r.json().get("result")
                    for _ in range(60):
                        time.sleep(3); sr = requests.get(f"https://api.meshy.ai/openapi/v1/image-to-3d/{tid}", headers=hd)
                        if sr.status_code == 200 and sr.json().get("status") == "SUCCEEDED":
                            mesh = trimesh.load(io.BytesIO(requests.get(sr.json()["model_urls"]["glb"]).content), file_type="glb", force="mesh")
                            mesh = postprocess(mesh, float(t_mm), True, 0)
                            st.session_state.update({"m": mesh, "p": None, "stat": "Meshy AI"})
                            break
        except Exception as e: st.error(f"Chyba: {e}")

    if "m" in st.session_state:
        m = st.session_state["m"]; e = m.extents
        c1, c2, c3 = st.columns(3)
        c1.markdown(f'<div class="metric-box"><div class="metric-lbl">Zdroj dat</div><div class="metric-val" style="color:#38bdf8;">{st.session_state["stat"]}</div></div>', unsafe_allow_html=True)
        c2.markdown(f'<div class="metric-box"><div class="metric-lbl">Velikost (X, Y, Z)</div><div class="metric-val">{e[0]:.1f} × {e[1]:.1f} × {e[2]:.1f}</div></div>', unsafe_allow_html=True)
        c3.markdown(f'<div class="metric-box"><div class="metric-lbl">Trojúhelníky</div><div class="metric-val">{len(m.faces):,}</div></div>', unsafe_allow_html=True)
        st.plotly_chart(render_3d(m), use_container_width=True)
        
        sb = io.BytesIO(); m.export(sb, file_type="stl")
        ob = io.BytesIO(); m.export(ob, file_type="obj")
        d1, d2 = st.columns(2)
        d1.download_button("⬇️ Stáhnout .STL (pro 3D tisk)", sb.getvalue(), "model.stl", "application/octet-stream")
        d2.download_button("⬇️ Stáhnout .OBJ", ob.getvalue(), "model.obj", "text/plain")
    else:
        st.markdown('<div style="text-align:center; padding:100px 20px; color:#64748b;"><h4>Aplikace je připravena</h4>Vyber záložku vlevo, nahraj data a spusť skenování.</div>', unsafe_allow_html=True)
