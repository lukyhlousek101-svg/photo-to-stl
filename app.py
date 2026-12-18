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
        return np.vstack([np.column_stack([bs+a,bs+b,bs+c_]), np.column_stack([bs+b,bs+d,bs+c_])])
    walls = [wl(act & ~pa[:-2,1:-1],0,1,n,n+1), wl(act & ~pa[2:,1:-1],w,w+n,w+1,w+n+1), wl(act & ~pa[1:-1,:-2],0,n,w,w+n), wl(act & ~pa[1:-1,2:],1,w+1,n+1,w+n+1)]
    mesh = postprocess_mesh(trimesh.Trimesh(vertices=verts, faces=np.vstack([ft, fb]+walls), process=True), w_mm, False)
    prv = np.asarray(f_img.resize((w, h), Image.Resampling.LANCZOS)).copy()
    prv[:, :, 3] = np.where(mask, 255, 25)
    return mesh, Image.fromarray(prv)

def meshy_gen(key, raw, topo="triangle"):
    hd = {"Authorization": f"Bearer {key.strip()}"}
    r = requests.post("https://api.meshy.ai/openapi/v1/image-to-3d", headers=hd, json={"image_url": f"data:image/png;base64,{base64.b64encode(raw).decode()}", "enable_pbr": False, "should_remesh": True, "topology": topo}, timeout=30)
    if r.status_code not in (200, 202): raise RuntimeError(f"Meshy API chyba ({r.status_code}): {r.text}")
    tid = r.json().get("result")
    p = st.progress(0, text="Odesláno na Meshy AI...")
    for _ in range(120):
        time.sleep(3)
        sr = requests.get(f"https://api.meshy.ai/openapi/v1/image-to-3d/{tid}", headers=hd, timeout=20)
        if sr.status_code != 200: continue
        inf = sr.json()
        stt, pct = inf.get("status", ""), int(inf.get("progress", 0))
        p.progress(min(100, pct), text=f"Meshy AI: {stt} ({pct}%)")
        if stt == "SUCCEEDED":
            glb = requests.get(inf["model_urls"]["glb"], timeout=60).content
            p.empty(); return trimesh.load(io.BytesIO(glb), file_type="glb", force="mesh")
        if stt in ("FAILED", "CANCELED"): raise RuntimeError(f"Selhalo: {stt}")
    raise TimeoutError("Časový limit vypršel.")

def render_3d(mesh, style="Limetkový neon"):
    v, f = mesh.vertices, mesh.faces
    cmap = {"Limetkový neon": "#c6f34b", "Hlína (Clay)": "#cbd5e1", "Tyrkysový kov": "#2dd4bf"}
    wire = style == "Drátěný (Wireframe)"
    data = [go.Mesh3d(x=v[:,0], y=v[:,1], z=v[:,2], i=f[:,0], j=f[:,1], k=f[:,2], color=cmap.get(style,"#c6f34b"), opacity=0.22 if wire else 0.98, lighting=dict(ambient=0.45, diffuse=0.88, roughness=0.28, specular=0.45))]
    if wire:
        xe, ye, ze = [], [], []
        for tri in f[::max(1, len(f)//2500)]:
            p = v[tri]; xe += [p[0,0],p[1,0],p[2,0],p[0,0],None]; ye += [p[0,1],p[1,1],p[2,1],p[0,1],None]; ze += [p[0,2],p[1,2],p[2,2],p[0,2],None]
        data.append(go.Scatter3d(x=xe, y=ye, z=ze, mode="lines", line=dict(color="#c6f34b", width=1), hoverinfo="none"))
    fig = go.Figure(data=data)
    fig.update_layout(scene=dict(aspectmode="data", xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False), bgcolor="rgba(0,0,0,0)"), paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=0,r=0,t=0,b=0), height=520, showlegend=False)
    return fig

st.markdown('<div class="hero-title">Co vytvoříte ve <span>3D</span>?</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Multi-View (až 4 pohledy) • opravené zalepení děr • STL / OBJ / GLB</div>', unsafe_allow_html=True)
mode = st.radio("", ["💎 Lokální HD 3D (Multi-View, zdarma)", "🤖 Meshy AI API (vyžaduje platný klíč)"], horizontal=True, label_visibility="collapsed")
left_col, right_col = st.columns([1.08, 1.32], gap="large")

with left_col:
    st.markdown('<div class="studio-card">', unsafe_allow_html=True)
    api_key = st.text_input("🔑 Meshy AI API klíč (msy_...)", type="password", placeholder="msy_...") if mode.startswith("🤖") else ""
    st.markdown("**Nahraj 1–4 pohledy na objekt** *(hlavní je přední)*")
    m1, m2 = st.columns(2, gap="small")
    with m1: st.markdown('<div class="slot-label">📸 Zepředu (hlavní)</div>', unsafe_allow_html=True); img_f = st.file_uploader("F", type=["jpg","jpeg","png"], key="f", label_visibility="collapsed")
    with m2: st.markdown('<div class="slot-label">🔄 Zezadu (volitelné)</div>', unsafe_allow_html=True); img_b = st.file_uploader("B", type=["jpg","jpeg","png"], key="b", label_visibility="collapsed")
    m3, m4 = st.columns(2, gap="small")
    with m3: st.markdown('<div class="slot-label">⬅️ Zleva (volitelné)</div>', unsafe_allow_html=True); img_l = st.file_uploader("L", type=["jpg","jpeg","png"], key="l", label_visibility="collapsed")
    with m4: st.markdown('<div class="slot-label">➡️ Zprava (volitelné)</div>', unsafe_allow_html=True); img_r = st.file_uploader("R", type=["jpg","jpeg","png"], key="r", label_visibility="collapsed")

    scope = st.radio("Co chceš vygenerovat?", ["✂️ Jen objekt (ořez)", "🖼️ Celá fotka"], horizontal=True)
    f_bytes, crop_m, tol, largest, fill = (img_f.getvalue() if img_f else None), "🤖 Auto", 38, True, True
    if img_f and scope.startswith("✂️"):
        crop_m = st.radio("Jak oříznout?", ["🤖 Automatický ořez", "📐 Ruční ořez (rámeček)"], horizontal=True)
        if crop_m.startswith("📐"):
            r1, r2 = st.columns(2)
            with r1: cl = st.slider("Zleva (%)", 0, 45, 20); ct = st.slider("Shora (%)", 0, 45, 20)
            with r2: cr = st.slider("Zprava (%)", 0, 45, 20); cb = st.slider("Zdola (%)", 0, 45, 20)
            f_bytes, bp = crop_bytes(img_f.getvalue(), cl, cr, ct, cb)
            st.image(bp, caption="Zelený rámeček = hlavní pohled", use_container_width=True)
        else:
            tol = st.slider("Citlivost ořezu pozadí", 10, 110, 38, 2)
            fc1, fc2 = st.columns(2)
            with fc1: largest = st.checkbox("Jen největší objekt", value=True)
            with fc2: fill = st.checkbox("Zalepit díry uvnitř", value=True)

    c1, c2 = st.columns(2)
    with c1: t_mm = st.slider("Velikost modelu (mm)", 30, 200, 80, 5)
    with c2:
        if mode.startswith("🤖"): topo = st.selectbox("Síť", ["triangle", "quad"])
        else: res = st.selectbox("Rozlišení (po ořezu)", [180, 240, 320, 400], index=1, format_func=lambda x: f"{x} px (HD)")

    if not mode.startswith("🤖"):
        dbl = st.checkbox("🪙 Oboustranný 3D model (plný objem)", value=True)
        with st.expander("⚙️ Pokročilé nastavení"):
            h_mm = st.slider("Hloubka / tloušťka (mm)", 4.0, 30.0, 14.0, 0.5)
            base_mm = st.slider("Základna (mm)", 0.5, 6.0, 2.0, 0.5)
            gamma = st.slider("Gamma", 0.4, 1.5, 0.78, 0.05)
            smooth = st.slider("Vyhlazení", 0.0, 2.5, 0.7, 0.1)
            sharp = st.slider("Doostření detailů", 0, 250, 120, 10)
            bevel = st.checkbox("Zkosené hrany (Bevel)", value=True)
            inv = st.checkbox("Invertovat (tmavý objekt)", value=True)

    name = st.text_input("Název souboru", value="muj_3d_model")
    gen = st.button("Generovat 3D model →", disabled=(img_f is None))
    st.markdown("</div>", unsafe_allow_html=True)

with right_col:
    st.markdown('<div class="studio-card">', unsafe_allow_html=True)
    vstyle = st.selectbox("Styl", ["Limetkový neon", "Hlína (Clay)", "Tyrkysový kov", "Drátěný (Wireframe)"], label_visibility="collapsed")
    if gen and f_bytes:
        vc = sum(x is not None for x in [img_f, img_b, img_l, img_r])
        if mode.startswith("🤖") and api_key.strip():
            try:
                mesh = postprocess_mesh(meshy_gen(api_key, f_bytes, topo), float(t_mm), True)
                st.session_state.update({"m": mesh, "n": name, "e": "Meshy AI", "mk": None})
            except Exception as ex: st.error(f"Meshy AI selhalo: {ex}")
        else:
            with st.spinner(f"Generuji Multi-View 3D model ({vc}/4 pohledů)..."):
                mesh, mk = build_mv(
                    f_bytes, img_b.getvalue() if img_b else None, img_l.getvalue() if img_l else None, img_r.getvalue() if img_r else None,
                    int(res) if not mode.startswith("🤖") else 240, float(t_mm), float(h_mm) if not mode.startswith("🤖") else 14.0,
                    float(base_mm) if not mode.startswith("🤖") else 2.0, inv if not mode.startswith("🤖") else True, scope.startswith("✂️"),
                    int(tol), float(gamma) if not mode.startswith("🤖") else 0.78, float(smooth) if not mode.startswith("🤖") else 0.7,
                    int(sharp) if not mode.startswith("🤖") else 120, bevel if not mode.startswith("🤖") else True, dbl if not mode.startswith("🤖") else True,
                    largest, fill,
                )
                st.session_state.update({"m": mesh, "n": name, "e": f"Lokální HD ({vc}/4)", "mk": mk})
    if "m" in st.session_state:
        m = st.session_state["m"]; e = m.extents
        st.markdown(f'<span class="stat-pill">✅ {st.session_state["e"]}</span><span class="stat-pill">📐 {e[0]:.1f} × {e[1]:.1f} × {e[2]:.1f} mm</span><span class="stat-pill">🔺 {len(m.faces):,} trojúhelníků</span>', unsafe_allow_html=True)
        st.plotly_chart(render_3d(m, vstyle), use_container_width=True)
        if st.session_state.get("mk") is not None:
            with st.expander("Zobrazit náhled ořezu (po zalepení děr)"): st.image(st.session_state["mk"], use_container_width=True)
        sb, ob, gb = io.BytesIO(), io.BytesIO(), io.BytesIO()
        m.export(sb, file_type="stl"); m.export(ob, file_type="obj"); m.export(gb, file_type="glb")
        fn = st.session_state.get("n", "muj_3d_model")
        d1, d2, d3 = st.columns(3)
        with d1: st.download_button("⬇️ .STL", sb.getvalue(), f"{fn}.stl", "application/octet-stream")
        with d2: st.download_button("⬇️ .OBJ", ob.getvalue(), f"{fn}.obj", "text/plain")
        with d3: st.download_button("⬇️ .GLB", gb.getvalue(), f"{fn}.glb", "model/gltf-binary")
    else:
        st.markdown('<div style="text-align:center;color:#94a3b8;padding:140px 20px;"><div style="font-size:3rem;margin-bottom:12px;">🧊</div>Nahraj vlevo <b>Zepředu</b> (a případně další pohledy) a klikni na <b>Generovat 3D model →</b>.</div>', unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
