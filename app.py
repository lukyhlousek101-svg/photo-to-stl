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

st.set_page_config(page_title="Photo to STL Pro | 3D Scanner Studio", page_icon="🧊", layout="wide", initial_sidebar_state="collapsed")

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

def postprocess_mesh(mesh, size_mm=80.0, rot_ai=False, smooth_iters=2):
    m = mesh.copy()
    try: m.update_faces(m.nondegenerate_faces())
    except Exception: pass
    try: m.update_faces(m.unique_faces())
    except Exception: pass
    m.remove_unreferenced_vertices()
    if smooth_iters > 0 and len(m.vertices) > 0:
        try: trimesh.smoothing.filter_laplacian(m, lamb=0.45, iterations=smooth_iters)
        except Exception: pass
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

def mask_to_square(mask, n):
    h, w = mask.shape
    scale = (n - 4) / max(h, w)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).resize((nw, nh), Image.Resampling.NEAREST)) >= 128
    canvas = np.zeros((n, n), dtype=bool)
    y0, x0 = (n - nh) // 2, (n - nw) // 2
    canvas[y0:y0+nh, x0:x0+nw] = resized
    return canvas

def extract_sharp_frames(video_bytes, num_frames=8):
    """Rozdělí video na úseky a z každého vybere nejostřejší snímek."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(video_bytes)
        tmp_path = tmp.name
    cap = cv2.VideoCapture(tmp_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < num_frames:
        cap.release(); os.unlink(tmp_path)
        raise RuntimeError("Video je příliš krátké.")

    seg = total // num_frames
    frames_bytes = []
    for i in range(num_frames):
        start, end = i * seg, min(total, (i + 1) * seg)
        step = max(1, (end - start) // 6)
        best_score, best_frame = -1.0, None
        for idx in range(start, end, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frm = cap.read()
            if not ok: continue
            gray = cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY)
            score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if score > best_score:
                best_score, best_frame = score, frm
        if best_frame is not None:
            rgb = cv2.cvtColor(best_frame, cv2.COLOR_BGR2RGB)
            buf = io.BytesIO()
            Image.fromarray(rgb).save(buf, format="PNG")
            frames_bytes.append(buf.getvalue())
    cap.release()
    os.unlink(tmp_path)
    return frames_bytes

def build_visual_hull_angles(frames_with_angles, vox_res=56, size_mm=80.0, inv=True, tol=38, largest=True, fill=True, smooth_iters=3):
    """Skutečný 3D Visual Hull ze seznamu (raw_bytes, úhel_ve_stupních) kolem osy Z."""
    vol = np.ones((vox_res, vox_res, vox_res), dtype=bool)
    coords = np.linspace(-1.0, 1.0, vox_res, dtype=np.float32)
    X, Y = np.meshgrid(coords, coords, indexing="ij")
    first_mask = None

    for raw, deg in frames_with_angles:
        _, m = extract_obj(raw, tol, inv, True, largest, fill)
        sq = np.flipud(mask_to_square(m, vox_res))  # [Z, U]
        if first_mask is None:
            first_mask = np.flipud(sq)
        rad = np.radians(deg)
        u = X * np.cos(rad) + Y * np.sin(rad)
        ui = np.clip(((u + 1.0) * 0.5 * (vox_res - 1)).round().astype(np.int32), 0, vox_res - 1)
        # Promítnutí 2D siluety [Z, U] do 3D [X, Y, Z]
        proj = sq[:, ui].transpose(1, 2, 0)
        vol &= proj

    if not np.any(vol):
        raise RuntimeError("Průnik pohledů je prázdný – zkus upravit citlivost ořezu pozadí nebo světlo.")

    mesh = trimesh.voxel.VoxelGrid(encoding=vol).marching_cubes
    return postprocess_mesh(mesh, size_mm=size_mm, rot_ai=False, smooth_iters=smooth_iters), Image.fromarray((first_mask * 255).astype(np.uint8))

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
st.markdown('<div class="hero-sub">360° sken z videa (auto výběr ostrých snímků) • Visual Hull (4 fotky) • STL / OBJ / GLB</div>', unsafe_allow_html=True)

mode = st.radio(
    "",
    ["🎥 360° Sken z videa (zdarma)", "🧊 Fotky (4 pohledy, zdarma)", "🤖 Meshy AI API (klíč)"],
    horizontal=True,
    label_visibility="collapsed",
)

left_col, right_col = st.columns([1.08, 1.32], gap="large")

with left_col:
    st.markdown('<div class="studio-card">', unsafe_allow_html=True)
    api_key = st.text_input("🔑 Meshy AI API klíč (msy_...)", type="password", placeholder="msy_...") if mode.startswith("🤖") else ""

    video_file = None
    img_f = img_b = img_l = img_r = None
    f_bytes = None
    n_frames = 8

    if mode.startswith("🎥"):
        st.markdown("**Natoč mobilem krátké video (5–10 s), jak obcházíš objekt dokola**")
        video_file = st.file_uploader("Nahraj video (MP4 / MOV)", type=["mp4", "mov", "avi"])
        n_frames = st.slider("Počet automaticky vybraných ostrých snímků", 4, 16, 8, 2)
        if video_file is not None:
            st.video(video_file)
    else:
        st.markdown("**Nahraj pohledy na objekt** *(pro přesný 3D tvar nahraj aspoň **Zepředu** + **Zleva**)*")
        m1, m2 = st.columns(2, gap="small")
        with m1: st.markdown('<div class="slot-label">📸 Zepředu (hlavní)</div>', unsafe_allow_html=True); img_f = st.file_uploader("F", type=["jpg","jpeg","png"], key="f", label_visibility="collapsed")
        with m2: st.markdown('<div class="slot-label">🔄 Zezadu (volitelné)</div>', unsafe_allow_html=True); img_b = st.file_uploader("B", type=["jpg","jpeg","png"], key="b", label_visibility="collapsed")
        m3, m4 = st.columns(2, gap="small")
        with m3: st.markdown('<div class="slot-label">⬅️ Zleva (hloubka 3D)</div>', unsafe_allow_html=True); img_l = st.file_uploader("L", type=["jpg","jpeg","png"], key="l", label_visibility="collapsed")
        with m4: st.markdown('<div class="slot-label">➡️ Zprava (volitelné)</div>', unsafe_allow_html=True); img_r = st.file_uploader("R", type=["jpg","jpeg","png"], key="r", label_visibility="collapsed")
        f_bytes = img_f.getvalue() if img_f else None
        if img_f:
            crop_m = st.radio("Ořez hlavní fotky:", ["🤖 Automatický", "📐 Ruční (myší)"], horizontal=True)
            if crop_m.startswith("📐"):
                st.caption("Táhni a roztahuj rámeček myší:")
                cr_img = st_cropper(Image.open(io.BytesIO(img_f.getvalue())).convert("RGB"), realtime_update=True, box_color="#c6f34b", aspect_ratio=None, key="crop_f")
                buf = io.BytesIO(); cr_img.save(buf, format="PNG")
                f_bytes = buf.getvalue()

    tol = st.slider("Citlivost ořezu pozadí", 10, 110, 38, 2)
    fc1, fc2 = st.columns(2)
    with fc1: largest = st.checkbox("Jen největší objekt", value=True)
    with fc2: fill = st.checkbox("Zalepit díry uvnitř", value=True)

    c1, c2 = st.columns(2)
    with c1: t_mm = st.slider("Velikost modelu (mm)", 30, 200, 80, 5)
    with c2:
        if mode.startswith("🤖"): topo = st.selectbox("Síť", ["triangle", "quad"])
        else: vox_res = st.selectbox("Hustota 3D tvaru (Voxel)", [40, 56, 72, 92], index=1, format_func=lambda x: f"{x}×{x}×{x}")

    with st.expander("⚙️ Nastavení vyhlazení a siluety"):
        smooth_it = st.slider("Vyhlazení povrchu (Laplacian)", 0, 8, 3, 1)
        inv = st.checkbox("Invertovat (pro tmavý objekt)", value=True)

    name = st.text_input("Název souboru", value="muj_3d_model")
    can_gen = (video_file is not None) if mode.startswith("🎥") else (img_f is not None)
    gen = st.button("Generovat 3D model →", disabled=(not can_gen))
    st.markdown("</div>", unsafe_allow_html=True)

with right_col:
    st.markdown('<div class="studio-card">', unsafe_allow_html=True)
    vstyle = st.selectbox("Styl", ["Limetkový neon", "Hlína (Clay)", "Tyrkysový kov", "Drátěný (Wireframe)"], label_visibility="collapsed")
    if gen:
        try:
            if mode.startswith("🎥") and video_file is not None:
                with st.spinner(f"Vybírám {n_frames} nejostřejších snímků z videa a skládám 3D tvar..."):
                    extracted = extract_sharp_frames(video_file.getvalue(), num_frames=int(n_frames))
                    angles = np.linspace(0, 360, len(extracted), endpoint=False)
                    pairs = list(zip(extracted, angles))
                    mesh, mk = build_visual_hull_angles(pairs, int(vox_res), float(t_mm), inv, int(tol), largest, fill, int(smooth_it))
                    st.session_state.update({"m": mesh, "n": name, "e": f"360° Video ({len(extracted)} snímků)", "mk": mk, "frames": extracted})
            elif mode.startswith("🤖") and api_key.strip() and f_bytes:
                mesh = postprocess_mesh(meshy_gen(api_key, f_bytes, topo), float(t_mm), True, smooth_iters=0)
                st.session_state.update({"m": mesh, "n": name, "e": "Meshy AI", "mk": None, "frames": None})
            elif f_bytes:
                pairs = [(f_bytes, 0)]
                if img_l: pairs.append((img_l.getvalue(), 90))
                if img_b: pairs.append((img_b.getvalue(), 180))
                if img_r: pairs.append((img_r.getvalue(), 270))
                with st.spinner(f"Počítám 3D Visual Hull ({len(pairs)} pohledů)..."):
                    mesh, mk = build_visual_hull_angles(pairs, int(vox_res), float(t_mm), inv, int(tol), largest, fill, int(smooth_it))
                    st.session_state.update({"m": mesh, "n": name, "e": f"Visual Hull ({len(pairs)} pohledů)", "mk": mk, "frames": None})
        except Exception as ex:
            st.error(f"Chyba: {ex}")

    if "m" in st.session_state:
        m = st.session_state["m"]; e = m.extents
        st.markdown(f'<span class="stat-pill">✅ {st.session_state["e"]}</span><span class="stat-pill">📐 {e[0]:.1f} × {e[1]:.1f} × {e[2]:.1f} mm</span><span class="stat-pill">🔺 {len(m.faces):,} trojúhelníků</span>', unsafe_allow_html=True)
        st.plotly_chart(render_3d(m, vstyle), use_container_width=True)
        if st.session_state.get("frames"):
            with st.expander("Zobrazit automaticky vybrané ostré snímky z videa"):
                cols = st.columns(4)
                for idx, fb in enumerate(st.session_state["frames"]):
                    cols[idx % 4].image(fb, use_container_width=True, caption=f"#{idx+1}")
        elif st.session_state.get("mk") is not None:
            with st.expander("Zobrazit použitou siluetu"): st.image(st.session_state["mk"], width=220)
        sb, ob, gb = io.BytesIO(), io.BytesIO(), io.BytesIO()
        m.export(sb, file_type="stl"); m.export(ob, file_type="obj"); m.export(gb, file_type="glb")
        fn = st.session_state.get("n", "muj_3d_model")
        d1, d2, d3 = st.columns(3)
        with d1: st.download_button("⬇️ .STL", sb.getvalue(), f"{fn}.stl", "application/octet-stream")
        with d2: st.download_button("⬇️ .OBJ", ob.getvalue(), f"{fn}.obj", "text/plain")
        with d3: st.download_button("⬇️ .GLB", gb.getvalue(), f"{fn}.glb", "model/gltf-binary")
    else:
        st.markdown('<div style="text-align:center;color:#94a3b8;padding:140px 20px;"><div style="font-size:3rem;margin-bottom:12px;">🎥</div>Přepni nahoře na <b>360° Sken z videa</b> a nahraj krátké video, jak obcházíš objekt.<br>Aplikace sama vybere nejostřejší fotky a složí je do 3D.</div>', unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
