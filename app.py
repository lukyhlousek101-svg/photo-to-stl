import base64
import io
import time
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFilter, ImageOps
import streamlit as st
import trimesh
import plotly.graph_objects as go

st.set_page_config(
    page_title="Photo to STL Pro | 3D Studio",
    page_icon="🧊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
.stApp { background: radial-gradient(circle at 50% -10%, #0f362b 0%, #071612 42%, #030706 100%); color: #f1f5f9; font-family: 'Inter', sans-serif; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1200px; padding-top: 1.5rem; padding-bottom: 3rem; }
.hero-title { text-align: center; font-size: 2.7rem; font-weight: 800; color: #fff; margin-bottom: 0.2rem; }
.hero-title span { background: linear-gradient(90deg, #2dd4bf, #c6f34b); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.hero-sub { text-align: center; color: #94a3b8; font-size: 0.96rem; margin-bottom: 1.3rem; }
div[role="radiogroup"] { display: flex; justify-content: center; gap: 6px; background: rgba(10,22,19,0.9); border: 1px solid rgba(45,212,191,0.25); border-radius: 999px; padding: 5px; width: fit-content; margin: 0 auto 1rem auto; }
.studio-card { background: rgba(6,15,13,0.85); border: 1px solid rgba(45,212,191,0.2); border-radius: 20px; padding: 18px; margin-bottom: 1rem; box-shadow: 0 12px 32px rgba(0,0,0,0.45); }
[data-testid="stFileUploader"] { background: #020504; border: 1.5px dashed #2dd4bf; border-radius: 14px; padding: 14px; }
div.stButton > button { background: #c6f34b !important; color: #050a08 !important; border: none !important; border-radius: 999px !important; padding: 0.72rem 1.8rem !important; font-weight: 800 !important; width: 100%; }
div.stDownloadButton > button { background: rgba(198,243,75,0.12) !important; color: #c6f34b !important; border: 1px solid rgba(198,243,75,0.7) !important; border-radius: 999px !important; font-weight: 700 !important; width: 100%; }
.stat-pill { display: inline-block; background: rgba(45,212,191,0.1); border: 1px solid rgba(45,212,191,0.25); color: #a7f3d0; border-radius: 999px; padding: 4px 12px; font-size: 0.82rem; margin-right: 6px; margin-bottom: 6px; }
</style>
""", unsafe_allow_html=True)

def postprocess_mesh(mesh: trimesh.Trimesh, size_mm: float = 80.0, rot_ai: bool = False) -> trimesh.Trimesh:
    m = mesh.copy()
    try: m.update_faces(m.nondegenerate_faces())
    except Exception: pass
    try: m.update_faces(m.unique_faces())
    except Exception: pass
    m.remove_unreferenced_vertices()
    if rot_ai:
        m.apply_transform(trimesh.transformations.rotation_matrix(np.radians(90), [1, 0, 0]))
    md = float(np.max(m.extents))
    if md > 1e-5:
        m.apply_scale(size_mm / md)
    if len(m.vertices) > 0:
        b = m.bounds
        m.apply_translation([-(b[0][0] + b[1][0]) / 2.0, -(b[0][1] + b[1][1]) / 2.0, -b[0][2]])
    return m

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
    if not best_pixels:
        return mask
    clean = np.zeros_like(mask, dtype=bool)
    rr, cc = zip(*best_pixels)
    clean[list(rr), list(cc)] = True
    return clean

def otsu_threshold(gray_arr: np.ndarray) -> float:
    hist, bins = np.histogram(gray_arr.ravel(), bins=256, range=(0, 256))
    total = gray_arr.size
    sum_total = np.dot(np.arange(256), hist)
    sum_b = 0.0
    w_b = 0.0
    max_var = 0.0
    threshold = 128.0
    for i in range(256):
        w_b += hist[i]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += i * hist[i]
        m_b = sum_b / w_b
        m_f = (sum_total - sum_b) / w_f
        var_between = w_b * w_f * (m_b - m_f) ** 2
        if var_between > max_var:
            max_var = var_between
            threshold = float(i)
    return threshold

def smart_object_mask(rgb_img: Image.Image, tol: int = 38, invert: bool = True, largest_only: bool = True) -> np.ndarray:
    """Kombinuje kontrast (Otsu) a barvu okrajů, aby lépe oddělil objekt od složitého pozadí."""
    gray = np.asarray(ImageOps.autocontrast(rgb_img.convert("L"), cutoff=2).filter(ImageFilter.GaussianBlur(1.0)), dtype=np.float32)
    th = otsu_threshold(gray)
    mask_lum = (gray < th) if invert else (gray > th)

    arr = np.asarray(rgb_img, dtype=np.float32)
    h, w, _ = arr.shape
    b = max(3, min(h, w) // 20)
    border = np.concatenate([
        arr[:b, :].reshape(-1, 3), arr[-b:, :].reshape(-1, 3),
        arr[:, :b].reshape(-1, 3), arr[:, -b:].reshape(-1, 3),
    ], axis=0)
    dist = np.linalg.norm(arr - np.median(border, axis=0), axis=2)
    mask_col = dist > tol

    # Průnik odstraní většinu textu a šumu z pozadí
    mask = mask_lum & mask_col
    if np.sum(mask) < 0.03 * h * w:
        mask = mask_lum

    mi = Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.MedianFilter(5))
    mask = np.asarray(mi) >= 128

    if largest_only and np.any(mask):
        small = Image.fromarray((mask * 255).astype(np.uint8)).resize((min(96, w), min(96, h)), Image.Resampling.NEAREST)
        sm_clean = keep_largest_component(np.asarray(small) >= 128)
        mask = np.asarray(Image.fromarray((sm_clean * 255).astype(np.uint8)).resize((w, h), Image.Resampling.NEAREST)) >= 128
    return mask

def crop_image_bytes(raw_bytes: bytes, left_pct: int, right_pct: int, top_pct: int, bot_pct: int) -> tuple[bytes, Image.Image]:
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")
    w, h = img.size
    x1 = int(w * left_pct / 100)
    x2 = int(w * (100 - right_pct) / 100)
    y1 = int(h * top_pct / 100)
    y2 = int(h * (100 - bot_pct) / 100)
    x2 = max(x1 + 10, x2)
    y2 = max(y1 + 10, y2)

    preview = img.convert("RGB").copy()
    draw = ImageDraw.Draw(preview)
    draw.rectangle([x1, y1, x2, y2], outline="#c6f34b", width=max(4, min(w, h) // 120))

    cropped = img.crop((x1, y1, x2, y2))
    buf = io.BytesIO()
    cropped.save(buf, format="PNG")
    return buf.getvalue(), preview

def build_fast_hd_mesh(
    raw_bytes: bytes,
    res: int = 200,
    w_mm: float = 80.0,
    h_mm: float = 10.0,
    base_mm: float = 1.5,
    invert: bool = True,
    rem_bg: bool = True,
    tol: int = 38,
    gamma: float = 0.78,
    smooth: float = 0.8,
    bevel: bool = True,
    double_sided: bool = False,
    largest_only: bool = True,
):
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")
    s = res / max(img.size)
    w, h = max(48, int(img.size[0] * s)), max(48, int(img.size[1] * s))
    ir = img.resize((w, h), Image.Resampling.LANCZOS)

    alpha = np.asarray(ir)[:, :, 3]
    if np.any(alpha < 240):
        mask = alpha >= 128
    elif rem_bg:
        mask = smart_object_mask(ir.convert("RGB"), tol=tol, invert=invert, largest_only=largest_only)
        if np.sum(mask) < 0.03 * w * h:
            mask = np.ones((h, w), dtype=bool)
    else:
        mask = np.ones((h, w), dtype=bool)

    # Ořízne prázdné okraje kolem detekovaného objektu (Tight Bounding Box)
    ys, xs = np.where(mask)
    if len(ys) > 10 and len(xs) > 10:
        y0, y1 = max(0, ys.min() - 2), min(h, ys.max() + 3)
        x0, x1 = max(0, xs.min() - 2), min(w, xs.max() + 3)
        mask = mask[y0:y1, x0:x1]
        ir = ir.crop((x0, y0, x1, y1))
        w, h = ir.size

    gray = ImageOps.autocontrast(ir.convert("L"), cutoff=2).filter(ImageFilter.UnsharpMask(1.0, 95, 3))
    if smooth > 0:
        gray = gray.filter(ImageFilter.GaussianBlur(smooth))

    lum = np.asarray(gray, dtype=np.float32) / 255.0
    if invert:
        lum = 1.0 - lum
    lum = np.power(np.clip(lum, 0.0, 1.0), gamma)

    if bevel and rem_bg:
        ew = np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.8)), dtype=np.float32) / 255.0
        lum *= np.clip(ew * 1.15, 0.0, 1.0)

    z_top = base_mm + lum * h_mm
    z_bot = -(base_mm * 0.5 + lum * h_mm) if double_sided else np.zeros_like(z_top)

    X, Y = np.meshgrid(np.linspace(0, w_mm, w), np.linspace(w_mm * (h / w), 0, h))
    n = w * h
    verts = np.vstack([
        np.column_stack([X.ravel(), Y.ravel(), z_top.ravel()]),
        np.column_stack([X.ravel(), Y.ravel(), z_bot.ravel()]),
    ])

    r_idx, c_idx = np.meshgrid(np.arange(h - 1), np.arange(w - 1), indexing="ij")
    act = mask[:-1, :-1] & mask[:-1, 1:] & mask[1:, :-1] & mask[1:, 1:]
    r, c = r_idx[act], c_idx[act]

    t00, t01, t10, t11 = r * w + c, r * w + c + 1, r * w + c + w, r * w + c + w + 1
    b00, b01, b10, b11 = t00 + n, t01 + n, t10 + n, t11 + n

    faces_top = np.vstack([np.column_stack([t00, t10, t01]), np.column_stack([t01, t10, t11])])
    faces_bot = np.vstack([np.column_stack([b00, b01, b10]), np.column_stack([b01, b11, b10])])

    pad_act = np.pad(act, 1, constant_values=False)
    e_up = act & ~pad_act[:-2, 1:-1]
    e_dn = act & ~pad_act[2:, 1:-1]
    e_lt = act & ~pad_act[1:-1, :-2]
    e_rt = act & ~pad_act[1:-1, 2:]

    def wall(cond, a, b, c_, d):
        rr, cc = r_idx[cond], c_idx[cond]
        if len(rr) == 0:
            return np.empty((0, 3), dtype=np.int64)
        base = rr * w + cc
        return np.vstack([np.column_stack([base + a, base + b, base + c_]), np.column_stack([base + b, base + d, base + c_])])

    walls = [
        wall(e_up, 0, 1, n, n + 1),
        wall(e_dn, w, w + n, w + 1, w + n + 1),
        wall(e_lt, 0, n, w, w + n),
        wall(e_rt, 1, w + 1, n + 1, w + n + 1),
    ]
    all_faces = np.vstack([faces_top, faces_bot] + walls)
    mesh = postprocess_mesh(trimesh.Trimesh(vertices=verts, faces=all_faces, process=True), w_mm, False)

    preview = np.asarray(ir).copy()
    preview[:, :, 3] = np.where(mask, 255, 25)
    return mesh, Image.fromarray(preview)

def generate_with_meshy(api_key: str, raw_bytes: bytes, mime: str, topology: str = "triangle"):
    headers = {"Authorization": f"Bearer {api_key.strip()}"}
    b64 = base64.b64encode(raw_bytes).decode("utf-8")
    r = requests.post(
        "https://api.meshy.ai/openapi/v1/image-to-3d",
        headers=headers,
        json={"image_url": f"data:{mime};base64,{b64}", "enable_pbr": False, "should_remesh": True, "topology": topology},
        timeout=30,
    )
    if r.status_code not in (200, 202):
        raise RuntimeError(f"Meshy API chyba ({r.status_code}): {r.text}")
    task_id = r.json().get("result")
    prog = st.progress(0, text="Odesláno na Meshy AI...")
    for _ in range(120):
        time.sleep(3)
        sr = requests.get(f"https://api.meshy.ai/openapi/v1/image-to-3d/{task_id}", headers=headers, timeout=20)
        if sr.status_code != 200:
            continue
        info = sr.json()
        status, pct = info.get("status", ""), int(info.get("progress", 0))
        prog.progress(min(100, pct), text=f"Meshy AI modeluje: {status} ({pct}%)")
        if status == "SUCCEEDED":
            glb = requests.get(info["model_urls"]["glb"], timeout=60).content
            prog.empty()
            return trimesh.load(io.BytesIO(glb), file_type="glb", force="mesh")
        if status in ("FAILED", "CANCELED"):
            raise RuntimeError(f"Generování selhalo: {status}")
    raise TimeoutError("Časový limit vypršel.")

def render_3d(mesh: trimesh.Trimesh, style: str = "Limetkový neon") -> go.Figure:
    v, f = mesh.vertices, mesh.faces
    cmap = {"Limetkový neon": "#c6f34b", "Hlína (Clay)": "#cbd5e1", "Tyrkysový kov": "#2dd4bf"}
    wire = style == "Drátěný (Wireframe)"
    data = [go.Mesh3d(
        x=v[:, 0], y=v[:, 1], z=v[:, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2],
        color=cmap.get(style, "#c6f34b"), opacity=0.22 if wire else 0.98,
        lighting=dict(ambient=0.45, diffuse=0.88, roughness=0.28, specular=0.45),
    )]
    if wire:
        xe, ye, ze = [], [], []
        for tri in f[::max(1, len(f) // 2200)]:
            p = v[tri]
            xe += [p[0, 0], p[1, 0], p[2, 0], p[0, 0], None]
            ye += [p[0, 1], p[1, 1], p[2, 1], p[0, 1], None]
            ze += [p[0, 2], p[1, 2], p[2, 2], p[0, 2], None]
        data.append(go.Scatter3d(x=xe, y=ye, z=ze, mode="lines", line=dict(color="#c6f34b", width=1), hoverinfo="none"))
    fig = go.Figure(data=data)
    fig.update_layout(
        scene=dict(aspectmode="data", xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False), bgcolor="rgba(0,0,0,0)"),
        paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=0, r=0, t=0, b=0), height=520, showlegend=False,
    )
    return fig

st.markdown('<div class="hero-title">Co vytvoříte ve <span>3D</span>?</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Chytrá izolace objektu (Otsu + ořez pozadí) • ruční rámeček • STL / OBJ / GLB</div>', unsafe_allow_html=True)

mode = st.radio(
    "",
    ["💎 Lokální HD 3D (neomezeně zdarma)", "🤖 Meshy AI API (vyžaduje platný klíč)"],
    horizontal=True,
    label_visibility="collapsed",
)

left_col, right_col = st.columns([1.05, 1.35], gap="large")

with left_col:
    st.markdown('<div class="studio-card">', unsafe_allow_html=True)
    api_key = st.text_input("🔑 Meshy AI API klíč (msy_...)", type="password", placeholder="msy_...") if mode.startswith("🤖") else ""
    uploaded = st.file_uploader("Nahraj fotku objektu (JPG / PNG)", type=["jpg", "jpeg", "png"])

    scope_mode = st.radio(
        "Co chceš vygenerovat?",
        ["✂️ Jen objekt (ořez)", "🖼️ Celá fotka"],
        horizontal=True,
    )

    processed_bytes = uploaded.getvalue() if uploaded is not None else None
    crop_method = "🤖 Automatický ořez (odstranit okolí)"
    bg_tol = 38
    largest_only = True

    if uploaded is not None:
        if scope_mode.startswith("✂️"):
            crop_method = st.radio(
                "Jak oříznout?",
                ["🤖 Automatický ořez (odstranit okolí)", "📐 Ruční ořez (rámeček)"],
                horizontal=True,
            )
            if crop_method.startswith("📐"):
                r1, r2 = st.columns(2)
                with r1:
                    c_left = st.slider("Zleva (%)", 0, 45, 20, 1)
                    c_top = st.slider("Shora (%)", 0, 45, 20, 1)
                with r2:
                    c_right = st.slider("Zprava (%)", 0, 45, 20, 1)
                    c_bot = st.slider("Zdola (%)", 0, 45, 20, 1)
                processed_bytes, box_preview = crop_image_bytes(uploaded.getvalue(), c_left, c_right, c_top, c_bot)
                st.image(box_preview, caption="Zelený rámeček = co se pošle do 3D", use_container_width=True)
            else:
                bg_tol = st.slider("Citlivost ořezu pozadí", 10, 110, 38, 2)
                largest_only = st.checkbox("Nechat jen největší souvislý objekt (smaže šum kolem)", value=True)
                st.image(uploaded.getvalue(), caption="Nahraná fotka", use_container_width=True)
        else:
            st.image(uploaded.getvalue(), caption="Vytlačí se celá fotka", use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        target_mm = st.slider("Velikost modelu (mm)", 30, 200, 80, 5)
    with c2:
        if mode.startswith("🤖"):
            topology = st.selectbox("Síť (Topology)", ["triangle", "quad"])
        else:
            detail_res = st.selectbox("Rozlišení sítě", [140, 200, 260, 320], index=1, format_func=lambda x: f"{x} px (HD)")

    if not mode.startswith("🤖"):
        double_sided = st.checkbox("🪙 Oboustranný 3D model (Symmetric / Mince)", value=False)
        with st.expander("⚙️ Pokročilé nastavení povrchu"):
            h_mm = st.slider("Hloubka / výška (mm)", 2.0, 24.0, 10.0, 0.5)
            base_mm = st.slider("Tloušťka podstavy (mm)", 0.5, 5.0, 1.5, 0.5)
            gamma = st.slider("Kontrast hloubky (Gamma)", 0.4, 1.5, 0.78, 0.05)
            smooth = st.slider("Vyhlazení šumu", 0.0, 2.5, 0.9, 0.1)
            bevel = st.checkbox("Zkosené hrany (Bevel)", value=True)
            inv = st.checkbox("Invertovat (tmavý objekt)", value=True)

    export_name = st.text_input("Název souboru", value="muj_3d_model")
    generate = st.button("Generovat 3D model →", disabled=(uploaded is None))
    st.markdown("</div>", unsafe_allow_html=True)

with right_col:
    st.markdown('<div class="studio-card">', unsafe_allow_html=True)
    view_style = st.selectbox("Styl 3D náhledu", ["Limetkový neon", "Hlína (Clay)", "Tyrkysový kov", "Drátěný (Wireframe)"], label_visibility="collapsed")

    if generate and processed_bytes is not None:
        use_rem_bg = scope_mode.startswith("✂️")
        if mode.startswith("🤖") and api_key.strip():
            try:
                mesh = postprocess_mesh(generate_with_meshy(api_key, processed_bytes, "image/png", topology), float(target_mm), True)
                st.session_state.update({"last_mesh": mesh, "last_name": export_name, "last_engine": "Meshy AI", "last_mask": None})
            except Exception as e:
                st.error(f"Meshy AI selhalo: {e}")
        else:
            with st.spinner("Generuji HD 3D síť..."):
                mesh, mask_img = build_fast_hd_mesh(
                    processed_bytes,
                    res=int(detail_res) if not mode.startswith("🤖") else 200,
                    w_mm=float(target_mm),
                    h_mm=float(h_mm) if not mode.startswith("🤖") else 10.0,
                    base_mm=float(base_mm) if not mode.startswith("🤖") else 1.5,
                    invert=inv if not mode.startswith("🤖") else True,
                    rem_bg=use_rem_bg,
                    tol=int(bg_tol),
                    gamma=float(gamma) if not mode.startswith("🤖") else 0.78,
                    smooth=float(smooth) if not mode.startswith("🤖") else 0.9,
                    bevel=bevel if not mode.startswith("🤖") else True,
                    double_sided=double_sided if not mode.startswith("🤖") else False,
                    largest_only=largest_only,
                )
                label = "Lokální HD (Celá fotka)" if not scope_mode.startswith("✂️") else ("Lokální HD (Ruční ořez)" if crop_method.startswith("📐") else "Lokální HD (Auto ořez)")
                st.session_state.update({"last_mesh": mesh, "last_name": export_name, "last_engine": label, "last_mask": mask_img})

    if "last_mesh" in st.session_state:
        m = st.session_state["last_mesh"]
        e = m.extents
        st.markdown(
            f'<span class="stat-pill">✅ {st.session_state.get("last_engine", "Hotovo")}</span>'
            f'<span class="stat-pill">📐 {e[0]:.1f} × {e[1]:.1f} × {e[2]:.1f} mm</span>'
            f'<span class="stat-pill">🔺 {len(m.faces):,} trojúhelníků</span>',
            unsafe_allow_html=True,
        )
        st.plotly_chart(render_3d(m, view_style), use_container_width=True)
        if st.session_state.get("last_mask") is not None:
            with st.expander("Zobrazit náhled ořezu (co přesně šlo do 3D)"):
                st.image(st.session_state["last_mask"], use_container_width=True)
        sb, ob, gb = io.BytesIO(), io.BytesIO(), io.BytesIO()
        m.export(sb, file_type="stl")
        m.export(ob, file_type="obj")
        m.export(gb, file_type="glb")
        fn = st.session_state.get("last_name", "muj_3d_model")
        d1, d2, d3 = st.columns(3)
        with d1: st.download_button("⬇️ .STL", sb.getvalue(), f"{fn}.stl", "application/octet-stream")
        with d2: st.download_button("⬇️ .OBJ", ob.getvalue(), f"{fn}.obj", "text/plain")
        with d3: st.download_button("⬇️ .GLB", gb.getvalue(), f"{fn}.glb", "model/gltf-binary")
    else:
        st.markdown('<div style="text-align:center;color:#94a3b8;padding:140px 20px;"><div style="font-size:3rem;margin-bottom:12px;">🧊</div>Vyber vlevo <b>Jen objekt (ořez)</b> nebo <b>Celá fotka</b>, nahraj obrázek a klikni na <b>Generovat 3D model →</b>.</div>', unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
