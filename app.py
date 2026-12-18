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
    page_title="Photo to STL Pro | Multi-View 3D Studio",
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
[data-testid="stFileUploader"] { background: #020504; border: 1.5px dashed #2dd4bf; border-radius: 14px; padding: 10px; }
.slot-label { font-size: 0.8rem; font-weight: 700; color: #cbd5e1; margin-bottom: 4px; text-align: center; }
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

def fill_mask_holes(mask: np.ndarray) -> np.ndarray:
    """Zalepí díry uvnitř objektu (např. bílý text na černé baterce) pomocí flood-fill z okrajů."""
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
    # Vše, co není dosažitelný vnější okraj, je součást objektu
    return ~visited[1:-1, 1:-1]

def otsu_threshold(gray_arr: np.ndarray) -> float:
    hist, _ = np.histogram(gray_arr.ravel(), bins=256, range=(0, 256))
    total = gray_arr.size
    sum_total = np.dot(np.arange(256), hist)
    sum_b, w_b, max_var, threshold = 0.0, 0.0, 0.0, 128.0
    for i in range(256):
        w_b += hist[i]
        if w_b == 0: continue
        w_f = total - w_b
        if w_f == 0: break
        sum_b += i * hist[i]
        m_b = sum_b / w_b
        m_f = (sum_total - sum_b) / w_f
        var_b = w_b * w_f * (m_b - m_f) ** 2
        if var_b > max_var:
            max_var, threshold = var_b, float(i)
    return threshold

def extract_object(raw_bytes: bytes, tol: int = 38, invert: bool = True, rem_bg: bool = True, largest_only: bool = True, fill_holes: bool = True):
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")
    arr_a = np.asarray(img)[:, :, 3]
    rgb = img.convert("RGB")
    h, w = rgb.size[1], rgb.size[0]

    if np.any(arr_a < 240):
        mask = arr_a >= 128
    elif rem_bg:
        gray = np.asarray(ImageOps.autocontrast(rgb.convert("L"), cutoff=2).filter(ImageFilter.GaussianBlur(1.0)), dtype=np.float32)
        th = otsu_threshold(gray)
        mask_lum = (gray < th) if invert else (gray > th)
        arr = np.asarray(rgb, dtype=np.float32)
        b = max(3, min(h, w) // 20)
        border = np.concatenate([
            arr[:b, :].reshape(-1, 3), arr[-b:, :].reshape(-1, 3),
            arr[:, :b].reshape(-1, 3), arr[:, -b:].reshape(-1, 3),
        ], axis=0)
        mask_col = np.linalg.norm(arr - np.median(border, axis=0), axis=2) > tol
        mask = mask_lum & mask_col
        if np.sum(mask) < 0.02 * h * w:
            mask = mask_lum
        mi = Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.MedianFilter(5))
        mask = np.asarray(mi) >= 128
        if largest_only and np.any(mask):
            sm = Image.fromarray((mask * 255).astype(np.uint8)).resize((min(100, w), min(100, h)), Image.Resampling.NEAREST)
            sm_c = keep_largest_component(np.asarray(sm) >= 128)
            mask = np.asarray(Image.fromarray((sm_c * 255).astype(np.uint8)).resize((w, h), Image.Resampling.NEAREST)) >= 128
        if fill_holes and np.any(mask):
            sm = Image.fromarray((mask * 255).astype(np.uint8)).resize((min(120, w), min(120, h)), Image.Resampling.NEAREST)
            sm_f = fill_mask_holes(np.asarray(sm) >= 128)
            mask = np.asarray(Image.fromarray((sm_f * 255).astype(np.uint8)).resize((w, h), Image.Resampling.NEAREST)) >= 128
    else:
        mask = np.ones((h, w), dtype=bool)

    ys, xs = np.where(mask)
    if len(ys) > 10 and len(xs) > 10:
        y0, y1 = max(0, ys.min() - 2), min(h, ys.max() + 3)
        x0, x1 = max(0, xs.min() - 2), min(w, xs.max() + 3)
        mask = mask[y0:y1, x0:x1]
        img = img.crop((x0, y0, x1, y1))
    return img, mask

def crop_image_bytes(raw_bytes: bytes, left_pct: int, right_pct: int, top_pct: int, bot_pct: int):
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")
    w, h = img.size
    x1, x2 = int(w * left_pct / 100), int(w * (100 - right_pct) / 100)
    y1, y2 = int(h * top_pct / 100), int(h * (100 - bot_pct) / 100)
    x2, y2 = max(x1 + 10, x2), max(y1 + 10, y2)
    preview = img.convert("RGB").copy()
    ImageDraw.Draw(preview).rectangle([x1, y1, x2, y2], outline="#c6f34b", width=max(4, min(w, h) // 120))
    buf = io.BytesIO()
    img.crop((x1, y1, x2, y2)).save(buf, format="PNG")
    return buf.getvalue(), preview

def compute_height_map(img_pil: Image.Image, target_w: int, target_h: int, invert: bool, gamma: float, smooth: float, sharpen: int):
    ir = img_pil.resize((target_w, target_h), Image.Resampling.LANCZOS)
    gray = ImageOps.autocontrast(ir.convert("L"), cutoff=2)
    if sharpen > 0:
        gray = gray.filter(ImageFilter.UnsharpMask(1.0, sharpen, 2))
    if smooth > 0:
        gray = gray.filter(ImageFilter.GaussianBlur(smooth))
    lum = np.asarray(gray, dtype=np.float32) / 255.0
    if invert:
        lum = 1.0 - lum
    return np.power(np.clip(lum, 0.0, 1.0), gamma)

def build_multiview_hd_mesh(
    front_bytes: bytes,
    back_bytes: bytes = None,
    left_bytes: bytes = None,
    right_bytes: bytes = None,
    res: int = 240,
    w_mm: float = 80.0,
    h_mm: float = 14.0,
    base_mm: float = 2.0,
    invert: bool = True,
    rem_bg: bool = True,
    tol: int = 38,
    gamma: float = 0.78,
    smooth: float = 0.7,
    sharpen: int = 120,
    bevel: bool = True,
    double_sided: bool = True,
    largest_only: bool = True,
    fill_holes: bool = True,
):
    f_img, f_mask = extract_object(front_bytes, tol, invert, rem_bg, largest_only, fill_holes)
    fw, fh = f_img.size

    # Vyšší rozlišení po ořezu (počítá se podle delší strany oříznutého objektu)
    scale = res / max(fw, fh)
    w = max(56, int(fw * scale))
    h = max(56, int(fh * scale))

    mask = np.asarray(Image.fromarray((f_mask * 255).astype(np.uint8)).resize((w, h), Image.Resampling.NEAREST)) >= 128
    lum_front = compute_height_map(f_img, w, h, invert, gamma, smooth, sharpen)

    if bevel and rem_bg:
        ew = np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.6)), dtype=np.float32) / 255.0
        lum_front *= np.clip(ew * 1.15, 0.0, 1.0)

    # Pokud uživatel nahrál boční pohledy (Zleva / Zprava), spočítá se profil hloubky (Visual Hull)
    side_profile = np.ones((h, 1), dtype=np.float32)
    if left_bytes is not None or right_bytes is not None:
        sb = left_bytes if left_bytes is not None else right_bytes
        s_img, s_mask = extract_object(sb, tol, invert, rem_bg, largest_only, fill_holes)
        sm_r = np.asarray(Image.fromarray((s_mask * 255).astype(np.uint8)).resize((w, h), Image.Resampling.NEAREST)) >= 128
        row_width = np.sum(sm_r, axis=1).astype(np.float32)
        if np.max(row_width) > 0:
            row_width /= np.max(row_width)
            side_profile = np.clip(row_width, 0.2, 1.0)[:, None]

    # Zadní pohled: pokud je nahraná zadní fotka, použije ji; jinak zrcadlí při double_sided
    if back_bytes is not None:
        b_img, _ = extract_object(back_bytes, tol, invert, rem_bg, largest_only, fill_holes)
        lum_back = np.fliplr(compute_height_map(b_img, w, h, invert, gamma, smooth, sharpen))
        z_top = (base_mm * 0.5 + lum_front * h_mm) * side_profile
        z_bot = -(base_mm * 0.5 + lum_back * h_mm) * side_profile
    elif double_sided:
        z_top = (base_mm * 0.5 + lum_front * h_mm) * side_profile
        z_bot = -(base_mm * 0.5 + lum_front * h_mm) * side_profile
    else:
        z_top = (base_mm + lum_front * h_mm) * side_profile
        z_bot = np.zeros_like(z_top)

    X, Y = np.meshgrid(np.linspace(0, w_mm * (w / max(w, h)), w), np.linspace(w_mm * (h / max(w, h)), 0, h))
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
    def wall(cond, a, b, c_, d):
        rr, cc = r_idx[cond], c_idx[cond]
        if len(rr) == 0:
            return np.empty((0, 3), dtype=np.int64)
        base = rr * w + cc
        return np.vstack([np.column_stack([base + a, base + b, base + c_]), np.column_stack([base + b, base + d, base + c_])])

    walls = [
        wall(act & ~pad_act[:-2, 1:-1], 0, 1, n, n + 1),
        wall(act & ~pad_act[2:, 1:-1], w, w + n, w + 1, w + n + 1),
        wall(act & ~pad_act[1:-1, :-2], 0, n, w, w + n),
        wall(act & ~pad_act[1:-1, 2:], 1, w + 1, n + 1, w + n + 1),
    ]
    mesh = postprocess_mesh(trimesh.Trimesh(vertices=verts, faces=np.vstack([faces_top, faces_bot] + walls), process=True), w_mm, False)

    prv = np.asarray(f_img.resize((w, h), Image.Resampling.LANCZOS)).copy()
    prv[:, :, 3] = np.where(mask, 255, 25)
    return mesh, Image.fromarray(prv)

def generate_with_meshy(api_key: str, raw_bytes: bytes, topology: str = "triangle"):
    headers = {"Authorization": f"Bearer {api_key.strip()}"}
    b64 = base64.b64encode(raw_bytes).decode("utf-8")
    r = requests.post(
        "https://api.meshy.ai/openapi/v1/image-to-3d",
        headers=headers,
        json={"image_url": f"data:image/png;base64,{b64}", "enable_pbr": False, "should_remesh": True, "topology": topology},
        timeout=30,
    )
    if r.status_code not in (200, 202):
        raise RuntimeError(f"Meshy API chyba ({r.status_code}): {r.text}")
    task_id = r.json().get("result")
    prog = st.progress(0, text="Odesláno na Meshy AI...")
    for _ in range(120):
        time.sleep(3)
        sr = requests.get(f"https://api.meshy.ai/openapi/v1/image-to-3d/{task_id}", headers=headers, timeout=20)
        if sr.status_code != 200: continue
        info = sr.json()
        status, pct = info.get("status", ""), int(info.get("progress", 0))
        prog.
