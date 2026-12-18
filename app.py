left_col, right_col = st.columns([1.0, 1.4], gap="large")

with left_col:
    st.markdown('<div class="studio-card">', unsafe_allow_html=True)
    api_key = ""
    if mode.startswith("🤖"):
        api_key = st.text_input("🔑 Meshy AI API klíč (msy_...)", type="password", placeholder="msy_...")
    uploaded = st.file_uploader("Nahraj fotku objektu (JPG / PNG)", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        st.image(uploaded.getvalue(), caption="Nahraná fotka", use_container_width=True)
    c1, c2 = st.columns(2)
    with c1: target_mm = st.slider("Velikost modelu (mm)", 30, 200, 80, 5)
    with c2:
        if mode.startswith("🤖"): topology = st.selectbox("Síť (Topology)", ["triangle", "quad"])
        else: detail_res = st.selectbox("Detailnost", [120, 160, 200], index=1, format_func=lambda x: f"{x} px")
    if not mode.startswith("🤖"):
        with st.expander("⚙️ Nastavení reliéfu"):
            rem_bg = st.checkbox("Odstranit pozadí", value=True)
            bg_tol = st.slider("Citlivost ořezu pozadí", 10, 100, 38, 2)
            h_mm = st.slider("Výška (mm)", 2.0, 20.0, 9.0, 0.5)
            inv = st.checkbox("Invertovat (tmavý objekt)", value=True)
    export_name = st.text_input("Název souboru", value="muj_3d_model")
    generate = st.button("Generovat 3D model →", disabled=(uploaded is None))
    st.markdown("</div>", unsafe_allow_html=True)

with right_col:
    st.markdown('<div class="studio-card">', unsafe_allow_html=True)
    view_style = st.selectbox("Styl 3D náhledu", ["Limetkový neon", "Hlína (Clay)", "Tyrkysový kov", "Drátěný (Wireframe)"], label_visibility="collapsed")

    if generate and uploaded is not None:
        raw = uploaded.getvalue()
        if mode.startswith("🤖") and api_key.strip():
            try:
                mime = "image/png" if uploaded.name.lower().endswith(".png") else "image/jpeg"
                mesh = postprocess_mesh(generate_with_meshy(api_key, raw, mime, topology), float(target_mm), True)
                st.session_state.update({"last_mesh": mesh, "last_name": export_name, "last_engine": "Meshy AI"})
            except Exception as e:
                st.error(f"Meshy AI selhalo: {e}")
        else:
            with st.spinner("Generuji lokální HD 3D model..."):
                mesh = build_local_3d(raw, res=int(detail_res) if not mode.startswith("🤖") else 160, w_mm=float(target_mm), h_mm=float(h_mm) if not mode.startswith("🤖") else 9.0, invert=inv if not mode.startswith("🤖") else True, rem_bg=rem_bg if not mode.startswith("🤖") else True, tol=int(bg_tol) if not mode.startswith("🤖") else 38)
                st.session_state.update({"last_mesh": mesh, "last_name": export_name, "last_engine": "Lokální HD 3D"})

    if "last_mesh" in st.session_state:
        m = st.session_state["last_mesh"]
        e = m.extents
        st.markdown(f'<span class="stat-pill">✅ {st.session_state.get("last_engine","Hotovo")}</span><span class="stat-pill">📐 {e[0]:.1f} × {e[1]:.1f} × {e[2]:.1f} mm</span><span class="stat-pill">🔺 {len(m.faces):,} trojúhelníků</span>', unsafe_allow_html=True)
        st.plotly_chart(render_3d(m, view_style), use_container_width=True)
        sb, ob, gb = io.BytesIO(), io.BytesIO(), io.BytesIO()
        m.export(sb, file_type="stl"); m.export(ob, file_type="obj"); m.export(gb, file_type="glb")
        fn = st.session_state.get("last_name", "muj_3d_model")
        d1, d2, d3 = st.columns(3)
        with d1: st.download_button("⬇️ .STL", sb.getvalue(), f"{fn}.stl", "application/octet-stream")
        with d2: st.download_button("⬇️ .OBJ", ob.getvalue(), f"{fn}.obj", "text/plain")
        with d3: st.download_button("⬇️ .GLB", gb.getvalue(), f"{fn}.glb", "model/gltf-binary")
    else:
        st.markdown('<div style="text-align:center;color:#94a3b8;padding:140px 20px;"><div style="font-size:3rem;margin-bottom:12px;">🧊</div>Nahraj vlevo fotku a klikni na <b>Generovat 3D model →</b>.<br>V režimu <b>Lokální HD 3D</b> to vygeneruje model hned a bez klíče.</div>', unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
