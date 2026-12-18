st.image(
            combine_multiview_preview(pil_views),
            caption=f"Nahrané pohledy ({len(uploaded_list)} / 4)",
            use_container_width=True,
        )

    c1, c2 = st.columns(2)
    with c1:
        target_mm = st.slider("Velikost modelu (mm)", 30, 200, 80, 5)
    with c2:
        detail_res = st.selectbox("Detailnost sítě", [120, 160, 200, 240], index=1, format_func=lambda x: f"{x} px")

    with st.expander("⚙️ Pokročilé nastavení AI a reliéfu"):
        custom_space = st.text_input("Vlastní Hugging Face Space (volitelné)", value="")
        remove_bg = st.checkbox("Odstranit pozadí", value=True)
        bg_tol = st.slider("Citlivost ořezu pozadí", 10, 110, 38, 2)
        height_mm = st.slider("Výška reliéfu (mm)", 2.0, 22.0, 9.0, 0.5)
        base_mm = st.slider("Podstava (mm)", 0.5, 5.0, 1.5, 0.5)
        gamma = st.slider("Hloubka / gamma", 0.4, 1.5, 0.75, 0.05)
        smooth_radius = st.slider("Vyhlazení povrchu", 0.0, 2.0, 0.7, 0.1)
        sharpen_amount = st.slider("Doostření detailů", 0, 200, 110, 10)
        bevel_edges = st.checkbox("Měkké zkosení hran (Bevel)", value=True)
        invert_rel = st.checkbox("Invertovat (pro tmavý objekt)", value=True)
        fg_ratio = st.slider("Vyplnění záběru (AI)", 0.55, 0.95, 0.85, 0.05)
        mvs_steps = st.slider("Kroky generování (InstantMesh)", 30, 75, 50, 5)
        export_name = st.text_input("Název exportovaného souboru", value="muj_3d_model")

    generate = st.button("Generovat 3D model →", disabled=(img_front is None))
    st.markdown("</div>", unsafe_allow_html=True)

with right_col:
    st.markdown('<div class="studio-card">', unsafe_allow_html=True)
    view_style = st.selectbox(
        "Styl 3D náhledu",
        ["Limetkový neon", "Hlína (Clay)", "Tyrkysový kov", "Drátěný (Wireframe)"],
        label_visibility="collapsed",
    )

    if generate and img_front is not None:
        raw = img_front.getvalue()
        mesh = None
        used_engine = ""
        mask_preview = None

        if engine.startswith("🤖"):
            _, img_path = prepare_image_for_ai(raw, enhance=True, sharpen=True)
            spaces_to_try = []
            if custom_space.strip():
                spaces_to_try.append(custom_space.strip())
            spaces_to_try += ["TencentARC/InstantMesh", "stabilityai/TripoSR"]

            try:
                for sp in spaces_to_try:
                    try:
                        with st.spinner(f"Zkouším AI server {sp} (20–60 s)..."):
                            raw_mesh = call_hf_ai(sp, img_path, remove_bg, float(fg_ratio), int(mvs_steps))
                            mesh = postprocess_mesh(raw_mesh, target_size_mm=float(target_mm), rotate_ai=True)
                            used_engine = f"AI ({sp.split('/')[-1]})"
                            break
                    except Exception:
                        continue
            finally:
                if os.path.exists(img_path):
                    os.remove(img_path)

            if mesh is None:
                st.warning(
                    "Veřejné AI servery teď neodpovídají (`RUNTIME_ERROR`). "
                    "Automaticky jsem vygeneroval **lokální HD 3D model**."
                )
                with st.spinner("Vytvářím lokální HD 3D model..."):
                    mesh, mask_preview = build_hd_relief(
                        raw,
                        res=int(detail_res),
                        width_mm=float(target_mm),
                        height_mm=float(height_mm),
                        base_mm=float(base_mm),
                        invert=invert_rel,
                        remove_bg=remove_bg,
                        bg_tolerance=int(bg_tol),
                        gamma=float(gamma),
                        smooth_radius=float(smooth_radius),
                        sharpen_amount=int(sharpen_amount),
                        bevel_edges=bevel_edges,
                    )
                    used_engine = "Lokální HD záloha"
        else:
            with st.spinner("Vytvářím lokální HD 3D model..."):
                mesh, mask_preview = build_hd_relief(
                    raw,
                    res=int(detail_res),
                    width_mm=float(target_mm),
                    height_mm=float(height_mm),
                    base_mm=float(base_mm),
                    invert=invert_rel,
                    remove_bg=remove_bg,
                    bg_tolerance=int(bg_tol),
                    gamma=float(gamma),
                    smooth_radius=float(smooth_radius),
                    sharpen_amount=int(sharpen_amount),
                    bevel_edges=bevel_edges,
                )
                used_engine = "Lokální HD reliéf"

        if mesh is not None:
            st.session_state["last_mesh"] = mesh
            st.session_state["last_engine"] = used_engine
            st.session_state["last_name"] = export_name
            st.session_state["last_mask"] = mask_preview

    if "last_mesh" in st.session_state:
        m = st.session_state["last_mesh"]
        ext = m.extents
        st.markdown(
            f'<span class="stat-pill">✅ {st.session_state.get("last_engine", "Hotovo")}</span>'
            f'<span class="stat-pill">📐 {ext[0]:.1f} × {ext[1]:.1f} × {ext[2]:.1f} mm</span>'
            f'<span class="stat-pill">🔺 {len(m.faces):,} trojúhelníků</span>',
            unsafe_allow_html=True,
        )
        st.plotly_chart(render_3d(m, view_style=view_style), use_container_width=True)

        if st.session_state.get("last_mask") is not None:
            with st.expander("Zobrazit náhled ořezu pozadí"):
                st.image(st.session_state["last_mask"], use_container_width=True)

        stl_buf, obj_buf, glb_buf = io.BytesIO(), io.BytesIO(), io.BytesIO()
        m.export(stl_buf, file_type="stl")
        m.export(obj_buf, file_type="obj")
        m.export(glb_buf, file_type="glb")

        fname = st.session_state.get("last_name", "muj_3d_model")
        d1, d2, d3 = st.columns(3)
        with d1:
            st.download_button("⬇️ .STL", stl_buf.getvalue(), f"{fname}.stl", "application/octet-stream")
        with d2:
            st.download_button("⬇️ .OBJ", obj_buf.getvalue(), f"{fname}.obj", "text/plain")
        with d3:
            st.download_button("⬇️ .GLB", glb_buf.getvalue(), f"{fname}.glb", "model/gltf-binary")
    else:
        st.markdown(
            """
            <div style="text-align:center; color:#94a3b8; padding: 140px 20px;">
                <div style="font-size:3rem; margin-bottom:12px;">🧊</div>
                Nahraj vlevo fotku objektu a klikni na <b>Generovat 3D model →</b>.<br>
                Výsledek bude rovnou vycentrovaný, opravený a připravený ke stažení jako STL, OBJ nebo GLB.
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)
