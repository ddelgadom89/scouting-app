"""Modo «CSV propio»: las mismas pestañas de la app con datos de un CSV externo (p. ej. Wyscout)."""
import re

import pandas as pd
import streamlit as st

import charts as C
import data as D
import ficha as F
import style as S
import wy

ORDN = C.ORD
SCATTER_RULES = [
    ("Who creates and shoots?", ["shot assists", "xa per 90"], ["shots per 90", "npxg per 90"]),
    ("Box presence", ["touches in box"], ["npxg per 90", "non-penalty goals"]),
    ("Finishing quality", ["npxg per 90"], ["goal conversion", "npxg per shot"]),
    ("Creators: volume vs quality", ["shot assists"], ["xa per shot", "xa per 90"]),
    ("Dribblers vs progressors", ["progressive passes"], ["successful dribbles", "progressive runs"]),
    ("Ball winners", ["tkl+int", "interceptions"], ["defensive duels", "defensive actions"]),
    ("Aerial threat", ["aerial duels won per 90", "aerial duels won"], ["touches in box", "npxg per 90"]),
    ("Shot stoppers", ["shots against"], ["save rate", "prevented goals"]),
]


@st.cache_data(ttl=30 * 24 * 3600, show_spinner=False)
def _fm_get(url):
    """GET a FotMob imitando un navegador (curl_cffi si está instalado)."""
    try:
        from curl_cffi import requests as cr
        r = cr.get(url, impersonate="chrome", timeout=6)
    except Exception:  # noqa: BLE001
        try:
            import requests
            r = requests.get(url, timeout=6, headers={"User-Agent": "Mozilla/5.0", "Referer": "https://www.fotmob.com/"})
        except Exception:  # noqa: BLE001
            return None
    try:
        return r.json() if r.status_code == 200 else None
    except ValueError:
        return None


@st.cache_data(ttl=30 * 24 * 3600, show_spinner=False)
def _search(team):
    return wy.search_fotmob(team, _fm_get)


def resolve_crests(df, known_fn):
    """Asigna team_id de FotMob a cada equipo del CSV: datos ya cargados -> buscador -> manual."""
    teams = sorted(df["team"].dropna().unique())
    manual = st.session_state.setdefault("crest_ids", {})
    ids = {}
    try:
        ids.update(wy.match_known(teams, known_fn()))
    except Exception:  # noqa: BLE001
        pass
    missing = [t for t in teams if t not in ids]
    if missing:
        with st.spinner(f"Buscando escudos en FotMob ({len(missing)} equipos)…"):
            fails = 0
            for t in missing:
                tid = _search(t)
                if tid:
                    ids[t] = tid
                    fails = 0
                else:
                    fails += 1
                    if fails >= 3 and len(ids) == 0:  # el buscador no responde: no insistir
                        break
    ids.update({t: v for t, v in manual.items() if v})
    df["team_id"] = df["team"].map(ids)
    return teams, ids


def run(crest, known_fn=dict, club_colors=None, handle_default="@ddelgadom89"):
    files = st.session_state.setdefault("csv_files", {})
    with st.sidebar:
        st.header("CSV propio")
        ups = st.file_uploader("Sube uno o varios CSV (una fila por jugador)", type="csv", accept_multiple_files=True,
                               help="Columnas mínimas: Player y Position. Recomendadas: Team, League, Age. "
                                    "Métricas en percentiles 0–1 (export de Wyscout) o en valores brutos.")
        for u in ups or []:
            files[u.name] = u.getvalue()
        if files:
            st.caption("Cargados: " + " · ".join(files))
            if st.button("Quitar CSV"):
                files.clear()
                st.rerun()
        source = st.text_input("Fuente de los datos", "Wyscout")
        sup = st.file_uploader("Estilo de equipos (CSV, opcional)", type="csv", key="csv_style",
                               help="Rankings por métrica: métricas en filas, equipos en columnas (1 = primero).")
        if sup is not None:
            try:
                st.session_state["csv_style_df"] = S.parse(sup.getvalue())
            except Exception as e:  # noqa: BLE001
                st.error(f"No he podido leer el CSV de estilo: {e}")
        sty = st.session_state.get("csv_style_df")
        if sty is not None:
            st.caption(f"Estilo cargado: {sty.shape[0]} métricas · {sty.shape[1]} equipos")
    if not files:
        st.info("Sube un CSV en la barra lateral: por ejemplo, un export de Wyscout con una fila por jugador, "
                "las columnas Player, Team, League, Age y Position, y las métricas en percentiles.")
        st.stop()
    try:
        df, labels, origin, is_pct = wy.parse(list(files.items()))
    except Exception as e:  # noqa: BLE001
        st.error(f"No he podido leer el CSV: {e}")
        st.stop()
    wy.register(labels, C, F, D)
    D.LABEL.update(labels)
    D.PCT_KEYS.update(labels)
    teams, ids = resolve_crests(df, known_fn)
    pools = [p_ for p_ in ["CAM", "W", "ST", "DM", "FB", "CB", "GK"] if p_ in set(df["pool"])]
    with st.sidebar:
        lgs = sorted(df["league"].unique())
        league_sel = st.multiselect("Liga(s)", lgs, default=lgs) if len(lgs) > 1 else lgs
        pl_label = st.selectbox("Posición", [D.POOL_LABEL[p_] for p_ in pools])
        pool = pools[[D.POOL_LABEL[p_] for p_ in pools].index(pl_label)]
        has_age = df["age"].notna().any()
        amin, amax = st.slider("Edad", 15, 40, (15, 40)) if has_age else (15, 40)
        st.divider()
        handle = st.text_input("Handle", handle_default)
        cmode = st.radio("Colores del informe", ["Del escudo", "Manual"], horizontal=True)
        if cmode == "Manual":
            mc1 = st.color_picker("Principal", "#0B3D91")
            mc2 = st.color_picker("Top 10%", "#D0202E")
        miss = [t for t in teams if t not in ids]
        with st.expander(f"Escudos · {len(teams) - len(miss)}/{len(teams)} encontrados"):
            st.caption("Si falta alguno, pega su ID de FotMob: el número de la URL fotmob.com/teams/ID/…")
            for t in teams:
                cur = st.session_state["crest_ids"].get(t) or ids.get(t)
                v = st.text_input(t, "" if cur is None else str(int(cur)), key=f"crest_{t}")
                if v.strip().isdigit() and int(v) != (int(cur) if cur else None):
                    st.session_state["crest_ids"][t] = int(v)
                    st.rerun()
        st.caption(("Métricas en percentiles (0–1)." if is_pct else "Métricas en bruto: percentiles calculados "
                    "dentro de cada posición.") + f" {len(labels)} métricas, {len(df)} jugadores.")
    keys_all = wy.metric_keys(df, pool, labels)
    C.set_csv_mode(source, lambda pl: wy.pillars(wy.metric_keys(df, pl, labels), labels, pl))
    pdf = df[(df["pool"] == pool) & df["league"].isin(league_sel)]
    if len(pdf) < 3:
        st.warning("Hacen falta al menos 3 jugadores de esa posición en el CSV.")
        st.stop()
    an = wy.analyze(pdf, pool, labels)
    league = league_sel[0] if len(league_sel) == 1 else "CSV"
    _strip = lambda l: re.sub(r"\s*(\d{4}([-/]\d{2,4})?|\d{2}[-/]\d{2})\s*$", "", str(l)).strip() or str(l)  # noqa
    names = list(dict.fromkeys(_strip(l) for l in league_sel))
    league_name = " + ".join(names) if len(names) <= 3 else f"{len(names)} leagues"
    seasons = pdf["season"].dropna().astype(str).unique()
    season = seasons[0] if len(names) == 1 and len(seasons) == 1 else ""
    C.MODE["scope"], C.MODE["season"] = league_name, season
    age_on = (amin, amax) != (15, 40)
    view = pdf[pdf["age"].between(amin, amax + 0.999)] if age_on else pdf
    age_txt = f" · ages {amin}–{amax}" if age_on else ""
    if view.empty:
        st.warning("Ningún jugador cumple el filtro de edad.")
        st.stop()
    st.caption(f"📄 Datos de {source} · {len(pdf)} {D.POOL_SHORT[pool]} · percentiles del CSV "
               f"(no hay minutos ni valores por 90, así que todo se compara en percentiles).")

    t1, t2, t3, t4 = st.tabs(["Informe", "Ficha", "Rol y cuadrante", "Tabla"])
    zr = an["zr"]
    order = zr.loc[view.index].sort_values(ascending=False).index
    names = {f"{pdf.at[u, 'player']} — {pdf.at[u, 'team']}  ·  {zr[u]:.0f}"
             + ("" if pd.isna(pdf.at[u, "age"]) else f"  ·  {int(pdf.at[u, 'age'])} años"): u for u in order}

    # --- Informe -------------------------------------------------------------
    with t1:
        uid = names[st.selectbox("Jugador", list(names))]
        p = pdf.loc[uid]
        sims, nk = wy.similar(pdf, uid, an)
        if age_on:
            sims = sims[sims["age"].between(amin, amax + 0.999)]
        rank = int((zr > zr[uid]).sum()) + 1
        best = an["pillars"].loc[uid].idxmax()
        head = (f"Score {zr[uid]:.0f}: {ORDN(rank)} of {len(zr)} {D.POOL_SHORT[pool]} in the {league_name} sample.\n"
                f"Strongest pillar: {best.lower()} ({an['pillars'].loc[uid, best]:.0f}).")
        headline = st.text_area("Titular", head, height=68)
        if cmode == "Manual" or club_colors is None:
            c1, c2 = (mc1, mc2) if cmode == "Manual" else ("#0B3D91", "#D0202E")
        else:
            c1, c2 = club_colors(crest(p["team_id"]))
        png = C.report(p, an, pdf, sims, nk, "the CSV sample", pool, None, c1, c2, headline, handle, crest, 0.7)
        st.download_button("⬇ Descargar informe (PNG)", png, f"{p['player'].replace(' ', '_')}_report.png",
                           "image/png", type="primary")
        st.image(png, width="stretch")

    # --- Ficha ---------------------------------------------------------------
    with t2:
        flags, notes, scol = {}, [], None
        if sty is not None:
            scol = S.match_team(p["team"], sty.columns)
            if scol is not None:
                fl, notes = S.context(pool, p["team"], S.factor_ranks(p["team"], sty, None), False)
                flags = wy.map_flags(fl, an["keys"])
        fpng = C.ficha_png(p, an, pool, league_name, None, an["pillars"].loc[uid], flags, notes, [], None, sims,
                           False, handle, crest, sty if scol else None, S.tags(sty, scol) if scol else None, scol)
        st.download_button("⬇ Descargar ficha (PNG)", fpng, f"{p['player'].replace(' ', '_')}_ficha.png",
                           "image/png", type="primary")
        st.markdown(F.CSS + F.header(p), unsafe_allow_html=True)
        st.write("")
        k1, k2, k3 = st.columns([1, 1.15, 2])
        k1.markdown(F.ring(zr[uid], "OVERALL SCORE", f"Mean percentile by pillar (0–100) · {rank}º of {len(zr)} "
                           f"{D.POOL_SHORT[pool]} in the CSV", unit="score /100", prefix=""), unsafe_allow_html=True)
        rows = [("Age", "–" if pd.isna(p["age"]) else int(p["age"])), ("Positions", p["positions"]),
                ("Team", p["team"]), ("League", league_name)]
        if isinstance(p.get("country"), str):
            rows.append(("Country", p["country"]))
        rows.append(("Score", f"{zr[uid]:.0f} · {rank}º/{len(zr)}"))
        body = "".join(f'<div class="fx-stat">{k}<b>{F.esc(v)}</b></div>' for k, v in rows)
        k2.markdown(f'<div class="fx-card fx-top"><div class="fx-title">PROFILE</div>{body}</div>',
                    unsafe_allow_html=True)
        pil = an["pillars"].loc[uid]
        big = "".join(f'<div><div class="fx-big">{v:.0f}</div><div class="fx-lab">{F.esc(n)}</div></div>'
                      for n, v in pil.items())
        k3.markdown(f'<div class="fx-card fx-top"><div class="fx-title">PILLARS</div><div style="display:flex; '
                    f'justify-content:space-around; margin-top:28px">{big}</div><div class="fx-note" '
                    f'style="margin-top:30px">Mean of the percentiles in each pillar (0–100).</div></div>',
                    unsafe_allow_html=True)
        st.write("")
        left, right = st.columns([2, 1])
        with left:
            st.markdown(f'<div class="fx-card"><div class="fx-title">PERFORMANCE</div><div class="fx-note" '
                        f'style="margin:-6px 0 6px">Pillars = mean of the percentiles in each pillar (0–100) vs the '
                        f'{len(pdf)} {D.POOL_SHORT[pool]} in the CSV · right: rank</div>'
                        + "".join(F.bar_row(n, v, prefix="", rank_txt=F.rank_txt(an["pillars"][n], uid))
                                  for n, v in pil.items()) + '</div>',
                        unsafe_allow_html=True)
            for n, ks in an["pillar_def"].items():
                with st.expander(f"{n} · {pil[n]:.0f}"):  # media de percentiles
                    st.markdown("".join(F.bar_row(D.LABEL[k], an["pct"].loc[uid, k], flag=F.flag_html(flags.get(k)),
                                                  rank_txt=F.rank_txt(an["pct"][k], uid)) for k in ks)
                                + f'<div class="fx-note">P = percentile vs the {len(pdf)} {D.POOL_SHORT[pool]} in the '
                                  f'CSV (P80 = better than 80%) · right: rank</div>', unsafe_allow_html=True)
        with right:
            st.markdown(F.pitch(p), unsafe_allow_html=True)
        st.write("")
        if sty is not None:
            if scol is None:
                st.caption(f"No encuentro a {p['team']} en el CSV de estilo.")
            else:
                st.markdown(S.context_card(notes, False).replace("Defensive actions are raw (not possession-adjusted).",
                                                                 "Percentiles from the CSV are not adjusted."),
                            unsafe_allow_html=True)
                st.write("")
                s1, s2 = st.columns([1.25, 1])
                s1.markdown(S.card(sty, p["team"]), unsafe_allow_html=True)
                s2.markdown(F.similar_card(sims), unsafe_allow_html=True)
        if sty is None or scol is None:
            st.markdown(F.similar_card(sims), unsafe_allow_html=True)

    # --- Rol y cuadrante -------------------------------------------------------
    with t3:
        rs, meta = wy.role_scores(pdf, pool, an)
        st.caption(f"{meta['title']}: {meta['x']} + {meta['y']}. Media de percentiles reescalada 0–100.")
        rs_v = rs.loc[view.index]
        png_r = C.role_ranking(rs_v, pdf, meta, pool, league_name + age_txt, None, handle, crest, None)
        st.download_button("⬇ Descargar ranking", png_r, f"{meta['title'].replace(' ', '_')}.png", "image/png")
        st.image(png_r, width="stretch")
        st.divider()
        kind = st.radio("Gráfico", ["Cuadrante de rol", "Dos métricas", "Solapamiento (3 métricas)"], horizontal=True)
        q1, q2 = st.columns([3, 1])
        opts = {f"{pdf.at[u, 'player']} — {pdf.at[u, 'team']}": u for u in rs_v.sort_values("Index",
                                                                                           ascending=False).index}
        hl = [opts[k] for k in q1.multiselect("Destacar", list(opts))] if kind != "Solapamiento (3 métricas)" else []
        keys = an["keys"]
        if kind == "Cuadrante de rol":
            nlab = q2.slider("Nombres", 5, 30, 14)
            png_q = C.quadrant(rs_v, pdf, meta, pool, league_name + age_txt, None, handle, crest, hl, nlab)
            fname = f"{meta['x']}_vs_{meta['y']}.png"
        elif kind == "Dos métricas":
            nlab = q2.slider("Nombres", 5, 40, 24)
            presets = []
            for t, xw, yw in SCATTER_RULES:
                xs, ys = wy._match(keys, xw), wy._match(keys, yw)
                if xs and ys and xs[0] != ys[0]:
                    presets.append((t, xs[0], ys[0]))
            choice = st.selectbox("Combinación", [t for t, _, _ in presets] + ["Personalizada"])
            if choice == "Personalizada":
                m1, m2, m3 = st.columns([1, 1, 2])
                xk = m1.selectbox("Eje X", keys, format_func=D.LABEL.get)
                yk = m2.selectbox("Eje Y", keys, index=min(1, len(keys) - 1), format_func=D.LABEL.get)
                title = m3.text_input("Título", f"{D.LABEL[yk]} vs {D.LABEL[xk]}")
            else:
                title, xk, yk = next(p_ for p_ in presets if p_[0] == choice)
            png_q = C.metric_scatter(view, pdf, xk, yk, title, league_name + age_txt, season, None, handle, crest,
                                     highlight=hl, pool=pool, max_labels=nlab)
            fname = f"{title}.png"
        else:
            dflt = wy.venn_defaults(pool, keys)
            v1, v2, v3 = st.columns(3)
            ks = [col.selectbox(f"Métrica {i + 1}", keys, index=keys.index(dflt[i]), format_func=D.LABEL.get)
                  for i, col in enumerate((v1, v2, v3))]
            if len(set(ks)) < 3:
                st.warning("Elige tres métricas distintas.")
                st.stop()
            png_q = C.venn(view, an["pct"], ks, league_name + age_txt, season, None, handle, crest, pool)
            fname = f"Overlap_{pool}.png"
        st.download_button("⬇ Descargar gráfico", png_q, fname.replace(" ", "_").replace("?", ""), "image/png")
        st.image(png_q, width="stretch")

    # --- Tabla ---------------------------------------------------------------
    with t4:
        t = view[["player", "team", "age", "positions"]].copy()
        t["Score"] = zr.loc[view.index].round(0)
        for c_ in an["pillars"]:
            t[c_] = an["pillars"].loc[view.index, c_].round(0)
        show = st.multiselect("Métricas", keys_all, default=keys_all[:6], format_func=D.LABEL.get)
        for k in show:
            t[D.LABEL[k]] = view[k].round(0)
        t = t.sort_values("Score", ascending=False)
        cfg = {"player": "Jugador", "team": "Equipo", "age": st.column_config.NumberColumn("Edad", format="%d"),
               "positions": "Posiciones",
               "Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%d")}
        cfg.update({D.LABEL[k]: st.column_config.ProgressColumn(D.LABEL[k], min_value=0, max_value=100, format="P%d",
                                                                help=f"Percentil vs {len(pdf)} jugadores del CSV")
                    for k in show})
        st.dataframe(t, column_config=cfg, hide_index=True, width="stretch", height=620)
        st.download_button("Descargar CSV", t.to_csv(index=False).encode(), f"csv_{pool}.csv", "text/csv")
