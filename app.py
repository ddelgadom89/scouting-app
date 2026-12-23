"""Scouting app — FotMob: Ekstraklasa, Czech 1. liga, Slovakia 1. liga (+ big five para similares)."""
import colorsys
import hashlib
import io

import numpy as np
import pandas as pd
import requests
import streamlit as st
from PIL import Image

import importlib

import charts as C
import data as D
import ficha as F
import style as S
import wy
import csvmode
import teams as T
import sheet as SH
import style_filters as SF

# Streamlit Cloud a veces conserva en memoria módulos antiguos tras subir archivos: recargarlos siempre
D = importlib.reload(D)
C, F, S = importlib.reload(C), importlib.reload(F), importlib.reload(S)
wy = importlib.reload(wy)
csvmode = importlib.reload(csvmode)
T = importlib.reload(T)
SH = importlib.reload(SH)
SF = importlib.reload(SF)

st.set_page_config(page_title="Scouting", page_icon="⚽", layout="wide")
st.markdown("<style>.block-container{padding-top:2rem;max-width:1150px}</style>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
@st.cache_data(ttl=6 * 3600, show_spinner="Cargando datos de FotMob…")
def load(version):
    return D.load_all()


# si cambia data.py, la caché se invalida sola
_DATA_VERSION = hashlib.md5(open(D.__file__, "rb").read()).hexdigest()


@st.cache_data(ttl=7 * 24 * 3600, show_spinner=False)
def _fetch(url):
    try:
        r = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        return Image.open(io.BytesIO(r.content)).convert("RGBA")
    except Exception:
        return None


def crest(team_id):
    if pd.isna(team_id):
        return None
    return _fetch(f"https://images.fotmob.com/image_resources/logo/teamlogo/{int(team_id)}.png")


def league_logo(name):
    fid = D.LEAGUES[name]["fid"]
    return (_fetch(f"https://images.fotmob.com/image_resources/logo/leaguelogo/dark/{fid}.png")
            or _fetch(f"https://images.fotmob.com/image_resources/logo/leaguelogo/{fid}.png"))


def club_colors(img, default=("#0B3D91", "#D0202E")):
    """Dos colores dominantes y saturados del escudo (el más oscuro primero)."""
    if img is None:
        return default
    a = np.asarray(img.resize((64, 64)))
    px = a[a[:, :, 3] > 200][:, :3]
    if len(px) < 50:
        return default
    q = Image.fromarray(px.reshape(-1, 1, 3).astype("uint8")).quantize(6)
    pal = np.array(q.getpalette()[:18]).reshape(-1, 3)
    cnt = np.bincount(np.asarray(q).ravel(), minlength=6)
    cands = []
    for (r, g, b), n in zip(pal, cnt):
        h, l, s = colorsys.rgb_to_hls(r / 255, g / 255, b / 255)
        if s > 0.35 and 0.15 < l < 0.75 and n > len(px) * 0.04:
            cands.append((n, l, f"#{r:02X}{g:02X}{b:02X}", h))
    cands.sort(reverse=True)
    if not cands:
        return default
    first = cands[0]
    second = next((c for c in cands[1:] if min(abs(c[3] - first[3]), 1 - abs(c[3] - first[3])) > 0.08), None)
    if second is None:
        return (first[2], default[1] if first[2] != default[1] else default[0])
    a1, a2 = sorted([first, second], key=lambda c: c[1])
    return a1[2], a2[2]


# ---------------------------------------------------------------------------
SOURCE = st.sidebar.radio("Fuente de datos", ["FotMob", "CSV propio"], horizontal=True,
                          help="CSV propio: un export (p. ej. de Wyscout) para ligas que no están en FotMob.")
if SOURCE == "CSV propio":
    def _known():
        d = load(_DATA_VERSION)
        return dict(zip(d["team"], d["team_id"]))
    csvmode.run(crest, _known, club_colors)
    st.stop()

REQUIRED = ["team_poss", "pos_breakdown", "age", "formation", "pos_share"]
if st.sidebar.button("↻ Recargar datos", help="Vuelve a leer los CSV de GitHub"):
    st.cache_data.clear()
df_raw = load(_DATA_VERSION)
if any(c not in df_raw.columns for c in REQUIRED):  # caché de una versión antigua: se limpia sola
    st.cache_data.clear()
    df_raw = load(_DATA_VERSION)
leagues = [lg for lg in D.MY_LEAGUES + D.BIG5 if lg in set(df_raw["league"])]
pools = ["CAM", "W", "ST", "DM", "FB", "CB", "GK"]

with st.sidebar:
    st.header("Filtros")
    league = st.selectbox("Liga", leagues)
    plabel = st.selectbox("Posición", [D.POOL_LABEL[p] for p in pools])
    pool = pools[[D.POOL_LABEL[p] for p in pools].index(plabel)]
    minmin = st.slider("Minutos mínimos", 0, 1500, 540, step=90)
    padj = st.toggle("Ajustar acciones defensivas por posesión", value=True,
                     help="Entradas, intercepciones, recuperaciones, despejes, bloqueos y balones ganados arriba "
                          "× 50 / posesión del rival. Así no salen inflados los defensores de equipos que defienden mucho.")
    has_poss = df_raw.loc[df_raw["league"] == league, "team_poss"].notna().any()
    if padj and not has_poss:
        st.caption("Sin datos de posesión para esta liga: se usan los valores sin ajustar.")
    df = D.possession_adjust(df_raw) if padj else df_raw
    padj_on = padj and has_poss
    styles = st.session_state.setdefault("styles", {})
    up = st.file_uploader(f"Estilo de equipos · {league} (CSV, opcional)", type="csv", key=f"style_{league}",
                          help="Rankings por métrica: métricas en filas, equipos en columnas (1 = primero de la liga).")
    if up is not None:
        try:
            styles[league] = S.parse(up.getvalue())
        except Exception as e:  # noqa: BLE001
            st.error(f"No he podido leer el CSV: {e}")
    if league in styles:
        st.caption(f"Estilo cargado: {styles[league].shape[0]} métricas · {styles[league].shape[1]} equipos")
    has_age = df["age"].notna().any()
    if has_age:
        amin, amax = st.slider("Edad", 15, 40, (15, 40))
    else:
        amin, amax = 15, 40
        st.caption("Edad: disponible cuando corra el script de posiciones.")
    st.divider()
    handle = st.text_input("Handle", "@ddelgadom89")
    cmode = st.radio("Colores del informe", ["Del escudo", "Manual"], horizontal=True)
    if cmode == "Manual":
        mc1 = st.color_picker("Principal", "#0B3D91")
        mc2 = st.color_picker("Top 10%", "#D0202E")
    upd = df.groupby("league")["updated"].first()
    st.caption("Datos FotMob: " + " · ".join(f"{k} {upd.get(k, '')}" for k in leagues))

pdf = D.league_pool(df, league, pool, minmin)
if len(pdf) < 5:
    st.warning("Hay muy pocos jugadores con esos filtros. Baja los minutos mínimos.")
    st.stop()
an = D.analyze(pdf, pool)
share_keys = [k for k in D.SHARE if pool != "GK" and k in pdf and pdf[k].notna().sum() >= 5]
share_pct = pdf[share_keys].rank(pct=True) * 100 if share_keys else None
age_on = (amin, amax) != (15, 40)


def by_age(frame):
    """Filtro de edad (los percentiles siempre se calculan contra todo el grupo)."""
    if not age_on:
        return frame
    return frame[frame["age"].between(amin, amax + 0.999)]


age_txt = f" · ages {amin}–{amax}" if age_on else ""
view = by_age(pdf)
if view.empty:
    st.warning("Ningún jugador cumple el filtro de edad.")
    st.stop()
est = df[df["league"] == league]["pos_est"].mean()
if est > 0.5:
    st.info(f"Las posiciones de {league} están estimadas a partir de las estadísticas hasta que el repo "
            f"tenga `data/positions.csv` (workflow «FotMob posiciones»).")

tab1, tabF, tabE, tab2, tab3, tabT = st.tabs(["Informe", "Ficha", "Encaje", "Rol y cuadrante", "Tabla", "Equipos"])

# --- Informe ----------------------------------------------------------------
with tab1:
    order = an["zr"].loc[view.index].sort_values(ascending=False).index
    age_s = lambda u: "" if pd.isna(pdf.at[u, "age"]) else f"  ·  {int(pdf.at[u, 'age'])} años"  # noqa: E731
    names = {f"{pdf.at[u, 'player']} — {pdf.at[u, 'team']}  ·  Z {an['zr'][u]:.1f}{age_s(u)}": u for u in order}
    c1_, c2_ = st.columns([3, 2])
    uid = names[c1_.selectbox("Jugador", list(names))]
    scopes = {}
    big5 = [lg for lg in D.BIG5 if lg in set(df["league"])]
    if big5:
        scopes["Big five"] = (big5, "the big five leagues")
    scopes["Mis ligas"] = (leagues, "my scouting leagues")
    scopes["Todas"] = (leagues + big5, "all leagues")
    scope = c2_.radio("Perfiles similares en", list(scopes), horizontal=True)
    sim_leagues, sim_name = scopes[scope]
    p = df.loc[uid]
    mode = c2_.radio("Ordenar similares por", ["Perfil + nivel", "Solo perfil"], horizontal=True,
                     help="Perfil: tipo de jugador. Nivel: calidad dentro de su liga + fuerza de la liga.")
    wp = 0.7 if mode == "Perfil + nivel" else 1.0
    sims, nk = D.similar(df, uid, pool, minmin, sim_leagues, n=5, w_profile=wp, filt=by_age)
    sim_name += (f" (ages {amin}–{amax})" if age_on else "")
    headline = st.text_area("Titular", C.auto_headline(p, an, pool), height=68)
    c1, c2 = (mc1, mc2) if cmode == "Manual" else club_colors(crest(p["team_id"]))
    with st.spinner("Dibujando informe…"):
        png = C.report(p, an, pdf, sims, nk, sim_name, pool, minmin, c1, c2, headline, handle, crest, wp,
                       padj=padj_on)
    st.download_button("⬇ Descargar informe (PNG)", png, f"{p['player'].replace(' ', '_')}_report.png", "image/png",
                       type="primary")
    st.image(png, width="stretch")

# --- Ficha ------------------------------------------------------------------
with tabF:
    ranks = S.factor_ranks(p["team"], styles.get(league), D.team_context(league))
    flags, notes = S.context(pool, p["team"], ranks, padj_on)
    ps_all = F.pillar_scores(an, uid)
    shots_lg = D.load_shots(league)
    my_shots = shots_lg[shots_lg["player_id"] == int(p["player_id"])] if shots_lg is not None else None
    model = SH.build(p, an, pdf, pool, league, minmin, ps_all, flags, notes, sims, padj_on, c1, c2,
                     p.get("season", "") if pd.notna(p.get("season", "")) else "", shots=my_shots)
    with st.spinner("Preparando ficha en PNG…"):
        fpng = SH.png(model, crest, handle)
    tabF.download_button("⬇ Descargar ficha (PNG)", fpng, f"{p['player'].replace(' ', '_')}_ficha.png", "image/png",
                         type="primary")
    st.markdown(SH.html(model), unsafe_allow_html=True)
    st.write("")
    if pool != "GK" and shots_lg is not None:
        mysh = my_shots
        if len(mysh):
            with st.expander("Mapa de tiros (PNG aparte)", expanded=False):
                np_n = int((~mysh["penalty"]).sum())
                spng = C.shot_map(mysh, p["player"], f"{p['team']} · {league} {p.get('season', '')} · {np_n} "
                                  f"non-penalty shots in {int(p['matches'])} games", handle,
                                  crest(p["team_id"]), model["accent"], kicker=f"Shot map · {league}")
                m1, m2 = st.columns([1.4, 1])
                m1.image(spng, width="stretch")
                m2.download_button("⬇ Descargar mapa de tiros (PNG)", spng,
                                   f"{p['player'].replace(' ', '_')}_tiros.png", "image/png")
                m2.caption("Tamaño = xG del tiro · relleno = gol · rombo = cabeza. Sin penaltis ni goles en propia.")
    if share_keys:
        with st.expander("Share of team output"):
            rows = "".join(F.bar_row(D.LABEL[k].replace(" share", ""), share_pct.loc[uid, k],
                                     "–" if pd.isna(p[k]) else f"{p[k]:.0f}% of team",
                                     rank_txt=F.rank_txt(pdf[k], uid)) for k in share_keys)
            st.markdown(F.CSS + f'<div class="fx-card"><div class="fx-note" style="margin:0 0 6px">Grey: % of his '
                        f'team\'s per-match output he produces per 90 · P = percentile of that share vs the {len(pdf)} '
                        f'{D.POOL_SHORT[pool]}.</div>{rows}</div>', unsafe_allow_html=True)
    style_html = S.card(styles[league], p["team"]) if league in styles else None
    if style_html:
        with st.expander("Team style (your CSV)", expanded=True):
            st.markdown(F.CSS + style_html, unsafe_allow_html=True)
    elif league in styles:
        st.caption(f"No encuentro a {p['team']} en el CSV de estilo.")

# --- Rol y cuadrante -----------------------------------------------------------
with tabE:
    st.subheader(f"¿En qué equipo encaja mejor {p['player']}?")
    st.caption("Score = encaje con el estilo del equipo (lo que ese estilo pide a su posición, como en la pestaña "
               "Equipos) + encaje con su formación habitual (si usa su papel) + nivel (si sería titular allí). "
               "Estilo: tu CSV si lo has subido para esa liga, si no el aproximado de FotMob.")
    e1, e2, e3, e4 = st.columns([1.3, 1.1, 0.8, 0.8])
    scope_e = e1.radio("Buscar en", ["Su liga", "Top 5", "Resto de ligas", "Todas"], horizontal=True, key="fit_scope")
    crit_e = e2.radio("Criterio", ["Su estilo", "Estilo + carencias"], horizontal=True, key="fit_crit",
                      help="Carencias: suma lo que le falta al equipo (gol, creación o defensa) si está en la mitad baja.")
    w_form = e3.slider("Peso formación", 0, 50, 25, step=5, key="fit_wf") / 100
    w_lvl = e4.slider("Peso nivel", 0, 50, 20, step=5, key="fit_wl",
                      help="Premia los equipos de ligas donde su nivel sería el de un titular sólido: ni muy por "
                           "debajo (no le daría) ni muy por encima (se le queda pequeño).") / 100
    all_lg = sorted(df["league"].unique())
    big5 = set(D.BIG5)
    lgs_e = ([league] if scope_e == "Su liga" else [l for l in all_lg if l in big5] if scope_e == "Top 5"
             else [l for l in all_lg if l not in big5] if scope_e == "Resto de ligas" else all_lg)
    ppct = D.role_pct(pdf, pool, an).loc[uid].copy()
    if pd.notna(p.get("height")):
        ppct["height"] = pdf["height"].rank(pct=True)[uid] * 100
    pe = p.copy()
    pe["_zr"] = an["zr"][uid]
    with st.spinner("Comparando con todos los equipos…"):
        fit = T.player_fit(pe, ppct, pool, df, styles, lgs_e, needs=crit_e != "Su estilo", w_form=w_form,
                           w_lvl=w_lvl)
    if fit.empty:
        st.info("No hay datos de estilo de equipos para esas ligas.")
    else:
        cur = fit[fit["current"]]
        if len(cur):
            pos_cur = int((fit["score"] > cur["score"].iloc[0]).sum()) + 1
            st.caption(f"Su equipo actual, {p['team']}, sale {pos_cur}º de {len(fit)} (score {cur['score'].iloc[0]:.0f}).")
        st.markdown(T.fit_cards(fit[~fit["current"]].head(3), F.crest_url), unsafe_allow_html=True)
        tbl_e = fit.head(25).copy()
        tbl_e["team"] = np.where(tbl_e["current"], tbl_e["team"] + " (actual)", tbl_e["team"])
        tbl_e = tbl_e[["team", "league", "formation", "score", "style", "form_fit", "level", "why", "src"]]
        tbl_e[["score", "style", "form_fit"]] = tbl_e[["score", "style", "form_fit"]].round(0)
        tbl_e["level"] = tbl_e["level"].round(1)
        st.dataframe(tbl_e, hide_index=True, width="stretch", height=min(60 + 35 * len(tbl_e), 760), column_config={
            "team": "Equipo", "league": "Liga", "formation": "Formación",
            "score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%d"),
            "style": st.column_config.NumberColumn("Encaje estilo", format="%d",
                                                   help="Media de sus percentiles en lo que pide el estilo del equipo"),
            "form_fit": st.column_config.NumberColumn("Encaje formación", format="%d",
                                                      help="100 = la formación usa su papel · 65 = uno cercano · 25 = no"),
            "level": st.column_config.NumberColumn("Nivel allí", format="%.1f",
                                                   help="Su Z-Rating corregido por la fuerza de esa liga (50 = media "
                                                        "de la posición allí; 55 ≈ titular sólido)"),
            "why": "Por qué encaja", "src": "Estilo"})

with tab2:
    rpct = D.role_pct(pdf, pool, an)
    presets = [sp for sp in D.ROLE_PRESETS.get(pool, [D.ROLES[pool]]) if D.preset_ok(sp, rpct)]
    pnames = [sp[0] for sp in presets] + ["Personalizada"]
    pick = st.selectbox("Combinación de ejes", pnames, key=f"rolepick_{pool}",
                        format_func=lambda t: t if t == "Personalizada" else
                        f"{t} · {presets[pnames.index(t)][1][0]} vs {presets[pnames.index(t)][2][0]}",
                        help="Cada combinación cruza dos ejes hechos con varias métricas (percentiles ponderados). "
                             "«Personalizada» para elegir tú las métricas de cada eje.")
    spec = presets[0]
    if pick == "Personalizada":
        allk = list(rpct.columns)
        e1, e2 = st.columns(2)
        xn = e1.text_input("Nombre del eje X", "Eje X", key=f"xn_{pool}")
        xk = e1.multiselect("Métricas del eje X", allk, default=allk[:2], format_func=D.LABEL.get, key=f"xk_{pool}")
        yn = e2.text_input("Nombre del eje Y", "Eje Y", key=f"yn_{pool}")
        yk = e2.multiselect("Métricas del eje Y", allk, default=allk[2:4], format_func=D.LABEL.get, key=f"yk_{pool}")
        if xk and yk:
            spec = (f"{xn} + {yn}", (xn or "X", {k: 1 for k in xk}), (yn or "Y", {k: 1 for k in yk}))
        else:
            st.warning("Elige al menos una métrica en cada eje. Mientras tanto se muestra la primera combinación.")
    else:
        spec = presets[pnames.index(pick)]
    rs, meta = D.role_scores(pdf, pool, spec)
    st.caption(f"{meta['title']}: {meta['x']} + {meta['y']}. Puntuaciones 0–100 dentro de la muestra "
               f"({len(pdf)} jugadores).")
    rs = rs.loc[view.index]
    png_r = C.role_ranking(rs, df, meta, pool, league + age_txt, minmin, handle, crest, league_logo(league))
    st.image(png_r, width="stretch")
    st.download_button("Descargar ranking", png_r, f"{meta['title'].replace(' ', '_')}_{league}.png", "image/png")
    st.divider()
    kind = st.radio("Gráfico", ["Cuadrante de rol", "Dos métricas", "Solapamiento (3 métricas)", "Pases"],
                    horizontal=True)
    q1, q2 = st.columns([3, 1])
    opts = {f"{pdf.at[u, 'player']} — {pdf.at[u, 'team']}": u for u in rs.sort_values("Index", ascending=False).index}
    hl = [opts[k] for k in q1.multiselect("Destacar", list(opts))] if kind in ("Cuadrante de rol", "Dos métricas") else []
    keys = an["keys"] + share_keys
    season = pdf["season"].dropna().iloc[0] if pdf["season"].notna().any() else ""
    if kind == "Cuadrante de rol":
        nlab = q2.slider("Nombres", 5, 30, 12)
        png_q = C.quadrant(rs, df, meta, pool, league + age_txt, minmin, handle, crest, hl, nlab)
        fname = f"{meta['x']}_vs_{meta['y']}_{league}.png"
    elif kind == "Dos métricas":
        nlab = q2.slider("Nombres", 5, 40, 24)
        presets = [(t, x, y) for t, x, y in C.SCATTER_PRESETS if x in keys and y in keys]
        choice = st.selectbox("Combinación", [t for t, _, _ in presets] + ["Personalizada"])
        if choice == "Personalizada":
            m1, m2, m3 = st.columns([1, 1, 2])
            xk = m1.selectbox("Eje X", keys, format_func=D.LABEL.get)
            yk = m2.selectbox("Eje Y", keys, index=min(1, len(keys) - 1), format_func=D.LABEL.get)
            title = m3.text_input("Título", f"{D.LABEL[yk]} vs {D.LABEL[xk]}")
        else:
            title, xk, yk = next(p_ for p_ in presets if p_[0] == choice)
        png_q = C.metric_scatter(view, pdf, xk, yk, title, league + age_txt, season, minmin, handle, crest,
                                 highlight=hl, pool=pool, max_labels=nlab)
        fname = f"{title}_{league}.png"
    elif kind == "Pases":
        # todas las posiciones de campo (o una) de la liga, con filtro de equipo opcional
        out_pools = [p_ for p_ in pools if p_ != "GK"]
        base = df[(df["league"] == league) & (df["pool"].isin(out_pools)) & (df["minutes"] >= minmin)]
        f1, f2 = st.columns(2)
        pos_opts = ["Todas las posiciones"] + [D.POOL_LABEL[p_] for p_ in out_pools]
        pos_pick = f1.selectbox("Posición", pos_opts, index=pos_opts.index(D.POOL_LABEL[pool]) if pool != "GK" else 0,
                                key="pass_pos")
        ppool = "" if pos_pick == pos_opts[0] else out_pools[pos_opts.index(pos_pick) - 1]
        ref = (base if not ppool else base[base["pool"] == ppool]).copy()  # media y quinto superior: toda la liga
        if "longpct" in ref:  # precisión en largo con muy pocos intentos = ruido (0,5 de 0,5 = 100%)
            att = ref["long"] / (ref["longpct"] / 100)
            ref.loc[~(att >= 1.5), "longpct"] = np.nan
        teams_ = sorted(ref["team"].dropna().unique())
        team_pick = f2.selectbox("Equipo", ["Todos los equipos"] + teams_, key="pass_team")
        pv = by_age(ref if team_pick == "Todos los equipos" else ref[ref["team"] == team_pick])
        PASS_PRESETS = [("Volume and accuracy", "passes", "passpct"),
                        ("Long passing", "long", "longpct"),
                        ("Short vs long", "passes", "long"),
                        ("Passing that creates", "passes", "chances"),
                        ("Long balls that create", "long", "chances"),
                        ("Accuracy vs creation", "passpct", "xa")]
        pkeys = [k for k in ("passes", "passpct", "long", "longpct", "chances", "bigch", "xa", "assists")
                 if k in ref and ref[k].notna().sum() >= 5]
        PASS_PRESETS = [t for t in PASS_PRESETS if t[1] in pkeys and t[2] in pkeys]
        choice = st.selectbox("Combinación", [t for t, _, _ in PASS_PRESETS] + ["Personalizada"], key="pass_combo",
                              help="FotMob no da pases progresivos ni que rompen líneas. Lo más cercano son "
                                   "«Chances created» (pases que acaban en tiro) y xA.")
        if choice == "Personalizada":
            m1, m2, m3 = st.columns([1, 1, 2])
            xk = m1.selectbox("Eje X", pkeys, format_func=D.LABEL.get, key="pass_x")
            yk = m2.selectbox("Eje Y", pkeys, index=min(1, len(pkeys) - 1), format_func=D.LABEL.get, key="pass_y")
            title = m3.text_input("Título", f"{D.LABEL[yk]} vs {D.LABEL[xk]}", key="pass_title")
        else:
            title, xk, yk = next(p_ for p_ in PASS_PRESETS if p_[0] == choice)
        popts = {f"{r.player} — {r.team}": u for u, r in pv.sort_values(yk, ascending=False).iterrows()}
        hl = [popts[k] for k in q1.multiselect("Destacar", list(popts), key="pass_hl")]
        nlab = q2.slider("Nombres", 5, 40, 24 if team_pick == "Todos los equipos" else 30, key="pass_nlab")
        if pv[[xk, yk]].dropna().shape[0] < 2:
            st.warning("No hay suficientes jugadores con esos filtros.")
            st.stop()
        who = (D.POOL_SHORT[ppool] if ppool else "outfield players")
        if team_pick != "Todos los equipos":
            who += f" of {team_pick}"
            st.caption("Medias y «top fifth» calculados con toda la liga, para ver a ese equipo en contexto.")
        png_q = C.metric_scatter(pv, ref, xk, yk, title, league + age_txt, season, minmin, handle, crest,
                                 highlight=hl, pool=who, max_labels=nlab,
                                 context=ref if team_pick != "Todos los equipos" else None)
        if "longpct" in (xk, yk):
            st.caption("Precisión en balón largo: solo jugadores con 1,5+ intentos por 90.")
        fname = f"{title}_{league}_{team_pick if team_pick != 'Todos los equipos' else 'all'}.png"
    else:
        defaults = [k for k in C.VENN_PRESETS.get(pool, []) if k in keys]
        defaults += [k for k in keys if k not in defaults][: 3 - len(defaults)]
        v1, v2, v3 = st.columns(3)
        ks = [col.selectbox(f"Métrica {i + 1}", keys, index=keys.index(defaults[i]), format_func=D.LABEL.get)
              for i, col in enumerate((v1, v2, v3))]
        if len(set(ks)) < 3:
            st.warning("Elige tres métricas distintas.")
            st.stop()
        allpct = pd.concat([an["pct"], share_pct], axis=1) if share_pct is not None else an["pct"]
        png_q = C.venn(view, allpct, ks, league + age_txt, season, minmin, handle, crest, pool)
        fname = f"Overlap_{league}_{pool}.png"
    st.image(png_q, width="stretch")
    st.download_button("Descargar gráfico", png_q, fname.replace(" ", "_").replace("?", ""), "image/png")

# --- Tabla ------------------------------------------------------------------
with tab3:
    t = view[["player", "team", "role", "age", "height", "market_value", "minutes"]].copy()
    t["age"] = t["age"].round(0)
    t["role"] = t["role"].map(D.ROLE_LABEL)
    t["% en su posición"] = (view["pos_share"] * 100).round(0)
    t["Formación equipo"] = view["formation"]
    t["Z-Rating"] = an["zr"].loc[view.index].round(1)
    t["Puesto"] = an["zr"].rank(ascending=False, method="min").loc[view.index].astype(int).astype(str) + f" / {len(pdf)}"
    for c in an["pillars"]:
        t[c] = an["pillars"].loc[view.index, c].round(0)
    show = st.multiselect("Métricas", an["keys"] + share_keys, default=an["keys"][:6], format_func=D.LABEL.get)
    for k in show:
        t[D.LABEL[k]] = view[k].round(2 if k not in D.SHARE else 0)
        src = share_pct if k in D.SHARE else an["pct"]
        t[f"{D.LABEL[k]} · percentil"] = src.loc[view.index, k].round(0)
    t = t.sort_values("Z-Rating", ascending=False)
    cfg = {"player": "Jugador", "team": "Equipo", "role": "Posición", "minutes": "Min",
           "age": st.column_config.NumberColumn("Edad", format="%d"),
           "height": st.column_config.NumberColumn("Altura", format="%d cm"),
           "market_value": st.column_config.NumberColumn("Valor (€)", format="compact"),
           "% en su posición": st.column_config.NumberColumn("% en su posición", format="%d%%"),
           "Z-Rating": st.column_config.ProgressColumn("Z-Rating", min_value=30, max_value=70, format="%.1f")}
    cfg.update({f"{D.LABEL[k]} · percentil": st.column_config.ProgressColumn(
        f"{D.LABEL[k]} · percentil", min_value=0, max_value=100, format="P%d",
        help=f"Percentil vs los {len(pdf)} jugadores del grupo: P80 = supera al 80 %") for k in show})
    st.dataframe(t, column_config=cfg, hide_index=True, width="stretch", height=620)
    st.download_button("Descargar CSV", t.to_csv(index=False).encode(), f"{league}_{pool}.csv", "text/csv")
    if league in styles:
        with st.expander(f"Estilo de equipos · {league}"):
            sty = styles[league]
            n = int(sty.max().max())
            st.dataframe(sty.style.background_gradient(cmap="RdYlGn_r", vmin=1, vmax=n).format("{:.0f}"),
                         width="stretch", height=min(40 + 35 * len(sty), 700))
            st.caption("Ranking en la liga (1 = primero en esa métrica).")


# --- Equipos ----------------------------------------------------------------
with tabT:
    sty_csv = styles.get(league)
    sty = sty_csv if sty_csv is not None else T.fotmob_style(league)
    if sty is None:
        st.info("Sube en la barra lateral el CSV de estilo de esta liga para ver los equipos.")
        st.stop()
    source = "your CSV" if sty_csv is not None else "FotMob team stats"
    if sty_csv is None:
        st.caption("Sin CSV de estilo para esta liga: uso un estilo aproximado con las estadísticas de equipo de FotMob. "
                   "Sube el CSV en la barra lateral para afinarlo.")
    lg_df = df[df["league"] == league]
    ids = lg_df.groupby("team")["team_id"].first()
    team_col = st.selectbox("Equipo", sorted(sty.columns), key="team_pick")
    fm_team = S.match_team(team_col, ids.index)
    tid = ids.get(fm_team) if fm_team else None
    logo = f"https://images.fotmob.com/image_resources/logo/teamlogo/{int(tid)}.png" if tid is not None else ""
    acc_t = SH._accent(*club_colors(crest(tid))) if tid is not None else "#C8102E"
    vals, ranks = T.team_table(league)
    fm_metrics_team = S.match_team(team_col, vals.index) if vals is not None else None
    note = None if sty_csv is not None else ("Approximate style ranks from FotMob team stats. 1º = highest in the "
                                             "league (for goals and xG conceded, 1º = fewest). Filled dot = top third, "
                                             "hollow = bottom third.")
    st.markdown(T.team_sheet(sty, team_col, league, logo, source, vals, ranks, fm_metrics_team, acc_t, note),
                unsafe_allow_html=True)
    ex_v, ex_r, ex_i = T.team_extras(league)
    if tid is not None and ex_v is not None:
        st.markdown(T.extras_sheet(ex_v, ex_r, ex_i, int(tid), acc_t), unsafe_allow_html=True)
    st.write("")

    tm, tmeta = T.team_matrix(league)
    if tm is not None and len(tm) >= 4:
        st.subheader("Todos los equipos")
        presets_t = [p_ for p_ in T.TEAM_SCATTER_PRESETS if p_[1] in tmeta and p_[2] in tmeta
                     and tm[[p_[1], p_[2]]].dropna().shape[0] >= 4]
        tnames = [t_ for t_, *_ in presets_t] + ["Personalizada"]
        tc1, tc2 = st.columns([2, 2])
        tchoice = tc1.selectbox("Combinación", tnames, key="tsc_combo",
                                help="Los ejes de «menos es mejor» (xG en contra, goles encajados…) se invierten: "
                                     "arriba a la derecha siempre es lo bueno.")
        if tchoice == "Personalizada":
            opts_t = [k for k in tmeta if tm[k].notna().sum() >= 4]
            u1, u2, u3 = st.columns([1, 1, 1.2])
            txk = u1.selectbox("Eje X", opts_t, key="tsc_x")
            tyk = u2.selectbox("Eje Y", opts_t, index=min(1, len(opts_t) - 1), key="tsc_y")
            ttitle = u3.text_input("Título", f"{tyk} vs {txk}", key="tsc_title")
        else:
            ttitle, txk, tyk = next(p_ for p_ in presets_t if p_[0] == tchoice)
        name_of = dict(zip(tm["team"], tm.index))
        dflt = [n for n, k in name_of.items() if tid is not None and k == int(tid)]
        thl = [name_of[n] for n in tc2.multiselect("Destacar", sorted(name_of), default=dflt, key="tsc_hl")]
        tseason = df.loc[df["league"] == league, "season"].dropna()
        png_t = C.team_scatter(tm, tmeta, txk, tyk, ttitle, league, tseason.iloc[0] if len(tseason) else "", handle,
                               crest, thl, acc_t)
        st.image(png_t, width="stretch")
        st.download_button("Descargar gráfico de equipos", png_t, f"{ttitle}_{league}.png".replace(" ", "_"),
                           "image/png", key="dl_tsc")

    sff = SF.team_frame(league)
    if sff is not None and len(sff) >= 6:
        st.subheader("Estilo de todos los equipos")
        mk = st.radio("Mapa", list(SF.MAPS), format_func=lambda k: SF.MAPS[k]["es"], horizontal=True, key="sf_map")
        sseason0 = df.loc[df["league"] == league, "season"].dropna()
        hl_map = [int(tid)] if tid is not None else []
        png_sm = SF.map_scatter(sff, mk, league, sseason0.iloc[0] if len(sseason0) else "", handle, crest, hl_map, acc_t)
        if png_sm is not None:
            st.image(png_sm, width="stretch")
            st.download_button("Descargar mapa", png_sm, f"{mk}_{league}.png".replace(" ", "_"), "image/png",
                               key="dl_sm")
        else:
            st.caption("No hay datos suficientes para este mapa en esta liga.")
    if sff is not None and len(sff) >= 6 and tid is not None and int(tid) in sff.index:
        st.subheader("Filtros de estilo")
        sc1, sc2 = st.columns([2, 3])
        sty_pick = sc1.selectbox("Estilo", list(SF.STYLES), format_func=lambda k: SF.STYLES[k]["es"], key="sf_style",
                                 help="3 filtros por estilo. Los umbrales son percentiles de la propia liga, así que "
                                      "valen igual en cualquier liga.")
        lm_ = SF.league_map(sff)
        nf_ = lm_.attrs["n"][sty_pick]
        fits = lm_.index[lm_[sty_pick] == nf_].tolist()
        sc2.caption(f"Cumplen los {nf_} filtros en la liga: {', '.join(fits) if fits else 'ninguno'}"
                    + ("" if nf_ == 3 else " · esta liga no tiene mapa de tiros, así que un filtro no se puede medir"))
        sseason = df.loc[df["league"] == league, "season"].dropna()
        sseason = sseason.iloc[0] if len(sseason) else ""
        png_sf = SF.filters_png(sff, int(tid), sty_pick, league, sseason, handle, crest(int(tid)), acc_t)
        st.image(png_sf, width="stretch")
        st.download_button("Descargar filtros de estilo", png_sf,
                           f"Style_{sty_pick}_{sff.at[int(tid), 'team']}.png".replace(" ", "_"), "image/png", key="dl_sf")
        with st.expander("Mapa de estilos de la liga", expanded=False):
            png_map = SF.map_png(sff, league, sseason, handle, sff.at[int(tid), "team"], acc_t)
            st.image(png_map, width="stretch")
            st.download_button("Descargar mapa de estilos", png_map, f"Style_map_{league}.png".replace(" ", "_"),
                               "image/png", key="dl_sfmap")

    shots_lg = D.load_shots(league)
    if shots_lg is not None and tid is not None:
        st.subheader("Mapa de tiros del equipo")
        acc = SH._accent(*club_colors(crest(tid)))
        nm = fm_team or team_col
        s1, s2 = st.columns(2)
        for col, sel, lab in ((s1, shots_lg["team_id"] == tid, "Shots for"),
                              (s2, shots_lg["opp_id"] == tid, "Shots against")):
            d = shots_lg[sel]
            if len(d):
                img = C.shot_map(d, f"{nm} · {lab}", f"{league} · {d['match_id'].nunique()} games · "
                                 f"{int((~d['penalty']).sum())} non-penalty shots", handle, crest(tid), acc,
                                 kicker=f"Team shot map · {league}")
                col.image(img, width="stretch")
                col.download_button(f"⬇ {lab} (PNG)", img, f"{nm}_{lab}.png".replace(" ", "_"), "image/png",
                                    key=f"dl_{lab}")
    # --- Plantilla y necesidades ---
    sq = None
    if tid is not None:
        fi = (ex_i or {}).get(int(tid), {})
        sq = T.squad_needs(df, league, int(tid), minmin, fi.get("formation"))
    if sq is not None:
        st.subheader("Plantilla y necesidades")
        fs = fi.get("form_share")
        note = f"{fs:.0%} of games" if fs and fs == fs else "assumed shape"
        st.markdown(T.squad_sheet(sq, fm_team or team_col, league, note, acc_t), unsafe_allow_html=True)
        st.write("")
        order = [n["pool"] for n in sq["needs"]] + [p_ for p_ in pools if p_ not in {n["pool"] for n in sq["needs"]}]
        pool_r = st.selectbox("Posición a reforzar", order,
                              format_func=lambda p_: f"{T.POS_ES.get(p_, D.POOL_LABEL[p_])}"
                              + next((f" · {n['tag'].lower()}" for n in sq["needs"] if n["pool"] == p_), ""),
                              key=f"pool_r_{league}_{tid}", help="Por defecto, la más urgente según los datos.")
        starter_lvl = next((n["starter_nivel"] for n in sq["needs"] if n["pool"] == pool_r), None)
    else:
        pool_r, starter_lvl = pool, None
    st.subheader(f"Jugadores que encajan · {D.POOL_LABEL[pool_r]}")
    a1, a2, a3 = st.columns([1.2, 1.2, 1])
    with a1:
        mode = st.radio("Criterio", ["Su estilo", "Estilo + carencias"], horizontal=True,
                        help="Carencias: suma lo que le falta al equipo (gol, creación o defensa) cuando está en la mitad baja de la liga.")
    with a2:
        scope = st.radio("Buscar en", ["Su liga", "Top 5", "Resto de ligas"], horizontal=True,
                         help="Top 5: Premier, LaLiga, Serie A, Bundesliga y Ligue 1. Resto: las demás. "
                              "Su propia liga queda fuera de las otras dos opciones.")
    with a3:
        w_fit = st.slider("Peso del encaje", 0, 100, 60, step=10,
                          help="El resto es nivel: Z-Rating ajustado a la fuerza de la liga del equipo.") / 100
    b1, b2 = st.columns(2)
    with b1:
        maxv = st.number_input("Valor de mercado máximo (M€, 0 = sin límite)", 0.0, 300.0, 0.0, step=0.5)
    with b2:
        nshow = st.slider("Jugadores a mostrar", 10, 50, 20, step=5)
    active = T.team_needs(sty, team_col, pool_r, needs=mode != "Su estilo")
    st.markdown(T.needs_sheet(active, pool_r, acc_t), unsafe_allow_html=True)
    st.write("")
    all_lg = sorted(df["league"].unique())
    big5 = set(D.BIG5)
    lgs = ([league] if scope == "Su liga"
           else [l for l in all_lg if l in big5 and l != league] if scope == "Top 5"
           else [l for l in all_lg if l not in big5 and l != league])
    res = T.candidates(df, pool_r, minmin, league, active, w_fit, exclude_team=fm_team, leagues=lgs)
    if res.empty:
        st.warning("No hay jugadores con esos filtros.")
    else:
        res = by_age(res)
        if maxv > 0:
            res = res[res["market_value"].fillna(0) <= maxv * 1e6]
        res = res.head(nshow)
        dims = [n for n, *_ in active if n in res]
        sp_cols = [c for c in ("hdr_goals_tot", "sp_goals_tot") if "Set pieces" in dims and c in res
                   and res[c].notna().any()]
        vs_cols = []
        if starter_lvl is not None:
            res["vs titular"] = res["Nivel"] - starter_lvl
            vs_cols = ["vs titular"]
        tbl = res[["player", "team", "league", "age", "market_value", "minutes", "Score", "Encaje", "Nivel"] + vs_cols
                  + ["Z-Rating"] + dims + sp_cols].copy()
        tbl = tbl.rename(columns={n: T.DIM_ES.get(n, n) for n in dims})
        tbl["age"] = tbl["age"].round(0)
        for c in ["Score", "Encaje", "Nivel", "Z-Rating"] + vs_cols + [T.DIM_ES.get(n, n) for n in dims]:
            tbl[c] = tbl[c].round(0 if c != "Z-Rating" else 1)
        cfg = {"player": "Jugador", "team": "Equipo", "league": "Liga", "minutes": "Min",
               "age": st.column_config.NumberColumn("Edad", format="%d"),
               "market_value": st.column_config.NumberColumn("Valor (€)", format="compact"),
               "Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%d",
                                                        help="Peso del encaje × Encaje + resto × Nivel"),
               "Encaje": st.column_config.NumberColumn("Encaje", format="%d",
                                                       help="Media ponderada de sus percentiles en lo que pide el estilo del equipo"),
               "Nivel": st.column_config.NumberColumn("Nivel", format="%d",
                                                      help=f"Z-Rating ajustado a la fuerza de la liga ({league}): 30 → 0, 75 → 100"),
               "Z-Rating": st.column_config.NumberColumn("Z-Rating (su liga)", format="%.1f"),
               "vs titular": st.column_config.NumberColumn("vs titular", format="%+d",
                                                           help="Nivel del candidato menos el del titular más flojo "
                                                                "del equipo en ese puesto (+ = le mejora)"),
               "hdr_goals_tot": st.column_config.NumberColumn("Goles de cabeza", format="%d"),
               "sp_goals_tot": st.column_config.NumberColumn("Goles a balón parado", format="%d",
                                                             help="Córner, falta y saque de banda (sin penaltis)")}
        cfg.update({T.DIM_ES.get(n, n): st.column_config.NumberColumn(T.DIM_ES.get(n, n), format="P%d",
                    help="Percentil en su liga y posición") for n in dims})
        st.dataframe(tbl, column_config=cfg, hide_index=True, width="stretch", height=min(60 + 35 * len(tbl), 760))
        st.download_button("Descargar CSV", tbl.to_csv(index=False).encode(),
                           f"encaje_{team_col}_{pool_r}.csv".replace(" ", "_"), "text/csv")
        st.caption("Encaje = percentiles del jugador (dentro de su liga y posición) en las métricas que pide cada rasgo, "
                   "ponderados por lo marcado que es ese rasgo en el equipo. Nivel = Z-Rating corregido por la fuerza "
                   "de la liga, para que un 65 en una liga menor no valga lo mismo que en la Premier.")
