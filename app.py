"""
Scouting app — FotMob (Ekstraklasa, Slovakia, Czech)
Lee los CSV que GitHub Actions actualiza cada semana en tus repos de datos.
"""
import io
import os

import altair as alt
import matplotlib
import numpy as np
import pandas as pd
import requests
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

# ----------------------------------------------------------------------------
# Configuración de ligas — añade aquí la checa cuando tengas el repo
# ----------------------------------------------------------------------------
RAW = "https://raw.githubusercontent.com/ddelgadom89"
LEAGUES = {
    "Ekstraklasa": {
        "attack": f"{RAW}/fotmob-ekstraklasa/main/data/fotmob_attack_latest.csv",
        "defence": f"{RAW}/fotmob-ekstraklasa/main/data/fotmob_defence_latest.csv",
    },
    "Slovakia 1. liga": {
        "attack": f"{RAW}/fotmob-slovakia/main/data/slovakia/fotmob_attack_latest.csv",
        "defence": f"{RAW}/fotmob-slovakia/main/data/slovakia/fotmob_defence_latest.csv",
    },
    # "Czech 1. liga": {
    #     "attack": f"{RAW}/NOMBRE-REPO/main/data/.../fotmob_attack_latest.csv",
    #     "defence": f"{RAW}/NOMBRE-REPO/main/data/.../fotmob_defence_latest.csv",
    # },
}

# Para probar en local con los repos clonados: DATA_LOCAL=/ruta/a/carpeta/con/repos
LOCAL = os.environ.get("DATA_LOCAL")

GROUPS = {"DEF": "Defender", "MED": "Midfielder", "DEL": "Forward"}

# key, etiqueta, categoría, columna origen, tipo
#   "tot"  -> total de temporada, se pasa a p90 con los minutos
#   "p90"  -> FotMob ya lo da por 90
#   "pct"  -> porcentaje (no se rellena con 0)
METRICS = [
    ("goals", "Goals", "Attacking", "goals", "tot"),
    ("xg", "xG", "Attacking", "expected_goals", "tot"),
    ("shots", "Shots", "Attacking", "total_scoring_att", "p90"),
    ("sot", "Shots on target", "Attacking", "ontarget_scoring_att", "p90"),
    ("box", "Touches in box", "Attacking", "touches_in_opp_box", "p90"),
    ("assists", "Assists", "Creating", "goal_assist", "tot"),
    ("xa", "xA", "Creating", "expected_assists", "tot"),
    ("chances", "Chances created", "Creating", "total_att_assist", "tot"),
    ("bigch", "Big chances created", "Creating", "big_chance_created", "tot"),
    ("passes", "Accurate passes", "On the ball", "accurate_pass", "p90"),
    ("passpct", "Pass accuracy %", "On the ball", "accurate_pass_sub", "pct"),
    ("long", "Accurate long balls", "On the ball", "accurate_long_balls", "p90"),
    ("drib", "Successful dribbles", "On the ball", "won_contest", "p90"),
    ("tackles", "Tackles", "Defending", "total_tackle", "p90"),
    ("inter", "Interceptions", "Defending", "interception", "p90"),
    ("recov", "Recoveries", "Defending", "ball_recovery", "p90"),
    ("clear", "Clearances", "Defending", "effective_clearance", "p90"),
    ("blocks", "Blocks", "Defending", "outfielder_block", "p90"),
    ("poss3", "Poss. won final 3rd", "Defending", "poss_won_att_3rd", "p90"),
]
LABEL = {m[0]: m[1] for m in METRICS}
CAT = {m[0]: m[2] for m in METRICS}
CATS = ["Attacking", "Creating", "On the ball", "Defending"]
ID_COLS = ["player_id", "player", "team_id", "team", "minutes", "matches", "position", "grupo"]


# ----------------------------------------------------------------------------
# Datos
# ----------------------------------------------------------------------------
def _src(url):
    if LOCAL and url:
        return os.path.join(LOCAL, url.replace(RAW + "/", "").replace("/main/", "/"))
    return url


@st.cache_data(ttl=6 * 3600, show_spinner="Cargando datos de FotMob…")
def load_all():
    frames = []
    for league, urls in LEAGUES.items():
        att = pd.read_csv(_src(urls["attack"]))
        dfn = pd.read_csv(_src(urls["defence"]))
        dcols = [c for c in dfn.columns if c not in ID_COLS + ["fecha"]]
        df = att.merge(dfn[["player_id"] + dcols], on="player_id", how="outer")
        # jugadores que solo salen en defensa
        miss = df["player"].isna()
        if miss.any():
            base = dfn.set_index("player_id")[ID_COLS[1:]]
            for c in ID_COLS[1:]:
                df.loc[miss, c] = df.loc[miss, "player_id"].map(base[c])
        df["league"] = league
        df["updated"] = att["fecha"].max() if "fecha" in att else ""
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True)

    out = raw[ID_COLS + ["league", "updated"]].copy()
    out["rating"] = raw.get("rating")
    out["goals_tot"] = raw.get("goals", pd.Series(np.nan, index=raw.index)).fillna(0)
    out["assists_tot"] = raw.get("goal_assist", pd.Series(np.nan, index=raw.index)).fillna(0)
    mins = raw["minutes"].clip(lower=1)
    for key, _, _, col, kind in METRICS:
        s = raw[col] if col in raw else pd.Series(np.nan, index=raw.index)
        if kind != "pct":
            # NaN = FotMob no lo lista (0 o fuera del ranking) -> 0, pero solo
            # en ligas donde la métrica existe
            has = s.notna().groupby(raw["league"]).transform("any")
            s = s.where(~has | s.notna(), 0)
        if kind == "tot":
            s = s / mins * 90
        out[key] = s
    out = out[out["grupo"].isin(GROUPS)]
    out["minutes"] = out["minutes"].astype(int)
    return out


def available(df):
    """Métricas con datos en todas las ligas de df."""
    return [m[0] for m in METRICS if df.groupby("league")[m[0]].apply(lambda s: s.notna().any()).all()]


def percentiles(df):
    """Percentil de cada métrica dentro de su liga y grupo."""
    keys = [m[0] for m in METRICS]
    return df.groupby(["league", "grupo"])[keys].rank(pct=True, method="average") * 100


# ----------------------------------------------------------------------------
# Imágenes FotMob
# ----------------------------------------------------------------------------
@st.cache_data(ttl=7 * 24 * 3600, show_spinner=False)
def crest(team_id):
    try:
        url = f"https://images.fotmob.com/image_resources/logo/teamlogo/{int(team_id)}.png"
        r = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        return Image.open(io.BytesIO(r.content)).convert("RGBA")
    except Exception:
        return None


def crest_url(team_id):
    return f"https://images.fotmob.com/image_resources/logo/teamlogo/{int(team_id)}_small.png"


# ----------------------------------------------------------------------------
# Informe (estilo Urbanski)
# ----------------------------------------------------------------------------
def fmt(k, v):
    if pd.isna(v):
        return "–"
    return f"{v:.0f}%" if k == "passpct" else f"{v:.2f}"


def report_png(p, pct_row, metrics, similar, c1, c2, headline, handle, minmin):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig = plt.figure(figsize=(10, 12.6), dpi=150, facecolor="white")

    # franja superior
    fig.add_artist(Rectangle((0, 0.992), 1, 0.008, transform=fig.transFigure, color=c1))
    fig.add_artist(Rectangle((0, 0.986), 1, 0.006, transform=fig.transFigure, color=c2))

    # cabecera
    img = crest(p["team_id"])
    if img is not None:
        ax = fig.add_axes([0.045, 0.885, 0.085, 0.085])
        ax.imshow(img)
        ax.axis("off")
    x0 = 0.15
    fig.text(x0, 0.945, p["player"], fontsize=24, fontweight="bold", color="#111")
    fig.text(x0, 0.913, f"{p['team']}  |  {GROUPS[p['grupo']]}  |  {p['league']}",
             fontsize=12, color="#555")

    figs = [("Minutes", f"{p['minutes']:,}"), ("Matches", f"{int(p['matches'])}"),
            ("Goals", f"{int(p['goals_tot'])}"), ("Assists", f"{int(p['assists_tot'])}"),
            ("Rating", "–" if pd.isna(p["rating"]) else f"{p['rating']:.2f}")]
    for i, (k, v) in enumerate(figs):
        xx = 0.06 + i * 0.185
        fig.text(xx, 0.848, v, fontsize=18, fontweight="bold", color=c1)
        fig.text(xx, 0.832, k.upper(), fontsize=8.5, color="#777")

    fig.text(0.06, 0.795, headline, fontsize=13, style="italic", color="#222")

    # barras de percentil 2x2
    pos = {"Attacking": (0.06, 0.53), "Creating": (0.54, 0.53),
           "On the ball": (0.06, 0.255), "Defending": (0.54, 0.255)}
    cnt = {c: sum(CAT[k] == c for k in metrics) for c in CATS}
    rows = {"Attacking": max(cnt["Attacking"], cnt["Creating"]), "Creating": max(cnt["Attacking"], cnt["Creating"]),
            "On the ball": max(cnt["On the ball"], cnt["Defending"]), "Defending": max(cnt["On the ball"], cnt["Defending"])}
    for cat in CATS:
        keys = [k for k in metrics if CAT[k] == cat]
        n = max(rows[cat], 3)
        x, y = pos[cat]
        ax = fig.add_axes([x + 0.15, y, 0.24, 0.215])
        fig.text(x, y + 0.235, cat.upper(), fontsize=11, fontweight="bold", color="#111")
        if not keys:
            ax.axis("off")
            continue
        keys = keys[::-1]
        vals = [pct_row[k] for k in keys]
        ypos = np.arange(len(keys)) + (n - len(keys))  # mismas barras en todos los paneles
        cols = [c2 if v >= 90 else c1 for v in vals]
        ax.barh(ypos, [100] * len(keys), color="#F0F0F0", height=0.62 * n / 6 + 0.1, zorder=1)
        ax.barh(ypos, vals, color=cols, height=0.62 * n / 6 + 0.1, zorder=2)
        for yy, k, v in zip(ypos, keys, vals):
            ax.text(-3, yy, LABEL[k], ha="right", va="center", fontsize=9.5, color="#222")
            ax.text(min(v, 100) + 2, yy, f"{v:.0f}", va="center", fontsize=9,
                    fontweight="bold", color="#111")
            ax.text(122, yy, fmt(k, p[k]), va="center", ha="right", fontsize=8.5, color="#777")
        ax.set_xlim(0, 100)
        ax.set_ylim(-0.6, n - 0.4)
        ax.set_yticks([])
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.tick_params(axis="x", labelsize=7.5, colors="#888", length=2)
        ax.grid(axis="x", linestyle=":", color="#BBB", zorder=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#999")
        ax.text(122, n - 0.4, "p90", ha="right", va="bottom",
                fontsize=7.5, color="#999")

    # perfiles similares
    fig.text(0.06, 0.205, "SIMILAR PROFILES", fontsize=11, fontweight="bold", color="#111")
    fig.text(0.255, 0.205, f"{GROUPS[p['grupo']].lower()}s, ≥{minmin} min", fontsize=9, color="#777")
    for i, (_, r) in enumerate(similar.head(5).iterrows()):
        yy = 0.172 - i * 0.026
        im = crest(r["team_id"])
        if im is not None:
            a = fig.add_axes([0.06, yy - 0.009, 0.022, 0.022])
            a.imshow(im)
            a.axis("off")
        fig.text(0.09, yy, r["player"], fontsize=10, fontweight="bold", va="center", color="#111")
        fig.text(0.30, yy, f"{r['team']} · {r['league']}", fontsize=9, va="center", color="#666")
        fig.add_artist(Rectangle((0.62, yy - 0.006), 0.28, 0.012, transform=fig.transFigure, color="#F0F0F0"))
        fig.add_artist(Rectangle((0.62, yy - 0.006), 0.28 * r["sim"] / 100, 0.012,
                                 transform=fig.transFigure, color=c1))
        fig.text(0.91, yy, f"{r['sim']:.0f}%", fontsize=9, va="center", color="#111")

    # pie
    fig.add_artist(plt.Line2D([0.06, 0.94], [0.035, 0.035], transform=fig.transFigure, color="#DDD", lw=0.8))
    fig.text(0.06, 0.018, f"Data: FotMob ({p['updated']}) · Percentiles vs {GROUPS[p['grupo']].lower()}s in "
             f"{p['league']} (≥{minmin} min) · Made with Python & matplotlib",
             fontsize=7.5, color="#888")
    fig.text(0.94, 0.018, handle, fontsize=8.5, color="#555", ha="right", fontweight="bold")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def auto_headline(p, pct_row, metrics):
    top = sorted(((pct_row[k], k) for k in metrics if pd.notna(pct_row[k])), reverse=True)[:2]
    if not top:
        return ""
    names = " and ".join(LABEL[k] if LABEL[k].startswith("x") else LABEL[k].lower() for _, k in top)
    return f"Top {max(1, 100 - int(top[-1][0]))}% for {names} among {GROUPS[p['grupo']].lower()}s in {p['league']}."


# ----------------------------------------------------------------------------
# App
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Scouting", page_icon="⚽", layout="wide")
st.markdown("<style>.block-container{padding-top:2rem;max-width:1200px}</style>", unsafe_allow_html=True)

data = load_all()

with st.sidebar:
    st.header("Filtros")
    leagues = st.multiselect("Ligas", list(LEAGUES), default=list(LEAGUES))
    glabel = st.radio("Posición", list(GROUPS.values()), horizontal=True)
    group = {v: k for k, v in GROUPS.items()}[glabel]
    minmin = st.slider("Minutos mínimos", 0, int(data["minutes"].max()), 450, step=45)
    st.divider()
    st.caption("Informe")
    c1 = st.color_picker("Color principal", "#0B3D91")
    c2 = st.color_picker("Color top 10%", "#D0202E")
    handle = st.text_input("Handle", "@handle")
    if leagues:
        upd = data[data["league"].isin(leagues)].groupby("league")["updated"].first()
        st.caption("Actualizado: " + " · ".join(f"{k} {v}" for k, v in upd.items()))

if not leagues:
    st.info("Elige al menos una liga.")
    st.stop()

pool = data[(data["league"].isin(leagues)) & (data["grupo"] == group) & (data["minutes"] >= minmin)].copy()
if pool.empty:
    st.warning("No hay jugadores con esos filtros.")
    st.stop()
pct = percentiles(pool)
mets = available(pool)

tab1, tab2, tab3 = st.tabs(["Jugador", "Ranking", "Scatter"])

# --- Jugador -----------------------------------------------------------------
with tab1:
    pool = pool.sort_values(["league", "team", "player"])
    names = {f"{r.player} — {r.team} ({r.league})": i for i, r in pool.iterrows()}
    sel = names[st.selectbox("Jugador", list(names))]
    p = pool.loc[sel]
    own = [k for k in [m[0] for m in METRICS] if pool.loc[pool["league"] == p["league"], k].notna().any()]

    cA, cB = st.columns([1, 1])
    sim_scope = cA.radio("Similares en", ["Las ligas elegidas", "Su liga"], horizontal=True)
    sp = pool if sim_scope == "Las ligas elegidas" else pool[pool["league"] == p["league"]]
    sm = available(sp)
    diff = (pct.loc[sp.index, sm] - pct.loc[sel, sm]).abs().mean(axis=1)
    similar = sp.assign(sim=100 - diff).drop(index=sel).sort_values("sim", ascending=False)

    headline = cB.text_input("Titular", auto_headline(p, pct.loc[sel], own))
    png = report_png(p, pct.loc[sel], own, similar, c1, c2, headline, handle, minmin)
    st.image(png, width="stretch")
    st.download_button("Descargar PNG", png, file_name=f"{p['player'].replace(' ', '_')}_report.png",
                       mime="image/png")

# --- Ranking -----------------------------------------------------------------
with tab2:
    c1_, c2_, c3_ = st.columns([2, 2, 3])
    metric = c1_.selectbox("Ordenar por", mets, format_func=LABEL.get)
    teams = c2_.multiselect("Equipo", sorted(pool["team"].dropna().unique()))
    show = c3_.multiselect("Columnas extra", [m for m in mets if m != metric], format_func=LABEL.get)
    t = pool if not teams else pool[pool["team"].isin(teams)]
    tbl = t[["player", "team", "league", "minutes", metric] + show].copy()
    tbl.insert(5, "pct", pct.loc[t.index, metric].round(0))
    tbl = tbl.sort_values(metric, ascending=False)
    cfg = {"player": "Jugador", "team": "Equipo", "league": "Liga", "minutes": "Min",
           metric: st.column_config.NumberColumn(LABEL[metric] + " p90", format="%.2f"),
           "pct": st.column_config.ProgressColumn("Percentil", min_value=0, max_value=100, format="%d")}
    cfg.update({m: st.column_config.NumberColumn(LABEL[m], format="%.2f") for m in show})
    st.dataframe(tbl, column_config=cfg, hide_index=True, width="stretch", height=600)
    st.download_button("Descargar CSV", tbl.to_csv(index=False).encode(), "ranking.csv", "text/csv")

# --- Scatter -----------------------------------------------------------------
with tab3:
    s1, s2, s3 = st.columns(3)
    xm = s1.selectbox("Eje X", mets, index=mets.index("xa") if "xa" in mets else 0, format_func=LABEL.get)
    ym = s2.selectbox("Eje Y", mets, index=mets.index("xg") if "xg" in mets else 1, format_func=LABEL.get)
    hl = s3.multiselect("Destacar", sorted(pool["player"].unique()))
    d = pool[["player", "team", "league", "minutes", xm, ym]].dropna().copy()
    d["hl"] = d["player"].isin(hl)
    base = alt.Chart(d)
    pts = base.mark_circle(size=60, opacity=0.75).encode(
        x=alt.X(xm, title=LABEL[xm] + " p90"),
        y=alt.Y(ym, title=LABEL[ym] + " p90"),
        color=alt.condition("datum.hl", alt.value(c2), alt.value(c1)),
        tooltip=["player", "team", "league", "minutes",
                 alt.Tooltip(xm, format=".2f", title=LABEL[xm]),
                 alt.Tooltip(ym, format=".2f", title=LABEL[ym])])
    rx = alt.Chart(pd.DataFrame({"v": [d[xm].median()]})).mark_rule(strokeDash=[3, 3], color="#999").encode(x="v")
    ry = alt.Chart(pd.DataFrame({"v": [d[ym].median()]})).mark_rule(strokeDash=[3, 3], color="#999").encode(y="v")
    lbl = base.transform_filter("datum.hl").mark_text(align="left", dx=7, fontSize=11).encode(
        x=xm, y=ym, text="player")
    st.altair_chart((pts + rx + ry + lbl).properties(height=560), width="stretch")
    st.caption("Líneas punteadas = mediana del grupo filtrado.")
