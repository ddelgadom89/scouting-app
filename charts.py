"""Gráficos en matplotlib: informe de jugador, ranking de rol y cuadrante."""
import io
import textwrap
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.offsetbox import AnnotationBbox, OffsetImage  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle, Wedge  # noqa: E402

import data as D  # noqa: E402

_FONT = os.path.join(os.path.dirname(__file__), "fonts", "BebasNeue-Regular.ttf")
if os.path.exists(_FONT):
    font_manager.fontManager.addfont(_FONT)
    TITLE_FONT = font_manager.FontProperties(fname=_FONT).get_name()
else:
    TITLE_FONT = "DejaVu Sans"

# modo de datos: FotMob (por defecto) o CSV externo (percentiles, sin minutos ni valores p90)
MODE = dict(csv=False, source="FotMob", score="Z-Rating", pillars=None, max_per_pillar=None)


def set_csv_mode(source, pillars_fn, max_per_pillar=6):
    MODE.update(csv=True, source=source, score="Score", pillars=pillars_fn, max_per_pillar=max_per_pillar)


def _pillars(pool):
    return MODE["pillars"](pool) if MODE["pillars"] else D.pillars_for(pool)


def _is_pctkey(k):
    return str(k).startswith("wy_")


ROLE_NOUN = {"W": "winger", "ST": "striker", "CAM": "midfielder", "DM": "No. 6", "FB": "full-back",
             "CB": "centre-back", "GK": "goalkeeper"}
ORD = lambda n: f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"  # noqa: E731


def _png(fig, bg):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=bg, dpi=150)
    plt.close(fig)
    return buf.getvalue()


def _img(fig, img, x, y, w_in, h_in, W, H):
    """Imagen centrada en (x, y) en fracción de figura, tamaño en pulgadas."""
    if img is None:
        return
    ax = fig.add_axes([x - w_in / W / 2, y - h_in / H / 2, w_in / W, h_in / H])
    ax.set_zorder(5)
    ax.imshow(img)
    ax.set_aspect("equal", anchor="C")
    ax.axis("off")


def fmt_val(k, v):
    if pd.isna(v):
        return "–"
    if k in D.PCT_KEYS:
        return f"{v:.0f}%"
    return f"{v:.2f}"


# ============================================================================
# 1. Informe de jugador (blanco, estilo Urbanski)
# ============================================================================
def report(p, an, pool_df, sims, n_sim_keys, sim_scope, pool, minmin, c1, c2, headline, handle, crest,
           w_profile=0.7, padj=False):
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    uid = p.name
    pil_def = _pillars(pool)
    groups = [(name, [k for k in ks if k in an["keys"]][: MODE["max_per_pillar"] or 99]) for name, ks in pil_def.items()]
    groups = [(n, ks) for n, ks in groups if ks]
    zr = an["zr"].sort_values(ascending=False)
    SC = MODE["score"]
    rank = int((zr > zr[uid]).sum()) + 1
    top = list(zr.index[:10])
    extra = uid not in top
    n_pool = len(pool_df)

    W = 8.8
    bars_h = 0.4 + sum(0.38 + 0.27 * len(ks) for _, ks in groups) + 0.95
    rank_h = 1.97 + 0.37 * len(top) + (0.5 if extra else 0)
    sim_h = (1.75 + 0.72 * len(sims)) if len(sims) else 0
    H = 3.0 + bars_h + rank_h + sim_h + 0.85
    PAPER = "#FAFAF7"
    fig = plt.figure(figsize=(W, H), facecolor=PAPER)
    Y = lambda y: 1 - y / H  # noqa: E731
    INK, GREY, LIGHT, TRACK = "#14161A", "#5C5F66", "#8E9197", "#CFCFC7"
    ov = fig.add_axes([0, 0, 1, 1], facecolor="none")  # capa para los puntos
    ov.set_xlim(0, 1)
    ov.set_ylim(0, 1)
    ov.axis("off")
    ov.set_zorder(4)

    def hline(y, x0=0.07, x1=0.93, c="#DCDCD5", lw=0.8):
        fig.add_artist(plt.Line2D([x0, x1], [Y(y), Y(y)], color=c, lw=lw))

    def lolli(xa, xb, y, frac, col, lw=2.4, s=34):
        fig.add_artist(plt.Line2D([xa, xb], [Y(y), Y(y)], color=TRACK, lw=0.8, zorder=1))
        xe = xa + (xb - xa) * max(0.0, min(1.0, frac))
        fig.add_artist(plt.Line2D([xa, xe], [Y(y), Y(y)], color=col, lw=lw, zorder=2, solid_capstyle="butt"))
        ov.scatter([xe], [Y(y)], s=s, color=col, edgecolor=PAPER, lw=1.2, zorder=5)

    # franja superior fina con los colores del club
    fig.add_artist(Rectangle((0, Y(0.05)), 0.5, 0.05 / H, color=c1))
    fig.add_artist(Rectangle((0.5, Y(0.05)), 0.5, 0.05 / H, color=c2))
    if MODE["csv"]:  # en modo CSV la muestra puede mezclar ligas
        lg, seas = MODE.get("scope") or p["league"], MODE.get("season", p["season"])
    else:
        lg, seas = p["league"], p["season"]
    seas = "" if not seas or str(seas) in str(lg) else seas
    fig.text(0.07, Y(0.42), f"SCOUTING REPORT · {lg} {seas}".upper().strip(), fontsize=7.5,
             fontweight="bold", color=GREY)
    fig.text(0.93, Y(0.42), handle.upper(), fontsize=7.5, fontweight="bold", color=GREY, ha="right")
    hline(0.52, c=INK, lw=0.9)

    # cabecera
    _img(fig, crest(p["team_id"]), 0.112, Y(1.28), 0.9, 0.9, W, H)
    x0 = 0.18
    nm_fs = 40 if len(p["player"]) <= 20 else 32
    fig.text(x0, Y(1.12), p["player"].upper(), fontsize=nm_fs, fontfamily=TITLE_FONT, color=INK)
    sub = f"{p['team']}  ·  {D.ROLE_LABEL[p['role']]}"
    fig.add_artist(plt.Line2D([x0, x0 + 0.03], [Y(1.36), Y(1.36)], color=c2, lw=2))
    fig.text(x0 + 0.04, Y(1.36), sub.upper(), fontsize=9, fontweight="bold", color=c1, va="center")
    info = []
    if pd.notna(p.get("pos_share")) and pool != "GK":
        info.append(f"{D.ROLE_LABEL[p['role']]} in {p['pos_share']:.0%} of his league minutes")
    if p.get("formation") and pd.notna(p.get("formation_n")):
        n = int(p["formation_n"])
        info.append(f"{p['team']} line up {p['formation']} ({round(p['formation_share'] * n)} of {n} games)")
    if info:
        fig.text(x0, Y(1.58), "  ·  ".join(info), fontsize=8.5, color=LIGHT)
    age = [] if pd.isna(p.get("age")) else [("Age", f"{int(p['age'])}")]
    if MODE["csv"]:
        figs = age + [("Score", f"{zr[uid]:.0f}"), ("Rank", f"{rank}/{len(zr)}")] + \
            [(D.PILLAR_SHORT.get(c_, c_[:4]), f"{an['pillars'].loc[uid, c_]:.0f}") for c_ in an["pillars"].columns]
    elif pool == "GK":
        figs = age + [("Minutes", f"{p['minutes']:,}"), ("Games", f"{p['matches']}"),
                ("Clean sheets", f"{int(p['cs_tot'])}"),
                ("Save %", fmt_val("savepct", p.get("savepct"))),
                ("Goals prev.", "–" if pd.isna(p.get("gp_tot")) else f"{p['gp_tot']:+.1f}"),
                ("Z-Rating", f"{zr[uid]:.1f}")]
        figs = [f for f in figs if f[1] != "–"]
    else:
        figs = age + [("Minutes", f"{p['minutes']:,}"), ("Games", f"{p['matches']}"),
                      ("Goals", f"{int(p['goals_tot'])}"), ("Assists", f"{int(p['assists_tot'])}")]
        if pd.notna(p.get("xg_tot")):
            figs.append(("xG", f"{p['xg_tot']:.1f}"))
        if pd.notna(p.get("xa_tot")):
            figs.append(("xA", f"{p['xa_tot']:.1f}"))
        figs.append(("Z-Rating", f"{zr[uid]:.1f}"))
    hline(1.74)
    hline(2.42)
    cw = 0.86 / max(len(figs), 1)
    for i, (k, v) in enumerate(figs):
        xx = 0.07 + i * cw
        fig.add_artist(plt.Line2D([xx, xx], [Y(1.74), Y(2.42)], color="#DCDCD5", lw=0.8))
        fig.text(xx + 0.012, Y(2.13), v, fontsize=21 if len(figs) <= 8 else 18, fontfamily=TITLE_FONT, color=c1)
        fig.text(xx + 0.012, Y(2.31), k.upper(), fontsize=6.3, fontweight="bold", color=GREY)

    # titular
    for i, line in enumerate(headline.split("\n")[:2]):
        fig.text(0.07, Y(2.76 + i * 0.27), line, fontsize=12, color=INK)

    # barras
    y = 3.0 + 0.4
    bx0, bx1 = 0.36, 0.86
    if not MODE["csv"]:
        fig.text(0.345, Y(y - 0.12), "per 90", fontsize=8, color=GREY, ha="right")
    fig.text(0.868, Y(y - 0.12), "percentile", fontsize=8, color=GREY)
    bars_top = y
    for name, ks in groups:
        y += 0.36
        fig.text(0.07, Y(y - 0.03), name.upper(), fontsize=8.5, fontweight="bold", color=INK)
        hline(y + 0.04, 0.07, 0.93, INK, 0.8)
        fig.text(0.868, Y(y - 0.03), "PILLAR", fontsize=6.5, fontweight="bold", color=GREY)
        pv = an["pillars"].loc[uid, name]
        fig.text(0.93, Y(y - 0.03), f"{pv:.0f}", fontsize=15, fontfamily=TITLE_FONT, color=c1, ha="right")
        y += 0.02
        for k in ks:
            y += 0.27
            v = an["pct"].loc[uid, k]
            v = 0 if pd.isna(v) else v
            lab_ = D.LABEL[k] if len(D.LABEL[k]) <= 30 else D.LABEL[k][:29] + "…"
            fig.text(0.295, Y(y), lab_, fontsize=10.5 if len(lab_) <= 24 else 9, color=INK, ha="right", va="center")
            if not MODE["csv"]:
                fig.text(0.345, Y(y), fmt_val(k, p[k]), fontsize=8.5, color=GREY, ha="right", va="center")
            col = c2 if v >= 90 else c1
            lolli(bx0, bx1, y, v / 100, col)
            fig.text(0.868, Y(y), f"P{v:.0f}", fontsize=10, fontweight="bold",
                     color=c2 if v >= 90 else INK, va="center")
            hline(y + 0.135, 0.07, 0.93, "#ECECE6", 0.6)
    y += 0.2
    xm = (bx0 + bx1) / 2
    fig.add_artist(plt.Line2D([xm, xm], [Y(y), Y(bars_top)], color="#B5B7BB", lw=0.6, ls=(0, (1, 3)), zorder=0))
    for t in (0, 50, 100):
        xx = bx0 + (bx1 - bx0) * t / 100
        fig.text(xx, Y(y + 0.15), str(t), fontsize=8, color=GREY, ha="center")
    cap = (f"Percentile vs {n_pool} {D.POOL_SHORT[pool]} in the CSV ({lg}). Accent = top 10%." if MODE["csv"]
           else f"Percentile vs {n_pool} {D.POOL_SHORT[pool]} in the {p['league']} (min. {minmin} mins). "
                f"Accent = top 10%.")
    fig.text(0.935, Y(y + 0.47), cap, fontsize=8.5, color=GREY, ha="right")
    y += 0.75

    # ranking Z-Rating
    y += 0.3
    hline(y)
    y += 0.55
    fig.text(0.07, Y(y), f"{SC} ranking · {lg}".upper(), fontsize=22 if len(lg) <= 32 else 18, fontfamily=TITLE_FONT,
             color=INK)
    y += 0.3
    fig.text(0.07, Y(y), (f"{D.POOL_LABEL[pool]} in the CSV. Score = mean percentile by pillar, weighted by position."
                          if MODE["csv"] else f"{D.POOL_LABEL[pool]}, min. {minmin} mins. 50 = position average."),
             fontsize=9, color=GREY)
    y += 0.45
    pcols = list(an["pillars"].columns)
    pxs = [0.555 + i * 0.06 for i in range(len(pcols))]
    for xx, c in zip(pxs, pcols):
        fig.text(xx, Y(y), D.PILLAR_SHORT[c], fontsize=7.5, fontweight="bold", color=GREY, ha="center")
    zx = 0.555 + len(pcols) * 0.06 + 0.005
    fig.text(zx, Y(y), SC.upper(), fontsize=7.5, fontweight="bold", color=GREY)
    y += 0.12
    zmax = zr.iloc[0]

    def row(u, r, y):
        me = u == uid
        hline(y + 0.185, 0.07, 0.93, "#ECECE6", 0.6)
        if me:
            fig.add_artist(Rectangle((0.06, Y(y) - 0.17 / H), 0.004, 0.34 / H, color=c2, zorder=1))
        q = pool_df.loc[u]
        fig.text(0.07, Y(y), str(r), fontsize=11, fontweight="bold", color=c1 if me else GREY, va="center")
        _img(fig, crest(q["team_id"]), 0.118, Y(y), 0.26, 0.26, W, H)
        fig.text(0.145, Y(y), q["player"], fontsize=11, color=INK, va="center",
                 fontweight="bold" if me else "normal")
        fig.text(0.37, Y(y), q["team"], fontsize=9.5, color=GREY, va="center")
        for xx, c in zip(pxs, pcols):
            v = an["pillars"].loc[u, c]
            fig.text(xx, Y(y), f"{v:.0f}", fontsize=10, ha="center", va="center",
                     color=c2 if v >= 65 else (INK if v >= 50 else GREY))
        z = zr[u]
        frac = max(0.05, (z - 30) / max(1, zmax - 30))
        lolli(zx, zx + 0.075, y, frac, c1 if me else "#9A9DA3", lw=2 if me else 1.4, s=22 if me else 12)
        fig.text(zx + 0.085, Y(y), f"{z:.1f}", fontsize=10, fontweight="bold", color=INK, va="center")

    for i, u in enumerate(top, 1):
        y += 0.37
        row(u, i, y)
    if extra:
        y += 0.22
        fig.text(0.5, Y(y), "···", fontsize=10, color=LIGHT, ha="center", va="center")
        y += 0.28
        row(uid, rank, y)
    y += 0.25

    # similares
    if len(sims):
        y += 0.3
        hline(y)
        y += 0.55
        fig.text(0.07, Y(y), f"Most similar profiles · {sim_scope}".upper(), fontsize=22, fontfamily=TITLE_FONT,
                 color=INK)
        y += 0.3
        how = ("Pillar-balanced cosine similarity" if w_profile >= 1 else
               f"{w_profile:.0%} profile (pillar-balanced cosine) + {1 - w_profile:.0%} level "
               + ("(overall score)" if MODE["csv"] else "(league-adjusted)"))
        fig.text(0.07, Y(y), f"Same position{'' if MODE['csv'] else f', min. {minmin} mins'}. {how},", fontsize=9,
                 color=GREY)
        y += 0.25
        fig.text(0.07, Y(y), f"{n_sim_keys} metrics " + ("(percentiles from the CSV)." if MODE["csv"]
                                                         else "standardised within each league."), fontsize=9, color=GREY)
        y += 0.02
        for _, r in sims.iterrows():
            y += 0.72
            _img(fig, crest(r["team_id"]), 0.095, Y(y - 0.05), 0.42, 0.42, W, H)
            agetxt = "" if pd.isna(r.get("age")) else f" · {int(r['age'])}"
            fig.text(0.14, Y(y - 0.17), r["player"], fontsize=13, fontweight="bold", color=INK)
            fig.text(0.14, Y(y + 0.05), f"{r['team']}, {r['league']}{agetxt}", fontsize=9.5, color=GREY)
            expl = []
            if r.get("shared"):
                expl.append(f"Shared: {r['shared']}")
            if r.get("differs"):
                expl.append(f"Differs: {r['differs']}")
            fig.text(0.14, Y(y + 0.26), "  ·  ".join(expl), fontsize=7.8, color=LIGHT, style="italic")
            lolli(0.53, 0.86, y - 0.13, r["sim"] / 100, c1)
            fig.text(0.93, Y(y - 0.13), f"{r['sim']:.0f}", fontsize=17, fontfamily=TITLE_FONT, color=INK,
                     va="center", ha="right")
            hline(y + 0.38, 0.07, 0.93, "#ECECE6", 0.6)
            if w_profile < 1:
                gap = "higher" if r["level_gap"] > 0.25 else "lower" if r["level_gap"] < -0.25 else "similar"
                fig.text(0.53, Y(y + 0.07), f"Profile {r['profile']:.0f}  ·  Level {r['level']:.0f} ({gap})",
                         fontsize=7.8, color=GREY)
        y += 0.15

    # pie
    hline(H - 0.62, c=INK, lw=0.9)
    adjtxt = " Defensive actions possession-adjusted." if padj and pool != "GK" else ""
    foot1 = (f"Data: {MODE['source']}. Percentiles from the CSV. Made with Python & matplotlib." if MODE["csv"] else
             f"Data: FotMob, {p['updated']}. Per 90 unless stated.{adjtxt} Made with Python & matplotlib.")
    fig.text(0.07, Y(H - 0.38), foot1,
             fontsize=7.5, color=GREY)
    foot2 = ("Score: mean of percentiles by pillar, weighted by position (0–100)." if MODE["csv"] else
             f"Z-Rating: own z-score/pillar model vs {p['league']} players in the same position, 50 = average.")
    fig.text(0.07, Y(H - 0.2), foot2, fontsize=7.5, color=GREY)
    fig.text(0.93, Y(H - 0.3), handle, fontsize=10, fontweight="bold", color=INK, ha="right")
    return _png(fig, PAPER)


def auto_headline(p, an, pool):
    uid = p.name
    zr = an["zr"].sort_values(ascending=False)
    rank = int((zr > zr[uid]).sum()) + 1
    pil = an["pillars"].loc[uid]
    best = pil.idxmax()
    l1 = (f"Z-Rating {zr[uid]:.1f}: {ORD(rank)} of {len(zr)} {D.POOL_SHORT[pool]} in the {p['league']}.")
    if pool == "GK":
        l2 = f"Strongest pillar: {best.lower()} ({pil[best]:.0f}). {int(p['cs_tot'])} clean sheets in {p['matches']} games."
    else:
        ga = int(p["goals_tot"] + p["assists_tot"])
        l2 = f"Strongest pillar: {best.lower()} ({pil[best]:.0f}). {ga} goal contributions in {p['matches']} games."
    return l1 + "\n" + l2


# ============================================================================
# Estilo oscuro (ranking de rol y cuadrante)
# ============================================================================
BG, PANEL, TEAL, TXT, MUTED = "#0D1424", "#161F33", "#2EE6B0", "#F2F4F8", "#8D97AB"


def _insights_box(fig, x0, x1, ytop, lines, Y, H):
    h = 0.42 + 0.24 * len(lines)
    fig.add_artist(FancyBboxPatch((x0, Y(ytop + h)), x1 - x0, h / H, boxstyle="round,pad=0,rounding_size=0.006",
                                  fc=PANEL, ec="#26304A", lw=0.8))
    fig.add_artist(Rectangle((x0, Y(ytop + h)), 0.005, h / H, color=TEAL))
    fig.text(x0 + 0.02, Y(ytop + 0.24), "KEY INSIGHTS", fontsize=8, fontweight="bold", color=TEAL)
    for i, l in enumerate(lines):
        fig.text(x0 + 0.02, Y(ytop + 0.5 + i * 0.24), "•  " + l, fontsize=9, color=TXT)
    return ytop + h


def _formula(meta):
    parts = []
    for name in (meta["x"], meta["y"]):
        w = meta["used"][name]
        tot = sum(w.values()) or 1
        parts.append(f"{name} = " + " · ".join(f"{D.LABEL[k]} {round(v / tot * 100)}%" for k, v in w.items()))
    return ".  ".join(parts) + "."


def role_insights_ranking(rs, df, meta, pool):
    X, Yn = meta["x"], meta["y"]
    r = rs.sort_values("Index", ascending=False)
    b = r.index[0]
    out = [f"{df.loc[b, 'player']} leads the {meta['title']} index: {r.loc[b, X]:.0f} in {X} "
           f"and {r.loc[b, Yn]:.0f} in {Yn}."]
    t = r.head(10)
    d = t[X] - t[Yn]
    a, c = d.idxmax(), d.idxmin()
    if d[a] >= 20:
        out.append(f"{df.loc[a, 'player']} is strong in {X} ({t.loc[a, X]:.0f}) but low in {Yn} ({t.loc[a, Yn]:.0f}).")
    if -d[c] >= 20:
        out.append(f"{df.loc[c, 'player']} stands out in {Yn} ({t.loc[c, Yn]:.0f}) but lacks {X} ({t.loc[c, X]:.0f}).")
    return out


# paleta clara (minimalista) para ranking de rol y cuadrante
LP, LINK, LGREY, LLINE, LHAIR, LACC = "#FAFAF7", "#14161A", "#5C5F66", "#DCDCD5", "#ECECE6", "#C8102E"


def _insights_light(fig, x0, x1, ytop, lines, Y, H):
    """Key insights como lista numerada con líneas finas (sin caja)."""
    fig.text(x0, Y(ytop), "KEY INSIGHTS", fontsize=7.5, fontweight="bold", color=LGREY)
    y = ytop + 0.12
    for i, l in enumerate(lines):
        wrapped = textwrap.wrap(l, 118)
        y += 0.3
        fig.text(x0, Y(y + 0.01), f"{i + 1:02d}", fontsize=15, fontfamily=TITLE_FONT, color=LACC)
        for j, ln in enumerate(wrapped):
            fig.text(x0 + 0.045, Y(y - 0.02 + 0.2 * j), ln, fontsize=9, color=LINK)
        y += 0.2 * (len(wrapped) - 1) + 0.1
        fig.add_artist(plt.Line2D([x0, x1], [Y(y), Y(y)], color=LHAIR, lw=0.7))
    return y


def role_ranking(rs, df, meta, pool, league, minmin, handle, crest, league_logo, n=10):
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    r = rs.sort_values("Index", ascending=False).head(n)
    X, Yn = meta["x"], meta["y"]
    lines = role_insights_ranking(rs, df, meta, pool)
    W = 9.2
    H = 2.95 + 0.42 * len(lines) + 0.75 + 0.6 * len(r) + 1.0
    fig = plt.figure(figsize=(W, H), facecolor=LP)
    Y = lambda y: 1 - y / H  # noqa: E731
    season = (MODE.get("season", "") if MODE["csv"] else
              (df["season"].dropna().iloc[0] if df["season"].notna().any() else ""))
    hl = lambda y, x0=0.05, x1=0.95, c=LLINE, lw=0.8: fig.add_artist(  # noqa: E731
        plt.Line2D([x0, x1], [Y(y), Y(y)], color=c, lw=lw))

    fig.text(0.05, Y(0.42), f"ROLE RANKING · {league} {season}".upper(), fontsize=7.5, fontweight="bold",
             color=LGREY)
    fig.text(0.95, Y(0.42), handle.upper(), fontsize=7.5, fontweight="bold", color=LGREY, ha="right")
    hl(0.52, c=LINK, lw=0.9)
    _img(fig, league_logo, 0.095, Y(1.12), 0.75, 0.75, W, H)
    fig.text(0.155, Y(1.25), meta["title"].upper(), fontsize=42, color=LINK, fontfamily=TITLE_FONT)
    fig.text(0.155, Y(1.55), f"{D.POOL_LABEL[pool]} · Index (0–100) = {X} + {Yn} · {MODE['source']} "
             f"percentiles", fontsize=9, color=LGREY)
    y = _insights_light(fig, 0.05, 0.95, 2.0, lines, Y, H)

    cols = {"A": 0.53, "B": 0.61, "k1": 0.70, "k2": 0.78, "min": 0.86, "idx": 0.935}
    y += 0.45
    for (a_, b_, lab) in [("A", "B", "ROLE SCORE (0–100)"), ("k1", "k2", "PERCENTILE RANK")]:
        xm = (cols[a_] + cols[b_]) / 2
        fig.text(xm, Y(y), lab, fontsize=6.5, fontweight="bold", color=LGREY, ha="center")
        hl(y + 0.08, cols[a_] - 0.035, cols[b_] + 0.035, LLINE)
    y += 0.35
    heads = {"A": X, "B": Yn, "k1": f"{D.LABEL.get(meta['k1'], '')}", "k2": f"{D.LABEL.get(meta['k2'], '')}",
             "min": "AGE" if MODE["csv"] else "MINS", "idx": "INDEX"}
    for k, t in heads.items():
        words = t.upper().split()
        if len(words) > 1 and k != "idx":
            t = " ".join(words[: len(words) // 2]) + "\n" + " ".join(words[len(words) // 2:])
        fig.text(cols[k], Y(y), t.upper(), fontsize=6.3, color=LGREY, ha="center", va="center", linespacing=1.2)
    y += 0.2
    hl(y, c=LINK, lw=0.9)

    for i, (u, q) in enumerate(r.iterrows(), 1):
        y += 0.3
        pl = df.loc[u]
        top1 = i == 1
        if top1:
            fig.add_artist(Rectangle((0.045, Y(y + 0.24)), 0.004, 0.48 / H, color=LACC))
        fig.text(0.078, Y(y), str(i), fontsize=21, color=LACC if top1 else "#9A9DA3",
                 fontfamily=TITLE_FONT, ha="center", va="center")
        _img(fig, crest(pl["team_id"]), 0.135, Y(y), 0.38, 0.38, W, H)
        fig.text(0.175, Y(y - 0.09), pl["player"], fontsize=11, fontweight="bold", color=LINK, va="center")
        agetxt = "" if pd.isna(pl.get("age")) else f" · {int(pl['age'])} y/o"
        fig.text(0.175, Y(y + 0.13), f"{pl['team']} · {D.ROLE_LABEL[pl['role']]}{agetxt}", fontsize=7.5,
                 color=LGREY, va="center")
        for k, v in (("A", q[X]), ("B", q[Yn]), ("k1", q["k1"]), ("k2", q["k2"])):
            v = 0 if pd.isna(v) else v
            fig.text(cols[k], Y(y), f"{v:.0f}", fontsize=11, fontweight="bold", ha="center", va="center",
                     color=LACC if v >= 85 else LINK)
        mval = ("–" if pd.isna(pl.get("age")) else f"{int(pl['age'])}") if MODE["csv"] else f"{int(pl['minutes']):,}"
        fig.text(cols["min"], Y(y), mval, fontsize=9.5, color=LGREY, ha="center", va="center")
        sz = 0.44
        ax = fig.add_axes([cols["idx"] - sz / W / 2, Y(y) - sz / H / 2, sz / W, sz / H])
        ax.set_zorder(5)
        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-1.2, 1.2)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.add_patch(Wedge((0, 0), 1, 0, 360, width=0.12, color="#E3E3DC"))
        ax.add_patch(Wedge((0, 0), 1, 90 - 3.6 * q["Index"], 90, width=0.12, color=LACC if top1 else LINK))
        ax.text(0, 0, f"{q['Index']:.0f}", ha="center", va="center", fontsize=13, fontfamily=TITLE_FONT, color=LINK)
        y += 0.3
        hl(y, c=LHAIR, lw=0.7)

    hl(H - 0.86, c=LINK, lw=0.9)
    for j, ln in enumerate(textwrap.wrap(_formula(meta), 175)[:2]):
        fig.text(0.05, Y(H - 0.66 + 0.16 * j), ln, fontsize=6.5, color=LGREY)
    smp = (f"Sample: {len(rs)} {D.POOL_SHORT[pool]} in the CSV ({league})." if MODE["csv"] else
           f"Sample: {len(rs)} {D.POOL_SHORT[pool]} with ≥{minmin} mins in the {league}.")
    fig.text(0.05, Y(H - 0.3), f"{smp} Scores rescaled 0–100 (best = 100). Accent = 85+. Data: {MODE['source']}.",
             fontsize=6.5, color=LGREY)
    fig.text(0.95, Y(H - 0.3), handle, fontsize=8, color=LINK, ha="right", fontweight="bold")
    return _png(fig, LP)


def role_insights_quadrant(r, df, meta, pool):
    X, Yn = meta["x"], meta["y"]
    both = r[(r[X] >= 50) & (r[Yn] >= 50)]
    names = ", ".join(df.loc[both.sort_values("Index", ascending=False).index[:4], "player"].map(
        lambda s: s.split()[-1]))
    out = [f"{len(both)} of {len(r)} {D.POOL_SHORT[pool]} do both" + (f": {names}." if len(both) else ".")]
    d = r[Yn] - r[X]
    a, c = d.idxmax(), d.idxmin()
    out.append(f"Biggest profile gaps: {df.loc[a, 'player'].split()[-1]} is all {Yn.lower()} "
               f"({r.loc[a, Yn]:.0f} vs {r.loc[a, X]:.0f}), {df.loc[c, 'player'].split()[-1]} all "
               f"{X.lower()} ({r.loc[c, X]:.0f} vs {r.loc[c, Yn]:.0f}).")
    rho = r[X].rank().corr(r[Yn].rank())
    spec = int(((r[X] >= 50) ^ (r[Yn] >= 50)).sum())
    link = "barely" if abs(rho) < 0.2 else "weakly" if abs(rho) < 0.4 else "moderately" if abs(rho) < 0.6 else "strongly"
    out.append(f"{X} and {Yn.lower()} are {link} linked (Spearman ρ = {rho:.2f}); "
               f"{spec} of {len(r)} are specialists in just one of them.")
    return out


def quadrant(rs, df, meta, pool, league, minmin, handle, crest, highlight=(), n=12):
    """Todos los jugadores de la muestra; nombre solo en los n mejores por índice y los destacados."""
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    X, Yn = meta["x"], meta["y"]
    r = rs.sort_values("Index", ascending=True)  # los mejores se dibujan encima
    gap = rs[Yn] - rs[X]
    labelled = set(rs.sort_values("Index", ascending=False).index[:n]) | set(highlight) | {gap.idxmax(), gap.idxmin()}
    lines = role_insights_quadrant(rs, df, meta, pool)
    W, H = 10, 11.2
    fig = plt.figure(figsize=(W, H), facecolor=LP)
    Y = lambda y: 1 - y / H  # noqa: E731
    season = (MODE.get("season", "") if MODE["csv"] else
              (df["season"].dropna().iloc[0] if df["season"].notna().any() else ""))
    fig.text(0.05, Y(0.42), f"{meta['title']} · {league} {season}".upper(), fontsize=7.5, fontweight="bold",
             color=LGREY)
    fig.text(0.95, Y(0.42), handle.upper(), fontsize=7.5, fontweight="bold", color=LGREY, ha="right")
    fig.add_artist(plt.Line2D([0.05, 0.95], [Y(0.52), Y(0.52)], color=LINK, lw=0.9))
    fig.text(0.05, Y(1.25), f"{X} vs {Yn}".upper(), fontsize=42, color=LINK, fontfamily=TITLE_FONT)
    fig.text(0.05, Y(1.55), f"{D.POOL_LABEL[pool]} · role scores 0–100 built from {MODE['source']} percentiles "
             + (f"among the {len(rs)} players in the CSV" if MODE["csv"] else
                f"among the {len(rs)} players with ≥{minmin} mins"), fontsize=9, color=LGREY)
    ytop = _insights_light(fig, 0.05, 0.95, 2.0, lines, Y, H) + 0.3

    ax = fig.add_axes([0.08, 0.075, 0.87, Y(ytop) - 0.075])
    ax.set_facecolor(LP)
    ax.set_xlim(-9, 109)
    ax.set_ylim(-9, 109)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.add_patch(Rectangle((50, 50), 59, 59, fc="#F1EFE8", ec="none", zorder=0))  # solo el cuadrante «ambos»
    quads = [(-7, 107, f"{Yn}, lacks {X}", "left", "top", LGREY),
             (107, 107, f"{X} + {Yn}", "right", "top", LACC),
             (-7, -7, "Low impact", "left", "bottom", LGREY),
             (107, -7, f"{X}, little {Yn.lower()}", "right", "bottom", LGREY)]
    for x, y, lab, ha, va, c in quads:
        ax.text(x, y, lab.upper(), ha=ha, va=va, fontsize=7.5, fontweight="bold", color=c, zorder=3)
    ax.axvline(50, color="#9A9DA3", ls=(0, (2, 3)), lw=0.8, zorder=1)
    ax.axhline(50, color="#9A9DA3", ls=(0, (2, 3)), lw=0.8, zorder=1)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(colors=LGREY, labelsize=8.5, length=0)

    def comp(name):
        ks = list(meta["used"][name])
        txt = ", ".join(D.LABEL[k] if D.LABEL[k].startswith("x") else D.LABEL[k][0].lower() + D.LABEL[k][1:]
                        for k in ks[:3])
        return txt + ("…" if len(ks) > 3 else "")
    ax.set_xlabel(f"{X.upper()} →  ({comp(X)})", color=LINK, fontsize=9, labelpad=8)
    ax.set_ylabel(f"{Yn.upper()} →  ({comp(Yn)})", color=LINK, fontsize=9, labelpad=8)

    placed = []
    for u, q in r.iterrows():
        pl = df.loc[u]
        x, y = q[X], q[Yn]
        hlt, lab = u in highlight, u in labelled
        scale = 1.25 if hlt else (1 if lab else 0.7)
        img = crest(pl["team_id"])
        if img is not None:
            oi = OffsetImage(np.asarray(img), zoom=(0.3 * 72 / img.size[1]) * scale, alpha=1 if lab else 0.45)
            ax.add_artist(AnnotationBbox(oi, (x, y), frameon=False, zorder=5 if lab else 3))
        else:
            ax.scatter([x], [y], s=70 * scale ** 2 if lab else 30, color=LACC if hlt else (LINK if lab else "#B5B7BB"),
                       edgecolor=LP, lw=0.8, zorder=5 if lab else 3)
        if hlt:
            ax.scatter([x], [y], s=420, facecolor="none", edgecolor=LACC, lw=1.4, zorder=4)
        if not lab:
            continue
        name = pl["player"]
        short = name if len(name) <= 16 else f"{name.split()[0][0]}. {name.split()[-1]}"
        ly, va = y - 3.4, "top"
        if any(abs(x - px) < 11 and abs(ly - py) < 3.5 for px, py in placed):
            ly, va = y + 3.4, "bottom"
        placed.append((x, ly))
        ax.text(x, ly, short, ha="center", va=va, fontsize=8.5 if hlt else 7.5, fontweight="bold",
                color=LACC if hlt else LINK, zorder=7)
    mins_t = "" if MODE["csv"] else f" (≥{minmin} mins)"
    fig.add_artist(plt.Line2D([0.05, 0.95], [0.035, 0.035], color=LINK, lw=0.9))
    fig.text(0.05, 0.016, f"Sample: {len(rs)} {D.POOL_SHORT[pool]}{mins_t} · names: top {n} by index · "
             f"role scores rescaled 0–100 · Data: {MODE['source']}", fontsize=7, color=LGREY)
    fig.text(0.95, 0.016, handle, fontsize=8, color=LINK, ha="right", fontweight="bold")
    return _png(fig, LP)


# ============================================================================
# 4. Dos métricas libres (p90) — "Who creates and shoots in volume?"
# ============================================================================
ORANGE = "#FF9F43"


def _short(name):
    parts = name.split()
    return name if len(name) <= 14 else parts[-1]


def metric_scatter(view, pool_df, xk, yk, title, league, season, minmin, handle, crest, highlight=(),
                   pool="", young=21, max_labels=24, context=None):
    """context: resto de la liga, dibujado como puntos tenues de fondo (p. ej. al filtrar un equipo)."""
    BG, PANEL, TXT, MUTED, TEAL, ORANGE = LP, "#FFFFFF", LINK, LGREY, LACC, LINK  # estilo minimalista claro
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    _pc = lambda k: k in D.PCT_KEYS and k not in D.SHARE  # noqa: E731  (precisión en %)
    d = view[[xk, yk, "player", "team_id", "age"]].dropna(subset=[xk, yk]).copy()
    P = pool_df[[xk, yk]].dropna()
    ax_avg, ay_avg = P[xk].mean(), P[yk].mean()
    qx, qy = P[xk].quantile(0.8), P[yk].quantile(0.8)
    top = d[(d[xk] >= qx) & (d[yk] >= qy)]
    W, H = 10, 11
    fig = plt.figure(figsize=(W, H), facecolor=BG)
    Y = lambda y: 1 - y / H  # noqa: E731
    lx = D.LABEL[xk] if D.LABEL[xk].startswith("x") else D.LABEL[xk].lower()
    ly = D.LABEL[yk] if D.LABEL[yk].startswith("x") else D.LABEL[yk].lower()
    fig.text(0.05, Y(0.85), title.upper(), fontsize=40, color=TXT, fontfamily=TITLE_FONT)
    per = ", percentiles" if MODE["csv"] else ("" if all(k in D.PCT_KEYS for k in (xk, yk)) else ", per 90")
    mins_t = "CSV sample" if MODE["csv"] else f"{minmin}+ minutes"
    fig.text(0.05, Y(1.18), f"{league} {season} · {D.LABEL[yk]} against {lx}{per} · {mins_t} · "
             f"{len(d)} {D.POOL_SHORT.get(pool, pool or 'players')}", fontsize=9.5, color=MUTED)
    ax = fig.add_axes([0.08, 0.095, 0.88, Y(1.55) - 0.095])
    ax.set_facecolor(BG)
    for s in ax.spines.values():
        s.set_visible(False)
    E = d if context is None else pd.concat([d[[xk, yk]], context[[xk, yk]].dropna()])
    xmax, ymax = E[xk].max(), E[yk].max()
    _lo = lambda k: E[k].min() - (E[k].max() - E[k].min()) * 0.04 if _pc(k) else min(0, E[k].min())  # noqa: E731
    xmin, ymin = _lo(xk), _lo(yk)
    px, py = (xmax - xmin) * 0.06, (ymax - ymin) * 0.07
    ax.set_xlim(xmin - px, xmax + px * 1.6)
    ax.set_ylim(ymin - py, ymax + py * 1.6)
    # caja "top fifth for both"
    x1, y1 = xmax + px * 1.3, ymax + py * 1.3
    ax.add_patch(FancyBboxPatch((qx, qy), x1 - qx, y1 - qy, boxstyle="round,pad=0,rounding_size=0.01",
                                fc="#F1EFE8", ec=TEAL, lw=1, ls="--", zorder=0, mutation_aspect=(ymax - ymin) / (xmax - xmin + 1e-9)))
    ax.text(x1 - px * 0.15, y1 - py * 0.2, f"{D.LABEL[xk]} + {ly}".upper(), ha="right", va="top", fontsize=7.5,
            fontweight="bold", color=BG, bbox=dict(boxstyle="round,pad=0.35", fc=TEAL, ec="none"), zorder=3)
    ax.text(x1 - px * 0.15, y1 - py * 0.85, f"Top fifth for both: {len(top)} of {len(d)}", ha="right", va="top",
            fontsize=8, color=MUTED, zorder=3)
    if context is not None:
        cx_ = context.drop(index=d.index, errors="ignore")[[xk, yk]].dropna()
        ax.scatter(cx_[xk], cx_[yk], s=14, color="#D9D9D2", lw=0, zorder=1)
    ax.axvline(ax_avg, color="#9A9DA3", ls=":", lw=1, zorder=1)
    ax.axhline(ay_avg, color="#9A9DA3", ls=":", lw=1, zorder=1)
    af = ".0f" if _is_pctkey(xk) else (".1f" if _pc(xk) else ".2f")
    ax.text(ax_avg, ymin - py * 0.85, f" AVG {ax_avg:{af}}", color=ORANGE, fontsize=8, fontweight="bold", va="bottom")
    ax.text(xmax + px * 1.5, ay_avg, f"AVG {ay_avg:{'.0f' if _is_pctkey(yk) else ('.1f' if _pc(yk) else '.2f')}}", color=ORANGE, fontsize=8, fontweight="bold", va="bottom",
            ha="right", zorder=11)
    ax.text(xmin - px * 0.6, ymax + py * 1.3, f"{D.LABEL[yk]} first", color=MUTED, fontsize=8.5, va="top",
            fontweight="bold")
    ax.text(xmax + px * 1.3, ymin - py * 0.6, f"{D.LABEL[xk]} first", color=MUTED, fontsize=8.5, ha="right",
            fontweight="bold")
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    unit = lambda k: " (% of team) →" if k in D.SHARE else (" (percentile) →" if _is_pctkey(k) else  # noqa: E731
                                                          (" (%) →" if _pc(k) else " per 90 →"))
    ax.set_xlabel(f"{D.LABEL[xk]}{unit(xk)}", color=TXT, fontsize=10, labelpad=8)
    ax.set_ylabel(f"{D.LABEL[yk]}{unit(yk)}", color=TXT, fontsize=10, labelpad=8)
    # quién lleva nombre (prioridad: destacados, extremos, top fifth, mejores por suma de percentiles)
    score = d[xk].rank(pct=True) + d[yk].rank(pct=True)
    bx, by = d[xk].idxmax(), d[yk].idxmax()
    must = set(highlight) | {bx, by} | set(top.index)
    order = list(dict.fromkeys([u for u in d.index if u in must] +
                               list(score.sort_values(ascending=False).index)))
    xr, yr = ax.get_xlim(), ax.get_ylim()
    sx, sy = (xr[1] - xr[0]), (yr[1] - yr[0])
    placed = []  # cajas (x0, x1, y0, y1) de etiquetas ya puestas, en unidades de datos
    labels = {}
    for u in order:
        if len(labels) >= max_labels and u not in must:
            break
        r = d.loc[u]
        name = _short(r["player"])
        w, h = len(name) * 0.0085 * sx, 0.022 * sy
        for dx_, dy_, ha in ((0.012, 0, "left"), (-0.012, 0, "right"), (0, -0.03, "center"), (0, 0.03, "center")):
            tx, ty = r[xk] + dx_ * sx, r[yk] + dy_ * sy
            x0 = tx if ha == "left" else tx - w if ha == "right" else tx - w / 2
            box = (x0, x0 + w, ty - h / 2, ty + h / 2)
            if not any(box[0] < b[1] and box[1] > b[0] and box[2] < b[3] and box[3] > b[2] for b in placed):
                placed.append(box)
                labels[u] = (tx, ty, ha)
                break
    for u, r in d.sort_values(yk).iterrows():
        x, y = r[xk], r[yk]
        hl, on = u in highlight, u in labels
        img = crest(r["team_id"])
        sc = 1.25 if hl else (1 if on else 0.7)
        if img is not None:
            oi = OffsetImage(np.asarray(img), zoom=(0.24 * 72 / img.size[1]) * sc, alpha=1 if on else 0.5)
            ax.add_artist(AnnotationBbox(oi, (x, y), frameon=False, zorder=5 if on else 3))
        else:
            ax.plot(x, y, "o", ms=6 * sc, color=TEAL if hl else "#B5B7BB", alpha=1 if on else 0.45, zorder=4)
        if hl or u in (bx, by):
            ax.plot(x, y, "o", ms=17, mfc="none", mec=TEAL if hl else ORANGE, mew=1.6, zorder=6)
        if on:
            tx, ty, ha = labels[u]
            yg = pd.notna(r["age"]) and r["age"] <= young
            ax.text(tx, ty, _short(r["player"]), fontsize=7.3, va="center", ha=ha, fontweight="bold",
                    color=TEAL if hl else ("#1F4BB8" if yg else TXT), zorder=7)
    # llamadas "most X / most Y" (caja con título naranja)
    def frac(u):
        return (d.loc[u, xk] - xr[0]) / sx, (d.loc[u, yk] - yr[0]) / sy

    pts = np.array([frac(u) for u in d.index])
    # cajas de nombres ya colocadas y etiquetas de esquina, en fracción de ejes
    lbl = [((b[0] - xr[0]) / sx, (b[1] - xr[0]) / sx, (b[2] - yr[0]) / sy, (b[3] - yr[0]) / sy) for b in placed]
    lbl += [(0, 0.3, 0.93, 1.0), (0.65, 1.0, 0.0, 0.07)]  # "Y first" arriba-izq., "X first" abajo-dcha.
    ayf, axf = (ay_avg - yr[0]) / sy, (ax_avg - xr[0]) / sx
    lbl += [(0.85, 1.0, ayf - 0.01, ayf + 0.035), (axf - 0.01, axf + 0.1, 0.0, 0.05)]  # etiquetas AVG
    used = []
    for u, k, other in ((by, yk, xk), (bx, xk, yk)):
        r = d.loc[u]
        fx, fy = frac(u)
        bw, bh = 0.27, 0.085
        best, bcost = None, 1e9
        for dx_ in (-0.35, -0.25, -0.15, 0, 0.15, 0.25, 0.35):
            for dy_ in (-0.35, -0.25, -0.15, -0.1, 0.1, 0.15, 0.25):
                cx = min(max(fx + dx_, bw / 2 + 0.01), 1 - bw / 2 - 0.01)
                cy = min(max(fy + dy_, bh / 2 + 0.03), 1 - bh / 2 - 0.02)
                cover = ((np.abs(pts[:, 0] - cx) < bw / 2 + 0.02) & (np.abs(pts[:, 1] - cy) < bh / 2 + 0.02)).sum()
                clash = any(abs(cx - a_) < bw + 0.01 and abs(cy - b_) < bh + 0.01 for a_, b_ in used)
                topbox = (cx + bw / 2 > (qx - xr[0]) / sx) and (cy + bh / 2 > (qy - yr[0]) / sy)
                x0, x1, y0, y1 = cx - bw / 2 - 0.01, cx + bw / 2 + 0.01, cy - bh / 2 - 0.01, cy + bh / 2 + 0.01
                hide = sum(1 for a0, a1, b0, b1 in lbl if a0 < x1 and a1 > x0 and b0 < y1 and b1 > y0)
                cost = cover * 3 + hide * 4 + clash * 100 + topbox * 2 + np.hypot(cx - fx, cy - fy)
                if cost < bcost:
                    best, bcost = (cx, cy), cost
        cx, cy = best
        used.append(best)
        oth = D.LABEL[other] if D.LABEL[other].startswith("x") else D.LABEL[other].lower()
        ax.annotate("", xy=(r[xk], r[yk]), xytext=(cx, cy + (bh / 2 if cy < fy else -bh / 2)),
                    textcoords="axes fraction", arrowprops=dict(arrowstyle="-", color=ORANGE, lw=1), zorder=8)
        ax.add_patch(FancyBboxPatch((cx - bw / 2, cy - bh / 2), bw, bh, transform=ax.transAxes,
                                    boxstyle="round,pad=0,rounding_size=0.012", fc=PANEL, ec=ORANGE, lw=1.3, zorder=9))
        ax.text(cx - bw / 2 + 0.012, cy + bh / 2 - 0.016, f"MOST {D.LABEL[k].upper()}", transform=ax.transAxes,
                fontsize=7, color=ORANGE, fontweight="bold", va="top", zorder=10)
        vfmt = lambda kk, v: f"{v:.0f}%" if (kk in D.SHARE or _pc(kk)) else (f"{v:.0f}" if _is_pctkey(kk) else f"{v:.2f}")  # noqa: E731
        ax.text(cx - bw / 2 + 0.012, cy + 0.0, f"{r['player']} {vfmt(k, r[k])}", transform=ax.transAxes, fontsize=9.5,
                color=TXT, fontweight="bold", va="center", zorder=10)
        ax.text(cx - bw / 2 + 0.012, cy - bh / 2 + 0.014,
                (f"with percentile {r[other]:.0f} in {oth}" if _is_pctkey(other) else
                 f"with {vfmt(other, r[other])} {oth}" + ("" if other in D.PCT_KEYS else " per 90")),
                transform=ax.transAxes, fontsize=7.5, color=MUTED, va="bottom", zorder=10)
    young_note = f" Blue name: {young} or under." if d["age"].notna().any() else ""
    fig.text(0.05, 0.03, f"Dotted lines: average of all {len(P)} players in the sample.{young_note} "
             f"Shaded box: top fifth for both measures." + (" Light dots: rest of the league." if context is not None
                                                            else ""), fontsize=7.5, color=MUTED)
    fig.text(0.05, 0.014, f"Data: {MODE['source']} · Made with Python & matplotlib", fontsize=7.5, color=MUTED)
    fig.text(0.96, 0.018, handle, fontsize=8.5, color=TXT, ha="right", fontweight="bold")
    return _png(fig, BG)


# ============================================================================
# 5. Solapamiento de 3 métricas (top quarter) — diagrama de Venn
# ============================================================================
def venn(view, pct_all, keys, league, season, minmin, handle, crest, pool, q=75):
    BG, PANEL, TXT, MUTED, TEAL, ORANGE = LP, "#FFFFFF", LINK, LGREY, LACC, LINK  # estilo minimalista claro
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    pct = pct_all.loc[view.index, keys]
    sets = [set(pct.index[pct[k] >= q]) for k in keys]
    A, B, Cc = sets
    regions = {"A": A - B - Cc, "B": B - A - Cc, "C": Cc - A - B, "AB": (A & B) - Cc, "AC": (A & Cc) - B,
               "BC": (B & Cc) - A, "ABC": A & B & Cc}
    allin = regions["ABC"]
    names = lambda us: [view.loc[u, "player"] for u in us]  # noqa: E731
    if len(allin) == 1:
        title = f"Only {names(allin)[0]} is top quarter for all three."
    elif not allin:
        title = "Nobody is top quarter for all three."
    else:
        title = f"{len(allin)} {D.POOL_SHORT[pool]} are top quarter for all three."
    W, H = 10, 10.6
    fig = plt.figure(figsize=(W, H), facecolor=BG)
    fig.text(0.05, 0.955, f"OVERLAP · {league} {D.POOL_SHORT[pool]} · {season}".upper(), fontsize=9, color=MUTED,
             fontweight="bold")
    fig.text(0.05, 0.9, title.upper(), fontsize=34 if len(title) < 46 else 27, color=TXT, fontfamily=TITLE_FONT)
    ax = fig.add_axes([0.05, 0.08, 0.9, 0.78])
    ax.set_xlim(-3.2, 3.2)
    ax.set_ylim(-3.05, 2.75)
    ax.set_aspect("equal")
    ax.axis("off")
    R = 1.62
    cs = [(-0.95, 0.55), (0.95, 0.55), (0, -1.1)]
    for c in cs:
        ax.add_patch(Circle(c, R, fc="none", ec=LINK, lw=1, zorder=3))
    # centro resaltado: intersección de los tres círculos
    xs, ys = np.meshgrid(np.linspace(-1.5, 1.5, 900), np.linspace(-1.5, 1.5, 900))
    inside = np.ones_like(xs, bool)
    for cx, cy in cs:
        inside &= (xs - cx) ** 2 + (ys - cy) ** 2 <= R ** 2
    ax.contourf(xs, ys, inside.astype(float), levels=[0.5, 1.5], colors=[TEAL], alpha=0.9, zorder=2)
    labels = [D.LABEL[k] for k in keys]
    ax.text(-2.15, 2.35, f"{labels[0]}", fontsize=12, color=TXT, fontweight="bold", ha="center", rotation=28)
    ax.text(-2.05, 2.08, "top quarter, per 90" if keys[0] not in D.PCT_KEYS else "top quarter",
            fontsize=8.5, color=MUTED, ha="center", rotation=28)
    ax.text(2.15, 2.35, f"{labels[1]}", fontsize=12, color=TXT, fontweight="bold", ha="center", rotation=-28)
    ax.text(2.05, 2.08, "top quarter, per 90" if keys[1] not in D.PCT_KEYS else "top quarter",
            fontsize=8.5, color=MUTED, ha="center", rotation=-28)
    ax.text(0, -2.95, f"{labels[2]}  ·  " + ("top quarter, per 90" if keys[2] not in D.PCT_KEYS else "top quarter"),
            fontsize=12, color=TXT, fontweight="bold", ha="center")
    anchors = {"A": (-1.65, 0.95), "B": (1.65, 0.95), "C": (0, -1.95), "AB": (0, 1.35), "AC": (-1.05, -0.62),
               "BC": (1.05, -0.62), "ABC": (0, 0.02)}
    for reg, us in regions.items():
        us = sorted(us, key=lambda u: -pct.loc[u].sum())
        cx, cy = anchors[reg]
        if reg == "ABC":
            if len(us) == 1:
                u = us[0]
                img = crest(view.loc[u, "team_id"])
                if img is not None:
                    ax.add_artist(AnnotationBbox(OffsetImage(np.asarray(img), zoom=0.5 * 72 / img.size[1]),
                                                 (cx, cy + 0.38), frameon=False, zorder=6))
                nm = _short(view.loc[u, "player"])
                ax.text(cx, cy - 0.12, nm, ha="center", fontsize=15 if len(nm) <= 9 else 12 if len(nm) <= 12 else 10,
                        fontweight="bold", color=BG, zorder=7)
                continue
            cap, cols, dx, dy = 4, 2, 0.5, 0.42
        else:
            cap = {"A": 8, "B": 8, "C": 8}.get(reg, 4)
            cols, dx, dy = (3 if reg in ("A", "B", "C") else 2), 0.62, 0.5
        shown = us[:cap]
        rows = int(np.ceil(len(shown) / cols)) if shown else 0
        for i, u in enumerate(shown):
            rr, cc = divmod(i, cols)
            n_in_row = min(cols, len(shown) - rr * cols)
            x = cx + (cc - (n_in_row - 1) / 2) * dx
            y = cy + ((rows - 1) / 2 - rr) * dy
            img = crest(view.loc[u, "team_id"])
            if img is not None:
                ax.add_artist(AnnotationBbox(OffsetImage(np.asarray(img), zoom=0.2 * 72 / img.size[1]),
                                             (x, y + 0.1), frameon=False, zorder=6))
            else:
                ax.add_patch(Circle((x, y + 0.1), 0.06, color=BG if reg == "ABC" else "#B5B7BB", zorder=6))
            ax.text(x, y - 0.1, _short(view.loc[u, "player"]), ha="center", va="top", fontsize=7.3,
                    fontweight="bold", color=BG if reg == "ABC" else TXT, zorder=7)
        if len(us) > cap:
            ax.text(cx, cy - (rows / 2 + 0.25) * dy, f"+{len(us) - cap} more", ha="center", fontsize=7,
                    color=MUTED, zorder=7)
    mins_t = "in the CSV" if MODE["csv"] else f"with {minmin}+ minutes"
    fig.text(0.05, 0.05, f"{len(view)} {league} {D.POOL_SHORT[pool]} {mins_t}. Each circle holds the "
             f"top quarter (75th percentile+) for its measure.", fontsize=8, color=MUTED)
    fig.text(0.05, 0.03, f"Data: {MODE['source']} · Made with Python & matplotlib", fontsize=7.5, color=MUTED)
    fig.text(0.95, 0.035, handle, fontsize=8.5, color=TXT, ha="right", fontweight="bold")
    return _png(fig, BG)


# combinaciones predefinidas
SCATTER_PRESETS = [
    ("Who creates and shoots?", "chances", "shots"), ("Box presence", "box", "xg"),
    ("Creators: volume vs quality", "chances", "xa"), ("Passers vs carriers", "passes", "drib"),
    ("Ball winners", "tackles", "inter"), ("Range of passing", "passes", "long"),
    ("Last line of defence", "clear", "blocks"), ("Pressing up front", "poss3", "recov"),
    ("Team dependence: shooting vs creating", "sh_bigch", "sh_xg"), ("Who carries the attack?", "sh_box", "sh_goals"),
    ("Shot stoppers", "saves", "gp"), ("Sweeper keepers", "sweeper", "claims"),
]
VENN_PRESETS = {
    "CB": ["long", "inter", "clear"], "FB": ["chances", "tackles", "drib"], "DM": ["recov", "passes", "tackles"],
    "CAM": ["xa", "drib", "shots"], "W": ["xg", "drib", "chances"], "ST": ["goals", "box", "chances"],
    "GK": ["savepct", "claims", "gkpass"],
}


# ============================================================================
# 6. Ficha completa como PNG (estilo tarjetas, como la pestaña «Ficha»)
# ============================================================================
FX_NAVY, FX_GREEN, FX_YELLOW, FX_ORANGE = "#22364D", "#2DB57A", "#E9C84A", "#F08A5D"
FX_INK, FX_MUTED, FX_BG, FX_LINE, FX_TRACK = "#1F2A37", "#7A8594", "#F4F6F9", "#E6E9EE", "#E9ECF0"


def _fx_col(v):
    return FX_GREEN if v >= 66 else FX_YELLOW if v >= 40 else FX_ORANGE


def ficha_png(p, an, pool, league, minmin, ps, flags, notes, share_keys, share_pct, sims, padj, handle, crest,
              style_df=None, style_tags=None, style_col=None):
    import textwrap
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    uid = p.name
    zr = an["zr"]
    rank = int((zr > zr[uid]).sum()) + 1
    zpct = zr[uid] if MODE["csv"] else zr.rank(pct=True)[uid] * 100
    groups = [(n, [k for k in ks if k in an["keys"]]) for n, ks in _pillars(pool).items()]
    groups = [(n, ks) for n, ks in groups if ks and n in an["pillars"]]
    SC = MODE["score"]
    n_rows = sum(1 + len(ks) for _, ks in groups)
    wrapped = [textwrap.wrap(n, 125) for n in notes]
    n_note_lines = sum(len(w) for w in wrapped) or 1
    style_rows = []
    if style_df is not None and style_col is not None:
        n_t = int(max(style_df.shape[1], style_df.max().max()))
        style_rows = [(m, int(style_df.loc[m, style_col]), n_t) for m in style_df.index
                      if pd.notna(style_df.loc[m, style_col])]

    W = 11.0
    PERF_H = 0.8 + sum(0.47 + 0.27 * len(ks) for _, ks in groups) + 0.3
    h = {"head": 1.55, "cards": 2.75, "perf": max(PERF_H, 4.6),
         "share": (0.95 + 0.33 * len(share_keys)) if share_keys else 0,
         "ctx": 0 if (MODE["csv"] and not notes) else 0.8 + 0.24 * n_note_lines,
         "style": (1.1 + 0.25 * int(np.ceil(len(style_rows) / 2))) if style_rows else 0,
         "sims": (0.8 + 0.42 * len(sims)) if len(sims) else 0}
    gap = 0.22
    H = 0.35 + sum(v + gap for v in h.values() if v) + 0.45
    fig = plt.figure(figsize=(W, H), facecolor=FX_BG)
    Y = lambda y: 1 - y / H  # noqa: E731
    X = lambda x: x / W  # noqa: E731
    L, R = 0.35, W - 0.35

    def card(x0, y0, x1, y1, fc="white", ec=FX_LINE):
        fig.add_artist(FancyBboxPatch((X(x0), Y(y1)), X(x1 - x0), (y1 - y0) / H,
                                      boxstyle="round,pad=0,rounding_size=0.008", fc=fc, ec=ec, lw=1))

    def title(x, y, t):
        fig.text(X(x), Y(y), t, fontsize=10, fontweight="bold", color=FX_INK)

    def bar(x0, x1, y, v, color, hgt=0.12):
        fig.add_artist(FancyBboxPatch((X(x0), Y(y) - hgt / H / 2), X(x1 - x0), hgt / H,
                                      boxstyle="round,pad=0,rounding_size=0.004", fc=FX_TRACK, ec="none"))
        if v > 0:
            fig.add_artist(FancyBboxPatch((X(x0), Y(y) - hgt / H / 2), X((x1 - x0) * min(v, 100) / 100), hgt / H,
                                          boxstyle="round,pad=0,rounding_size=0.004", fc=color, ec="none"))

    y = 0.35
    # --- cabecera
    card(L, y, R, y + h["head"], fc=FX_NAVY, ec=FX_NAVY)
    cx, cy = L + 0.85, y + h["head"] / 2
    ax = fig.add_axes([X(cx - 0.5), Y(cy + 0.5), X(1.0), 1.0 / H])
    ax.set_zorder(10)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Circle((0, 0), 1, color="white"))
    img = crest(p["team_id"])
    if img is not None:
        ax.imshow(img, extent=(-0.68, 0.68, -0.68, 0.68), zorder=3)
    else:
        ini = "".join(w_[0] for w_ in str(p["team"]).split()[:2]).upper()
        ax.text(0, 0, ini, ha="center", va="center", fontsize=20, fontweight="bold", color=FX_NAVY, zorder=3)
    fig.text(X(L + 1.6), Y(y + 0.55), p["player"].upper(), fontsize=21, fontweight="bold", color="white")
    fig.text(X(L + 1.6), Y(y + 0.92), p["team"], fontsize=13, fontweight="bold", color="white")
    tw = len(p["team"]) * 0.105 + 0.25
    role = D.ROLE_LABEL[p["role"]]
    fig.text(X(L + 1.6 + tw), Y(y + 0.92), role, fontsize=9.5, fontweight="bold", color="white",
             bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.8", fc=FX_NAVY, ec="white", lw=1.2))
    sub = []
    if pd.notna(p.get("age")):
        sub.append(f"{int(p['age'])} years")
    if pd.notna(p.get("height")):
        sub.append(f"{int(float(p['height']))} cm")
    if isinstance(p.get("country"), str):
        sub.append(p["country"])
    sub.append(f"{p['league']} {p['season']}")
    fig.text(X(L + 1.6), Y(y + 1.25), "  |  ".join(sub), fontsize=10, color="#D5DCE5")
    y += h["head"] + gap

    # --- tres tarjetas
    c1x, c2x, c3x = L, L + 2.75, L + 5.85
    card(c1x, y, c2x - 0.18, y + h["cards"])
    card(c2x, y, c3x - 0.18, y + h["cards"])
    card(c3x, y, R, y + h["cards"])
    title(c1x + 0.25, y + 0.35, "OVERALL SCORE" if MODE["csv"] else "OVERALL · PERCENTILE")
    ax = fig.add_axes([X(c1x + 0.6), Y(y + 2.15), X(1.4), 1.4 / H])
    ax.set_zorder(10)
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Wedge((0, 0), 1, 0, 360, width=0.28, color="#EDF0F3"))
    ax.add_patch(Wedge((0, 0), 1, 90 - 3.6 * zpct, 90, width=0.28, color=_fx_col(zpct)))
    ax.text(0, 0.08, ("" if MODE["csv"] else "P") + f"{zpct:.0f}", ha="center", va="center", fontsize=22,
            fontweight="bold", color=FX_INK)
    ax.text(0, -0.35, "score /100" if MODE["csv"] else "percentile", ha="center", va="center", fontsize=8,
            color=FX_MUTED)
    fig.text(X((c1x + c2x - 0.18) / 2), Y(y + 2.45),
             (f"Mean percentile by pillar · {rank}º of {len(zr)}" if MODE["csv"] else
              f"{SC} {zr[uid]:.1f} · {rank}º of {len(zr)} · better than {int((zr < zr[uid]).sum())} of {len(zr) - 1}"),
             fontsize=8, color=FX_MUTED, ha="center")
    title(c2x + 0.25, y + 0.35, "BASIC STATS")
    if MODE["csv"]:
        rows = [("AGE", "–" if pd.isna(p.get("age")) else f"{int(p['age'])}"), ("POSITIONS", str(p.get("positions", ""))[:18]),
                ("TEAM", str(p["team"])[:20]), ("LEAGUE", str(p["league"])[:20])]
        if isinstance(p.get("country"), str):
            rows.append(("COUNTRY", p["country"][:20]))
        rows += [(D.PILLAR_SHORT.get(c_, c_[:4]).upper(), f"{an['pillars'].loc[uid, c_]:.0f}") for c_ in an["pillars"]]
    else:
        rows = [("MINUTES", f"{p['minutes']:,}"), ("GAMES", f"{p['matches']}")]
    if MODE["csv"]:
        pass
    elif pool == "GK":
        rows += [("CLEAN SHEETS", f"{int(p['cs_tot'])}")]
        if pd.notna(p.get("savepct")):
            rows.append(("SAVE %", f"{p['savepct']:.0f}%"))
    else:
        rows += [("GOALS", f"{int(p['goals_tot'])}"), ("ASSISTS", f"{int(p['assists_tot'])}")]
        if pd.notna(p.get("xg_tot")):
            rows.append(("XG", f"{p['xg_tot']:.1f}"))
        if pd.notna(p.get("xa_tot")):
            rows.append(("XA", f"{p['xa_tot']:.1f}"))
    if pd.notna(p.get("rating")) and not MODE["csv"]:
        rows.append(("FOTMOB RATING", f"{p['rating']:.2f}"))
    rows.append((SC.upper(), f"{zr[uid]:.1f} · {rank}º/{len(zr)}"))
    step = min(0.27, 2.1 / len(rows))
    for i, (k, v) in enumerate(rows):
        yy = y + 0.75 + i * step
        fig.text(X(c2x + 0.25), Y(yy), k, fontsize=8, color=FX_MUTED)
        fig.text(X(c3x - 0.45), Y(yy), v, fontsize=10, fontweight="bold", color=FX_INK, ha="right")
    title(c3x + 0.25, y + 0.35, "PROFILE")
    mv = p.get("market_value")
    mvt = "–" if pd.isna(mv) else (f"€{float(mv) / 1e6:.1f}M" if float(mv) >= 1e6 else f"€{float(mv) / 1e3:.0f}K")
    form, fsub = "–", "team shape"
    if isinstance(p.get("formation"), str) and pd.notna(p.get("formation_n")):
        nn = int(p["formation_n"])
        form, fsub = p["formation"], f"{round(p['formation_share'] * nn)} of {nn} games"
    share = f"{p['pos_share']:.0%}" if pd.notna(p.get("pos_share")) else "–"
    cw = (R - c3x) / 3
    items = [(mvt, "MARKET VALUE", "(FOTMOB)"), (form, p["team"][:22].upper(), fsub.upper()),
             (share, "MINS IN MAIN", "POSITION")]
    if MODE["csv"]:
        best = an["pillars"].loc[uid].idxmax()
        items = [(f"{zr[uid]:.0f}", SC.upper(), "/100"), (f"{rank}º/{len(zr)}", "RANK IN", "THE CSV"),
                 (f"{an['pillars'].loc[uid, best]:.0f}", "BEST PILLAR", best.upper())]
    for i, (v, lab1, lab2) in enumerate(items):
        xx = c3x + cw * (i + 0.5)
        fig.text(X(xx), Y(y + 1.15), v, fontsize=21, fontweight="bold", color=FX_INK, ha="center")
        fig.text(X(xx), Y(y + 1.5), lab1, fontsize=7, color=FX_MUTED, ha="center")
        fig.text(X(xx), Y(y + 1.68), lab2, fontsize=7, color=FX_MUTED, ha="center")
    y += h["cards"] + gap

    # --- performance + posiciones
    split = L + 6.6
    card(L, y, split - 0.18, y + h["perf"])
    card(split, y, R, y + h["perf"])
    title(L + 0.25, y + 0.35, "PERFORMANCE")
    fig.text(X(L + 0.25), Y(y + 0.58), f"P = percentile vs the {len(an['zr'])} {D.POOL_SHORT[pool]} in the "
             + (f"CSV ({league})" if MODE["csv"] else f"{league} (min. {minmin} mins)")
             + ("\nDefensive actions possession-adjusted" if padj and pool != "GK" else ""),
             fontsize=7.5, color=FX_MUTED, va="top", linespacing=1.5)
    yy = y + 0.8
    bx0, bx1 = L + 2.9, split - 0.9
    for name, ks in groups:
        yy += 0.32
        v = ps[name]
        fig.text(X(L + 0.25), Y(yy), name, fontsize=11, fontweight="bold", color=FX_INK, va="center")
        bar(bx0, bx1, yy, v, _fx_col(v), 0.14)
        fig.text(X(split - 0.4), Y(yy), ("" if MODE["csv"] else "P") + f"{v:.0f}", fontsize=11, fontweight="bold",
                 color=FX_INK, va="center", ha="right")
        for k in ks:
            yy += 0.27
            v = an["pct"].loc[uid, k]
            v = 0 if pd.isna(v) else v
            fl = flags.get(k)
            arrow = ""
            if fl:
                net = sum(d for d, _ in fl)
                arrow = " ↑" if net > 0 else " ↓" if net < 0 else ""
            lab = D.LABEL[k] + (" (adj.)" if padj and k in D.PADJ_KEYS else "")
            lab = lab if len(lab) <= 30 else lab[:29] + "…"
            fig.text(X(L + 0.45), Y(yy), lab, fontsize=8.8, color=FX_INK, va="center")
            if arrow:
                fig.text(X(min(L + 0.45 + len(lab) * 0.068, bx0 - (0.75 if not MODE["csv"] else 0.2))), Y(yy), arrow, fontsize=9, fontweight="bold", va="center",
                         color="#E07B39" if "↑" in arrow else "#3B82C4")
            if not MODE["csv"]:
                fig.text(X(bx0 - 0.12), Y(yy), fmt_val(k, p[k]), fontsize=7.8, color=FX_MUTED, va="center", ha="right")
            bar(bx0, bx1, yy, v, _fx_col(v), 0.09)
            fig.text(X(split - 0.4), Y(yy), f"P{v:.0f}", fontsize=9, fontweight="bold", color=FX_INK, va="center",
                     ha="right")
        yy += 0.15
    # mapa de posiciones
    title(split + 0.25, y + 0.35, "POSITIONS")
    pw = R - split - 0.7
    ph = min(h["perf"] - 1.3, pw * 1.32)
    ax = fig.add_axes([X(split + 0.35), Y(y + 0.6 + ph), X(pw), ph / H])
    ax.set_zorder(10)
    PW, PH = 250, 330
    ax.set_xlim(0, PW)
    ax.set_ylim(PH, 0)
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), PW, PH, color="#2B3F57"))
    for i in range(0, 10, 2):
        ax.add_patch(Rectangle((0, i * PH / 10), PW, PH / 10, color="#304660"))
    lc = dict(fill=False, ec="#5C7290", lw=1)
    ax.add_patch(Rectangle((2, 2), PW - 4, PH - 4, **lc))
    ax.plot([2, PW - 2], [PH / 2, PH / 2], color="#5C7290", lw=1)
    ax.add_patch(Circle((PW / 2, PH / 2), 28, **lc))
    for yb in (2, PH - 48):
        ax.add_patch(Rectangle((PW / 2 - 55, yb), 110, 46, **lc))
    import ficha as Fx
    br = {}
    if isinstance(p.get("pos_breakdown"), str) and p["pos_breakdown"]:
        for part in p["pos_breakdown"].split(";"):
            try:
                c_, s_ = part.split(":")
                br[int(c_)] = br.get(int(c_), 0) + float(s_)
            except ValueError:
                pass
    elif pd.notna(p.get("position")):
        br[int(p["position"])] = 1.0
    for c_ in Fx.GRID:
        if c_ not in br:
            ax.add_patch(Circle(Fx._xy(c_, PW, PH), 8, color="#1B2A3B", alpha=0.75))
    main = max(br, key=br.get) if br else None
    for c_, s_ in sorted(br.items(), key=lambda kv: kv[1]):
        xx, yy2 = Fx._xy(c_, PW, PH)
        a_ = 0.35 + 0.65 * min(1, s_ / max(br.values()))
        ax.add_patch(Circle((xx, yy2), 9 + 7 * s_, color=FX_GREEN, alpha=a_, zorder=3))
        if c_ == main:
            ax.add_patch(Circle((xx, yy2), 9 + 7 * s_, fill=False, ec="#F2C94C", lw=2.2, zorder=4))
        ax.text(xx, yy2, f"{s_:.0%}", ha="center", va="center", fontsize=7.5, fontweight="bold", color="white", zorder=5)
    src = {"csv": "Positions listed in the CSV (first = main).",
           "lineups": "From starting line-ups: % of minutes per position.", "squad": "Squad position.",
           "est": "Estimated position.", "gk": "Goalkeeper."}.get(p.get("pos_src"), "")
    fig.text(X(split + 0.25), Y(y + 0.85 + ph), src, fontsize=7, color=FX_MUTED)
    fig.text(X(split + 0.25), Y(y + 1.05 + ph), "Attacking upwards · yellow ring = main position", fontsize=7,
             color=FX_MUTED)
    y += h["perf"] + gap

    # --- cuota en el equipo
    if share_keys:
        card(L, y, R, y + h["share"])
        title(L + 0.25, y + 0.35, "SHARE OF TEAM OUTPUT")
        fig.text(X(L + 0.25), Y(y + 0.58), "Grey: % of his team's per-match output he produces per 90 (a share) · "
                 "P = percentile of that share vs same group (a ranking, not a %)", fontsize=7.5, color=FX_MUTED)
        yy = y + 0.6
        for k in share_keys:
            yy += 0.33
            v = share_pct.loc[uid, k]
            v = 0 if pd.isna(v) else v
            fig.text(X(L + 0.25), Y(yy), D.LABEL[k].replace(" share", ""), fontsize=10, color=FX_INK, va="center")
            fig.text(X(L + 3.2), Y(yy), "–" if pd.isna(p[k]) else f"{p[k]:.0f}% of team", fontsize=9,
                     color=FX_MUTED, va="center", ha="right")
            bar(L + 3.4, R - 0.85, yy, v, _fx_col(v), 0.12)
            fig.text(X(R - 0.3), Y(yy), f"P{v:.0f}", fontsize=10, fontweight="bold", color=FX_INK, va="center",
                     ha="right")
        y += h["share"] + gap

    # --- contexto (no aplica a CSV externo)
    if h["ctx"]:
        card(L, y, R, y + h["ctx"])
        title(L + 0.25, y + 0.35, "CONTEXT · HOW HIS TEAM SHAPES THE NUMBERS")
        yy = y + 0.45
        if not wrapped:
            yy += 0.24
            fig.text(X(L + 0.25), Y(yy), "No strong style effects detected for his team.", fontsize=9, color=FX_INK)
        for lines in wrapped:
            for j, ln in enumerate(lines):
                yy += 0.24
                fig.text(X(L + 0.25), Y(yy), ("•  " if j == 0 else "    ") + ln, fontsize=9, color=FX_INK)
        y += h["ctx"] + gap

    # --- estilo del equipo (CSV)
    if style_rows:
        card(L, y, R, y + h["style"])
        title(L + 0.25, y + 0.35, f"TEAM STYLE · {style_col.upper()}")
        xx = L + 0.25
        for t in (style_tags or []):
            fig.text(X(xx), Y(y + 0.68), t, fontsize=8.5, fontweight="bold", color="#1C7A52",
                     bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.8", fc="#E8F6EF", ec="none"))
            xx += len(t) * 0.075 + 0.45
        half = int(np.ceil(len(style_rows) / 2))
        colw = (R - L - 0.5) / 2
        for i, (m, r_, n_t) in enumerate(style_rows):
            col_, row_ = divmod(i, half)
            x0 = L + 0.25 + col_ * (colw + 0.1)
            yy = y + 1.05 + row_ * 0.25
            sc = (n_t - r_ + 1) / n_t * 100
            colr = FX_GREEN if r_ <= n_t / 3 else FX_YELLOW if r_ <= 2 * n_t / 3 else FX_ORANGE
            fig.text(X(x0), Y(yy), m[:30], fontsize=8, color=FX_INK, va="center")
            bar(x0 + 2.35, x0 + colw - 0.7, yy, sc, colr, 0.08)
            fig.text(X(x0 + colw - 0.15), Y(yy), f"{r_}º/{n_t}", fontsize=8, fontweight="bold", color=FX_INK,
                     va="center", ha="right")
        y += h["style"] + gap

    # --- similares
    if len(sims):
        card(L, y, R, y + h["sims"])
        title(L + 0.25, y + 0.35, "SIMILAR PROFILES")
        fig.text(X(R - 0.3), Y(y + 0.35), "similarity 0–100 (not a percentile)", fontsize=7.5, color=FX_MUTED,
                 ha="right")
        yy = y + 0.45
        for _, r_ in sims.iterrows():
            yy += 0.42
            _img(fig, crest(r_["team_id"]), X(L + 0.42), Y(yy), 0.3, 0.3, W, H)
            age = "" if pd.isna(r_.get("age")) else f" · {int(r_['age'])}"
            fig.text(X(L + 0.7), Y(yy - 0.06), r_["player"], fontsize=10, fontweight="bold", color=FX_INK)
            fig.text(X(L + 0.7), Y(yy + 0.12), f"{r_['team']}, {r_['league']}{age}", fontsize=7.8, color=FX_MUTED)
            bar(R - 3.0, R - 0.75, yy, r_["sim"], FX_NAVY, 0.1)
            fig.text(X(R - 0.3), Y(yy), f"{r_['sim']:.0f}", fontsize=10, fontweight="bold", color=FX_INK,
                     va="center", ha="right")
        y += h["sims"] + gap

    fig.text(X(L), Y(H - 0.2), (f"Data: {MODE['source']}. Percentiles from the CSV. Made with Python & matplotlib."
                                if MODE["csv"] else
                                f"Data: FotMob, {p['updated']}. Per 90 unless stated. ↑ boosted / ↓ understated by "
                                f"team style. Made with Python & matplotlib."), fontsize=7, color=FX_MUTED)
    fig.text(X(R), Y(H - 0.2), handle, fontsize=9, fontweight="bold", color=FX_INK, ha="right")
    return _png(fig, FX_BG)


# ============================================================================
# Mapa de tiros (media cancha, portería arriba) — estilo minimalista
# ============================================================================
def _half_pitch(ax, ink="#14161A", lw=0.9):
    L, Wd = 105, 68
    ax.set_xlim(-2, Wd + 2)
    ax.set_ylim(L / 2 - 1, L + 3)
    ax.set_aspect("equal")
    ax.axis("off")
    kw = dict(color=ink, lw=lw, solid_capstyle="butt")
    ax.plot([0, Wd, Wd, 0, 0], [L / 2, L / 2, L, L, L / 2], **kw)
    ax.plot([34 - 20.16, 34 - 20.16, 34 + 20.16, 34 + 20.16], [L, L - 16.5, L - 16.5, L], **kw)
    ax.plot([34 - 9.16, 34 - 9.16, 34 + 9.16, 34 + 9.16], [L, L - 5.5, L - 5.5, L], **kw)
    ax.plot([34 - 3.66, 34 + 3.66], [L + 0.9, L + 0.9], color=ink, lw=lw * 2.4)
    t = np.linspace(np.pi + 0.93, 2 * np.pi - 0.93, 40)
    ax.plot(34 + 9.15 * np.cos(t), (L - 11) + 9.15 * np.sin(t), **kw)
    t = np.linspace(0, np.pi, 60)
    ax.plot(34 + 9.15 * np.cos(t), L / 2 + 9.15 * np.sin(t), **kw)
    ax.scatter([34], [L - 11], s=6, color=ink, zorder=3)


def shot_map(sh, title, subtitle, handle, crest_img=None, accent="#C8102E", kicker="SHOT MAP"):
    """sh: tiros (sin penaltis ni goles en propia) de un jugador o equipo."""
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    PAPER, INK, GREY, LINE = "#FAFAF7", "#14161A", "#5C5F66", "#DCDCD5"
    sh = sh[~sh["penalty"]] if "penalty" in sh else sh
    low = max(52.5, min(66.0, (sh["x"].min() - 3) if len(sh) else 66.0))  # recorte: solo la zona con tiros
    W = 8.0
    pitch_h = (108 - low) / (72 / (0.88 * W))  # alto del campo en pulgadas con aspecto 1:1
    H = 2.85 + pitch_h + 0.95
    fig = plt.figure(figsize=(W, H), facecolor=PAPER)
    Y = lambda y: 1 - y / H  # noqa: E731
    hl = lambda y, c=LINE, lw=0.8: fig.add_artist(plt.Line2D([0.06, 0.94], [Y(y), Y(y)], color=c, lw=lw))  # noqa
    fig.text(0.06, Y(0.4), kicker.upper(), fontsize=7.5, fontweight="bold", color=GREY)
    fig.text(0.94, Y(0.4), handle.upper(), fontsize=7.5, fontweight="bold", color=GREY, ha="right")
    hl(0.5, INK, 0.9)
    if crest_img is not None:
        _img(fig, crest_img, 0.9, Y(1.05), 0.7, 0.7, W, H)
    fig.text(0.06, Y(1.18), title.upper(), fontsize=34 if len(title) <= 22 else 27, fontfamily=TITLE_FONT, color=INK)
    fig.text(0.06, Y(1.48), subtitle, fontsize=9, color=GREY)
    n = len(sh)
    goals = int(sh["goal"].sum())
    xg = sh["xg"].sum()
    dist = np.sqrt((105 - sh["x"]) ** 2 + (sh["y"] - 34) ** 2).mean() if n else np.nan
    stats = [(str(n), "SHOTS"), (str(goals), "GOALS"), (f"{xg:.1f}", "NP XG"),
             (f"{xg / n:.2f}" if n else "–", "XG / SHOT"), (f"{dist:.0f} m" if n else "–", "AVG DISTANCE"),
             (str(int(sh["header"].sum())), "HEADERS"), (str(int(sh["set_piece"].sum())), "SET PIECES")]
    hl(1.75)
    hl(2.45)
    cw = 0.88 / len(stats)
    for i, (v, l) in enumerate(stats):
        x = 0.06 + i * cw
        fig.add_artist(plt.Line2D([x, x], [Y(1.75), Y(2.45)], color=LINE, lw=0.8))
        fig.text(x + 0.012, Y(2.15), v, fontsize=20, fontfamily=TITLE_FONT, color=INK)
        fig.text(x + 0.012, Y(2.33), l, fontsize=6, fontweight="bold", color=GREY)
    ax = fig.add_axes([0.06, 0.85 / H, 0.88, pitch_h / H])
    _half_pitch(ax)
    ax.set_ylim(low, 108)
    for header, mk in ((False, "o"), (True, "D")):
        d = sh[sh["header"] == header]
        if d.empty:
            continue
        sz = 30 + 900 * d["xg"].fillna(0.02).clip(0, 1)
        if header:
            sz = sz * 0.7
        g = d["goal"]
        ax.scatter(d.loc[~g, "y"], d.loc[~g, "x"], s=sz[~g], marker=mk, facecolor="none", edgecolor=INK, lw=0.9,
                   alpha=0.75, zorder=3)
        ax.scatter(d.loc[g, "y"], d.loc[g, "x"], s=sz[g], marker=mk, facecolor=accent, edgecolor=INK, lw=0.9,
                   zorder=4)
    # leyenda
    ly = 0.6 / H
    fig.text(0.06, ly, "Size = xG", fontsize=7.5, color=GREY, va="center")
    lx = [0.17, 0.27, 0.36]
    ov = fig.add_axes([0, 0, 1, 1], facecolor="none")
    ov.set_xlim(0, 1)
    ov.set_ylim(0, 1)
    ov.axis("off")
    ov.scatter([lx[0]], [ly], s=60, facecolor=accent, edgecolor=INK, lw=0.9)
    fig.text(lx[0] + 0.015, ly, "Goal", fontsize=7.5, color=GREY, va="center")
    ov.scatter([lx[1]], [ly], s=60, facecolor="none", edgecolor=INK, lw=0.9)
    fig.text(lx[1] + 0.015, ly, "No goal", fontsize=7.5, color=GREY, va="center")
    ov.scatter([lx[2]], [ly], s=40, marker="D", facecolor="none", edgecolor=INK, lw=0.9)
    fig.text(lx[2] + 0.015, ly, "Header", fontsize=7.5, color=GREY, va="center")
    hl(H - 0.42, INK, 0.9)
    fig.text(0.06, Y(H - 0.22), "Penalties and own goals excluded · Data: FotMob shot map", fontsize=7, color=GREY)
    fig.text(0.94, Y(H - 0.22), handle, fontsize=8, fontweight="bold", color=INK, ha="right")
    return _png(fig, PAPER)


def _team_short(name):
    w = [t for t in str(name).split() if t.upper().strip(".") not in {"FC", "FK", "AC", "AS", "SK", "KS", "CF", "SC",
                                                                      "1", "AFC", "CFC", "SV", "VFB", "VFL", "TSG"}]
    n = " ".join(w) or str(name)
    return n if len(n) <= 16 else w[0]


def team_scatter(m, meta, xk, yk, title, league, season, handle, crest, highlight=(), accent=LACC,
                 quadrants=None, subtitle=None, footer=None, axis_labels=None):
    """quadrants: (arriba-izq, arriba-der, abajo-izq, abajo-der) para un mapa de estilos (sin «better on both»)."""
    """Todos los equipos de una liga en dos métricas, con escudos. Los ejes de «menos es mejor» se invierten
    para que arriba a la derecha sea siempre lo bueno."""
    d = m[[xk, yk, "team"]].dropna()
    fig = plt.figure(figsize=(10, 10.6), facecolor=LP)
    H = 10.6
    Y = lambda y: 1 - y / H  # noqa: E731
    fig.text(0.05, Y(0.85), title.upper(), fontsize=40, color=LINK, fontfamily=TITLE_FONT)
    fig.text(0.05, Y(1.18), subtitle or f"{league} {season} · {yk} vs {xk} · {len(d)} teams", fontsize=9.5,
             color=LGREY)
    ax = fig.add_axes([0.09, 0.1, 0.86, Y(1.55) - 0.1])
    ax.set_facecolor(LP)
    for s in ax.spines.values():
        s.set_visible(False)
    px = (d[xk].max() - d[xk].min()) * 0.08 or 1
    py = (d[yk].max() - d[yk].min()) * 0.08 or 1
    ax.set_xlim(d[xk].min() - px, d[xk].max() + px)
    ax.set_ylim(d[yk].min() - py, d[yk].max() + py)
    inv_x, inv_y = not meta[xk][0], not meta[yk][0]
    if inv_x:
        ax.invert_xaxis()
    if inv_y:
        ax.invert_yaxis()
    mx, my = d[xk].mean(), d[yk].mean()
    ax.axvline(mx, color="#9A9DA3", ls=":", lw=1, zorder=1)
    ax.axhline(my, color="#9A9DA3", ls=":", lw=1, zorder=1)
    # cuadrante bueno (arriba-derecha en pantalla) sombreado
    x1 = ax.get_xlim()[1]
    y1 = ax.get_ylim()[1]
    fx, fy = meta[xk][1], meta[yk][1]
    x0_, y0_ = ax.get_xlim()[0], ax.get_ylim()[0]
    if quadrants is None:
        ax.add_patch(Rectangle((mx, my), x1 - mx, y1 - my, fc="#F1EFE8", ec="none", zorder=0))
        ax.text(x1, my, f"avg {fy.format(my)}", color=LINK, fontsize=8, fontweight="bold", va="bottom", ha="right")
        ax.text(mx, y0_, f" avg {fx.format(mx)}", color=LINK, fontsize=8, fontweight="bold", va="bottom")
    else:
        for (qx, qy, ha, va), lab in zip(((x0_, y1, "left", "top"), (x1, y1, "right", "top"),
                                          (x0_, y0_, "left", "bottom"), (x1, y0_, "right", "bottom")), quadrants):
            ax.text(qx, qy, lab.upper(), ha=ha, va=va, fontsize=8, fontweight="bold",
                    color=LGREY, zorder=8)
    ax.tick_params(colors=LGREY, labelsize=9, length=0)
    arrow = lambda inv: "  (lower is better →)" if inv else "  →"  # noqa: E731
    ax.set_xlabel(axis_labels[0] if axis_labels else xk + arrow(inv_x), color=LINK, fontsize=10, labelpad=8)
    ax.set_ylabel(axis_labels[1] if axis_labels else yk + arrow(inv_y), color=LINK, fontsize=10, labelpad=8)
    if quadrants is not None:
        ax.set_xticks([])
        ax.set_yticks([])
    sx = abs(ax.get_xlim()[1] - ax.get_xlim()[0])
    sy = abs(ax.get_ylim()[1] - ax.get_ylim()[0])
    fig.canvas.draw()
    tr = ax.transAxes.inverted()
    pts = {tid: tr.transform(ax.transData.transform((r[xk], r[yk]))) for tid, r in d.iterrows()}
    placed = [(0.8, 1.0, 0.94, 1.0)]  # etiqueta "better on both"
    if quadrants is not None:
        placed = [(0, 0.3, 0.96, 1.0), (0.7, 1.0, 0.96, 1.0), (0, 0.3, 0, 0.04), (0.7, 1.0, 0, 0.04)]
    for tid, r in d.iterrows():
        x, y = r[xk], r[yk]
        hl = tid in highlight
        img = crest(tid)
        if img is not None:
            oi = OffsetImage(np.asarray(img), zoom=(0.36 * 72 / img.size[1]) * (1.25 if hl else 1),
                             alpha=1 if (hl or not highlight) else 0.45)
            ax.add_artist(AnnotationBbox(oi, (x, y), frameon=False, zorder=5))
        else:
            ax.scatter([x], [y], s=70 if hl else 46, color=accent if hl else LINK, zorder=5, lw=0)
        if hl:
            ax.scatter([x], [y], s=1000, facecolor="none", edgecolor=accent, lw=1.6, zorder=6)
    for tid in sorted(d.index, key=lambda t: (t not in highlight)):
        name = _team_short(d.at[tid, "team"])
        fx_, fy_ = pts[tid]
        w, h = len(name) * 0.0105 + 0.01, 0.024
        for dx, dy, ha, va in ((0, -0.03, "center", "top"), (0, 0.03, "center", "bottom"),
                               (0.03, 0, "left", "center"), (-0.03, 0, "right", "center"),
                               (0, -0.06, "center", "top"), (0, 0.06, "center", "bottom")):
            tx, ty = fx_ + dx, fy_ + dy
            x0 = tx - w / 2 if ha == "center" else tx if ha == "left" else tx - w
            y0 = ty - h if va == "top" else ty if va == "bottom" else ty - h / 2
            box = (x0, x0 + w, y0, y0 + h)
            clash = any(box[0] < b[1] and box[1] > b[0] and box[2] < b[3] and box[3] > b[2] for b in placed)
            dots = any(box[0] < px_ < box[1] and box[2] < py_ < box[3] for k, (px_, py_) in pts.items() if k != tid)
            if not clash and not dots:
                break
        placed.append(box)
        hl = tid in highlight
        ax.text(tx, ty, name, transform=ax.transAxes, fontsize=7.4, ha=ha, va=va,
                color=accent if hl else LINK, fontweight="bold", zorder=7)
    if quadrants is None:
        ax.text(x1, y1, "BETTER ON BOTH ", ha="right", va="top", fontsize=7.5, fontweight="bold",
                color=LP, bbox=dict(boxstyle="round,pad=0.35", fc=accent, ec="none"), zorder=8)
    fig.text(0.05, 0.03, footer or ("Dotted lines: league average. Shaded area: better than average on both. "
                                    "Axes where lower is better are flipped."), fontsize=7.5, color=LGREY)
    fig.text(0.05, 0.014, f"Data: {MODE['source']} · Made with Python & matplotlib", fontsize=7.5, color=LGREY)
    fig.text(0.96, 0.018, handle, fontsize=8.5, color=LINK, ha="right", fontweight="bold")
    return _png(fig, LP)
