"""Filtros de estilo de equipo (mockup): cada estilo = 3 filtros con umbral por percentil de la liga."""
import numpy as np
import pandas as pd

import teams as T

# métricas derivadas a partir de team_matrix
def team_frame(league):
    m, meta = T.team_matrix(league)
    if m is None:
        return None
    f = m.copy()
    if {"Accurate long balls", "Accurate passes"} <= set(f):
        f["Long-ball share"] = f["Accurate long balls"] / f["Accurate passes"] * 100
    if {"Tackles", "Interceptions"} <= set(f):
        f["Tackles + interceptions"] = f["Tackles"] + f["Interceptions"]
    return f


# (clave, etiqueta, unidad, ">" o "<", percentil del umbral)
STYLES = {
    "Positional play": dict(
        es="Juego posicional", tag="Owns the ball and builds short",
        filters=[("Control", "Discards reactive sides", [("Possession %", "Possession", "%", ">", 65),
                                                        ("Accurate passes", "Accurate passes per game", "", ">", 65)]),
                 ("Short build-up", "Discards direct sides", [("Long-ball share", "Long balls, % of accurate passes", "%", "<", 40)]),
                 ("Final-third presence", "Possession with purpose", [("Touches in opp. box", "Touches in the opposition box", "", ">", 55)])]),
    "Direct play": dict(
        es="Juego directo", tag="Goes long and early",
        filters=[("Long ball", "The defining trait", [("Long-ball share", "Long balls, % of accurate passes", "%", ">", 65)]),
                 ("Little possession", "Doesn't need the ball", [("Possession %", "Possession", "%", "<", 45),
                                                                 ("Accurate passes", "Accurate passes per game", "", "<", 45)]),
                 ("Quick chances", "Gets to the box fast", [("Shots from inside the box", "Shots from inside the box", "%", ">", 50)])]),
    "High press": dict(
        es="Presión alta", tag="Wins the ball high",
        filters=[("High regains", "The defining trait", [("Possession won, final third", "Possession won in the final third", "", ">", 65)]),
                 ("Active defending", "Steps in rather than waits", [("Tackles + interceptions", "Tackles + interceptions per game", "", ">", 55)]),
                 ("It works", "Pressing that protects the goal", [("xG against", "xG against per game", "", "<", 50)])]),
    "Low block": dict(
        es="Bloque bajo", tag="Concedes the ball, protects the box",
        filters=[("Without the ball", "Happy to defend", [("Possession %", "Possession", "%", "<", 35)]),
                 ("Deep line", "Doesn't press high", [("Possession won, final third", "Possession won in the final third", "", "<", 40)]),
                 ("Box protected", "Forces shots from distance", [("Shots conceded inside the box", "Shots conceded inside the box", "%", "<", 45)])]),
    "Wing play": dict(
        es="Juego por bandas", tag="Attacks wide and crosses",
        filters=[("Crossing", "The defining trait", [("Accurate crosses", "Accurate crosses per game", "", ">", 65)]),
                 ("Box presence", "Bodies to attack the cross", [("Touches in opp. box", "Touches in the opposition box", "", ">", 50)]),
                 ("Aerial threat", "Set pieces as a weapon", [("Set-piece xG for, per match", "Set-piece xG per game", "", ">", 50)])]),
}


def evaluate(f, tid, style):
    """-> lista de filtros con sus métricas: valor, umbral, media, rango, ¿pasa?"""
    out = []
    for name, sub, mets in STYLES[style]["filters"]:
        rows = []
        for col, lab, unit, op, q in mets:
            if col not in f or pd.isna(f.at[tid, col]):
                continue
            s = f[col].dropna()
            thr = float(np.percentile(s, q))
            v = float(f.at[tid, col])
            ok = v > thr if op == ">" else v < thr
            rows.append(dict(col=col, label=lab, unit=unit, op=op, thr=thr, avg=float(s.mean()), v=v,
                             lo=float(s.min()), hi=float(s.max()), ok=ok,
                             rank=int(s.rank(ascending=(op == "<"), method="min")[tid]), n=len(s)))
        if rows:  # sin datos para ese filtro en esta liga (p. ej. sin mapa de tiros): no cuenta
            out.append(dict(name=name, sub=sub, rows=rows, ok=all(r["ok"] for r in rows)))
    return out


def n_filters(f, style):
    return len(evaluate(f, f.index[0], style)) if len(f) else 0


def league_map(f):
    """equipos × estilos: nº de filtros superados"""
    res = {}
    for tid in f.index:
        res[f.at[tid, "team"]] = {s: sum(x["ok"] for x in evaluate(f, tid, s)) for s in STYLES}
    lm = pd.DataFrame(res).T
    lm.attrs["n"] = {s: n_filters(f, s) for s in STYLES}
    return lm


# ---------------------------------------------------------------------------
# Gráficos (estilo minimalista claro de la app)
import io  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.offsetbox import AnnotationBbox, OffsetImage  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

import charts as C  # noqa: E402

P, INK, MUT, LINE, HAIR, TRACK, BAD = "#FAFAF7", "#14161A", "#5C5F66", "#DCDCD5", "#E8E8E2", "#CFCFC7", "#B23A3A"
QUESTION = {"Positional play": "A POSITIONAL SIDE?", "Direct play": "A DIRECT SIDE?", "High press": "A HIGH-PRESSING SIDE?",
            "Low block": "A LOW-BLOCK SIDE?", "Wing play": "A WING-PLAY SIDE?"}
VERDICT = {"Positional play": "POSITIONAL", "Direct play": "DIRECT", "High press": "HIGH PRESS",
           "Low block": "LOW BLOCK", "Wing play": "WING PLAY"}


def _save(fig):
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=150, facecolor=P)
    plt.close(fig)
    return b.getvalue()


def filters_png(f, tid, style, league, season, handle, crest_img=None, accent="#C8102E"):
    ev = evaluate(f, tid, style)
    team = str(f.at[tid, "team"])
    nrows = sum(max(1, len(x["rows"])) for x in ev)
    H = 3.0 + nrows * 1.05 + len(ev) * 0.35 + 1.0
    fig = plt.figure(figsize=(12, H), facecolor=P)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 12)
    ax.set_ylim(H, 0)
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 12, 0.08, color=accent))
    ax.text(0.6, 0.55, f"STYLE FILTERS · {league.upper()} {season}".strip(), fontsize=9, color=MUT, fontweight="bold",
            va="center")
    ax.text(11.4, 0.55, handle, fontsize=9, color=INK, fontweight="bold", va="center", ha="right")
    ax.plot([0.6, 11.4], [0.8, 0.8], color=INK, lw=1)
    tx0 = 0.6
    if crest_img is not None:
        oi = OffsetImage(np.asarray(crest_img), zoom=0.62 * 150 / crest_img.size[1] * 0.75)
        ax.add_artist(AnnotationBbox(oi, (1.05, 1.62), frameon=False))
        tx0 = 1.75
    title = f"IS {team.upper()} {QUESTION[style]}"
    ax.text(tx0, 1.55, title, fontsize=34 if len(title) < 34 else 27, color=INK, fontfamily=C.TITLE_FONT, va="center")
    passed = sum(x["ok"] for x in ev)
    ax.text(tx0, 2.15, f"{STYLES[style]['tag']} · {len(ev)} filters, thresholds set by the league's own distribution · "
            f"{passed} of {len(ev)} passed", fontsize=10.5, color=MUT, va="center")
    full = passed == len(ev)
    ax.text(11.4, 1.55, f"{VERDICT[style]} ✓" if full else f"{passed}/{len(ev)} FILTERS", fontsize=11, fontweight="bold",
            color=P, ha="right", va="center", bbox=dict(boxstyle="round,pad=0.45", fc=accent if full else INK, ec="none"))
    y = 2.75
    ax.plot([0.6, 11.4], [y, y], color=LINE, lw=1)
    BX0, BX1 = 4.6, 11.0
    for i, flt in enumerate(ev, 1):
        y0 = y + 0.2
        ax.text(0.6, y0 + 0.42, f"{i:02d}", fontsize=30, color=accent if flt["ok"] else TRACK, fontfamily=C.TITLE_FONT,
                va="center")
        ax.text(1.45, y0 + 0.30, flt["name"].upper(), fontsize=17, color=INK, fontfamily=C.TITLE_FONT, va="center")
        ax.text(1.45, y0 + 0.62, flt["sub"], fontsize=9.5, color=MUT, va="center")
        ax.text(1.45, y0 + 0.92, "✓ passes" if flt["ok"] else "✗ fails", fontsize=9.5, fontweight="bold",
                color=accent if flt["ok"] else BAD, va="center")
        for r in flt["rows"]:
            lo, hi = r["lo"], r["hi"]
            pad = (hi - lo) * 0.08 or 1
            lo, hi = lo - pad, hi + pad
            X = lambda v: BX0 + (v - lo) / (hi - lo) * (BX1 - BX0)  # noqa: E731
            u = r["unit"]
            fmt = (lambda v: f"{v:.1f}{u}") if (u == "%" or abs(r["avg"]) < 50) else (lambda v: f"{v:.0f}")
            if abs(r["avg"]) < 1:
                fmt = lambda v: f"{v:.2f}"  # noqa: E731
            ax.text(BX0, y0 + 0.18, r["label"], fontsize=11, fontweight="bold", color=INK, va="center")
            ax.text(BX1 + 0.35, y0 + 0.18, fmt(r["v"]), fontsize=12, fontweight="bold",
                    color=accent if r["ok"] else INK, va="center", ha="right")
            by = y0 + 0.62
            ax.plot([BX0, BX1], [by, by], color=HAIR, lw=6, solid_capstyle="butt", zorder=1)
            zx0, zx1 = (X(r["thr"]), BX1) if r["op"] == ">" else (BX0, X(r["thr"]))
            ax.plot([zx0, zx1], [by, by], color=accent, alpha=0.28, lw=6, solid_capstyle="butt", zorder=2)
            tx = X(r["thr"])
            ax.plot([tx, tx], [by - 0.16, by + 0.16], color=INK, lw=1.1, ls=(0, (2, 2)), zorder=3)
            ax.text(tx, by + 0.32, f"threshold {r['op']} {fmt(r['thr'])}", fontsize=8, color=INK, ha="center",
                    va="center")
            axv, vx = X(r["avg"]), X(r["v"])
            near = abs(vx - axv) < 0.9
            ax.plot([axv, axv], [by - 0.12, by + 0.12], color=MUT, lw=1.6, zorder=3)
            ax.text(axv + ((0.08 if vx < axv else -0.08) if near else 0), by - 0.3, f"league avg {fmt(r['avg'])}",
                    fontsize=8, color=MUT, va="center", ha=("left" if vx < axv else "right") if near else "center")
            ax.scatter([vx], [by], s=120, color=accent if r["ok"] else P, edgecolor=accent if r["ok"] else INK,
                       lw=1.6, zorder=5)
            ax.text(vx + ((-0.08 if vx < axv else 0.08) if near else 0), by - 0.3, f"{r['rank']}º/{r['n']}",
                    fontsize=8, color=accent if r["ok"] else INK, fontweight="bold", va="center",
                    ha=("right" if vx < axv else "left") if near else "center")
            y0 += 1.05
        y = max(y0, y + 1.25) + 0.15
        ax.plot([0.6, 11.4], [y, y], color=LINE, lw=1)
    ax.text(0.6, H - 0.55, "Shaded: the style's zone (beyond the threshold). Dashed: threshold, set at a percentile of "
            "the league. Grey tick: league average. º = rank in the league for that filter.", fontsize=8, color=MUT)
    ax.text(0.6, H - 0.28, f"Data: {C.MODE.get('source', 'FotMob')} team stats · Made with Python & matplotlib",
            fontsize=8, color=MUT)
    return _save(fig)


def map_png(f, league, season, handle, highlight=None, accent="#C8102E"):
    lm = league_map(f)
    cols = list(STYLES)
    nf_ = lm.attrs.get("n", {})
    lm = lm.sort_values(cols, ascending=False)
    lm.attrs["n"] = nf_
    n = len(lm)
    H = 2.6 + n * 0.42 + 0.9
    fig = plt.figure(figsize=(12, H), facecolor=P)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 12)
    ax.set_ylim(H, 0)
    ax.axis("off")
    ax.text(0.6, 0.55, f"STYLE MAP · {league.upper()} {season}".strip(), fontsize=9, color=MUT, fontweight="bold",
            va="center")
    ax.text(11.4, 0.55, handle, fontsize=9, color=INK, fontweight="bold", va="center", ha="right")
    ax.plot([0.6, 11.4], [0.8, 0.8], color=INK, lw=1)
    ax.text(0.6, 1.5, "WHO PLAYS HOW", fontsize=34, color=INK, fontfamily=C.TITLE_FONT, va="center")
    nf = lm.attrs.get("n", {c: 3 for c in cols})
    ax.text(0.6, 2.05, "Filters passed per style. All dots filled = the team plays that style.", fontsize=10.5,
            color=MUT, va="center")
    cx = [4.6 + i * 1.6 for i in range(len(cols))]
    for x, c in zip(cx, cols):
        ax.text(x, 2.45, c.upper(), fontsize=8.5, fontweight="bold", color=INK, ha="center")
    for j, (team, row) in enumerate(lm.iterrows()):
        yy = 2.9 + j * 0.42
        hl = team == highlight
        if hl:
            ax.add_patch(Rectangle((0.45, yy - 0.2), 11.1, 0.4, color=accent, alpha=0.08, lw=0))
        ax.text(0.6, yy, team, fontsize=10.5, color=accent if hl else INK, va="center",
                fontweight="bold" if (row.max() == 3 or hl) else "normal")
        ax.plot([0.6, 11.4], [yy + 0.21, yy + 0.21], color=HAIR, lw=0.8)
        for x, c in zip(cx, cols):
            k, nn = int(row[c]), nf.get(c, 3)
            for d in range(nn):
                full = (accent if hl else INK) if k == nn else MUT
                ax.scatter([x - 0.11 * (nn - 1) + d * 0.22], [yy], s=46, color=full if d < k else P,
                           edgecolor=(full if d < k else TRACK), lw=1, zorder=3)
    ax.text(0.6, H - 0.3, f"Data: {C.MODE.get('source', 'FotMob')} · thresholds relative to the league · "
            "Made with Python & matplotlib", fontsize=8, color=MUT)
    return _save(fig)


# ---------------------------------------------------------------------------
# Mapas de estilo: dos ejes compuestos (z-scores dentro de la liga) y los equipos con su escudo
def _z(s):
    s = pd.to_numeric(s, errors="coerce")
    sd = s.std()
    return (s - s.mean()) / sd if sd and sd == sd else s * 0


def _axis(f, parts):
    """parts: [(columna, peso)] (peso negativo = al revés). Media ponderada de z-scores, escala 50 ± 15·z."""
    acc, w = 0, 0
    for col, wt in parts:
        if col in f and f[col].notna().sum() >= 4:
            acc = acc + _z(f[col]).fillna(0) * wt
            w += abs(wt)
    return None if not w else 50 + 15 * acc / w


MAPS = {
    "Style map": dict(
        es="Mapa de estilo: balón y presión",
        x=[("Possession %", 1), ("Accurate passes", 1), ("Long-ball share", -1)],
        y=[("High regains, adj.", 1), ("Def. actions, adj.", 0.5)],
        xl="←  Direct, without the ball                              Ball control  →",
        yl="←  Deep block                              High press  →",
        quad=("Direct & aggressive", "Dominant: control + press", "Reactive: low block", "Patient control, no press"),
        note="X: possession, accurate passes and short build-up. Y: regains in the final third and defensive actions, "
             "both adjusted for the opponent's possession."),
    "Attack map": dict(
        es="Mapa de ataque: cómo progresan",
        x=[("Long-ball share", -1), ("Accurate passes", 0.5)],
        y=[("Accurate crosses", 1), ("Shots from inside the box", -0.5)],
        xl="←  Long and direct                              Short build-up  →",
        yl="←  Through the middle                              Wide, crossing  →",
        quad=("Direct & wide", "Short build-up, wide finish", "Direct & central", "Short & central combination"),
        note="X: share of long balls (inverted) and pass volume. Y: accurate crosses per game and, inverted, "
             "share of shots from inside the box."),
}


def map_frame(f, key):
    g = f.copy()
    if "Possession %" in g:
        opp = (100 - g["Possession %"]).clip(lower=20) / 50  # 1 = rival con la mitad del balón
        if "Possession won, final third" in g:
            g["High regains, adj."] = g["Possession won, final third"] / opp
        if "Tackles + interceptions" in g:
            g["Def. actions, adj."] = g["Tackles + interceptions"] / opp
    spec = MAPS[key]
    x, y = _axis(g, spec["x"]), _axis(g, spec["y"])
    if x is None or y is None:
        return None
    out = pd.DataFrame({"X": x, "Y": y, "team": g["team"]})
    return out.dropna()


def map_scatter(f, key, league, season, handle, crest, highlight=(), accent="#C8102E"):
    d = map_frame(f, key)
    if d is None or len(d) < 4:
        return None
    spec = MAPS[key]
    meta = {"X": (True, "{:.0f}"), "Y": (True, "{:.0f}")}
    title = {"Style map": "HOW EACH TEAM PLAYS", "Attack map": "HOW EACH TEAM ATTACKS"}[key]
    return C.team_scatter(d, meta, "X", "Y", title, league, season, handle, crest, highlight, accent,
                          quadrants=spec["quad"], subtitle=f"{league} {season} · {len(d)} teams · "
                          "positions relative to the league (centre = league average)",
                          footer=spec["note"], axis_labels=(spec["xl"], spec["yl"]))
