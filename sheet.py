"""Ficha minimalista: un único modelo de datos y dos salidas (HTML para la app y PNG para descargar).

build(...)  -> dict con todo lo que se pinta (cifras, key points, rol, percentiles, posiciones, contexto, similares)
html(m)     -> HTML para st.markdown
png(m, ...) -> bytes del PNG (matplotlib, mismo diseño)
"""
import colorsys
import html as _h
import io
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

import charts as C  # noqa: E402
import data as D  # noqa: E402
import ficha as F  # noqa: E402

PAPER, INK, INK2, MUTED, LINE, HAIR, TRACK = ("#FAFAF7", "#14161A", "#3A3D44", "#5C5F66", "#DCDCD5", "#E8E8E2",
                                             "#CFCFC7")

# --- roles (arquetipos) por posición: el mejor encaje y los dos siguientes -------------------------
ARCHETYPES = {
    "W": {"Pressing winger": {"poss3": .4, "recov": .3, "tackles": .3},
          "Box winger": {"box": .35, "xg": .35, "shots": .3},
          "Creator": {"xa": .35, "chances": .35, "bigch": .3},
          "Dribbler": {"drib": .6, "dribpct": .4}},
    "ST": {"Poacher": {"xg": .4, "goals": .3, "box": .3},
           "Shooter": {"shots": .4, "sot": .3, "xg": .3},
           "Link-up forward": {"xa": .3, "chances": .3, "passes": .2, "drib": .2},
           "Pressing forward": {"poss3": .5, "recov": .3, "tackles": .2}},
    "CAM": {"Creator": {"xa": .35, "chances": .35, "bigch": .3},
            "Deep playmaker": {"passes": .4, "passpct": .3, "long": .3},
            "Box-to-box": {"recov": .3, "tackles": .3, "box": .2, "shots": .2},
            "Goal-scoring midfielder": {"xg": .4, "shots": .3, "box": .3}},
    "DM": {"Ball winner": {"tackles": .35, "inter": .35, "recov": .3},
           "Deep playmaker": {"passes": .4, "passpct": .3, "long": .3},
           "Pressing midfielder": {"poss3": .5, "recov": .25, "tackles": .25}},
    "FB": {"Defensive full-back": {"tackles": .3, "inter": .3, "clear": .2, "recov": .2},
           "Attacking full-back": {"chances": .35, "xa": .3, "box": .2, "drib": .15},
           "Builder": {"passes": .4, "passpct": .4, "long": .2}},
    "CB": {"Stopper": {"tackles": .35, "clear": .35, "blocks": .3},
           "Ball-playing centre-back": {"passes": .4, "passpct": .3, "long": .3},
           "Reader": {"inter": .5, "recov": .5}},
    "GK": {"Shot stopper": {"savepct": .4, "gp": .4, "saves": .2},
           "Sweeper keeper": {"sweeper": .6, "claims": .4},
           "Ball-playing keeper": {"gkpass": 1}},
}

# frase corta para cada métrica cuando es un punto fuerte
HEAD = {"poss3": "Wins it high", "box": "Lives in the box", "xg": "Gets on the end of chances",
        "goals": "Finishes", "shots": "Shoots on sight", "sot": "Hits the target", "chances": "Creates",
        "xa": "Creates quality chances", "bigch": "Carves out big chances", "assists": "Delivers",
        "drib": "Beats his man", "dribpct": "Efficient dribbler", "passes": "Keeps the ball moving",
        "passpct": "Safe in possession", "long": "Switches play", "recov": "Recovers the ball",
        "tackles": "Wins his duels", "inter": "Reads the game", "clear": "Clears his lines",
        "blocks": "Throws himself in", "savepct": "Stops shots", "gp": "Prevents goals", "saves": "Keeps busy",
        "claims": "Commands his box", "sweeper": "Sweeps behind", "gkpass": "Plays out from the back",
        "gc": "Concedes little", "cspct": "Keeps clean sheets"}


def _accent(c1, c2):
    """Color del club más útil como acento: saturado y legible sobre blanco."""
    best, score = "#C8102E", -1
    for c in (c2, c1):
        try:
            r, g, b = (int(c.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4))
        except (ValueError, AttributeError):
            continue
        h, l, s = colorsys.rgb_to_hls(r, g, b)
        if l > 0.62:  # demasiado claro: lo oscurecemos
            r, g, b = colorsys.hls_to_rgb(h, 0.42, s)
            l = 0.42
        sc = s - abs(l - 0.42)
        if sc > score:
            best, score = "#%02X%02X%02X" % tuple(int(v * 255) for v in (r, g, b)), sc
    return best if score > 0.15 else "#C8102E"


def _per90(k):
    return "" if k in D.PCT_KEYS else " per 90"


def _rank(series, uid, k):
    hb = k not in D.INVERT
    return int(series.rank(ascending=not hb, method="min")[uid]), int(series.notna().sum())


def _net(fl):
    return sum(d for d, _ in fl) if fl else 0


def shot_summary(sh):
    """Tiros sin penaltis de un jugador -> (lista de tiros, cifras)."""
    if sh is None or not len(sh):
        return None
    sh = sh[~sh["penalty"]] if "penalty" in sh else sh
    if not len(sh):
        return None
    n = len(sh)
    xg = float(sh["xg"].sum())
    dist = float(np.sqrt((105 - sh["x"]) ** 2 + (sh["y"] - 34) ** 2).mean())
    stats = [("Shots", str(n)), ("Goals", str(int(sh["goal"].sum()))), ("npxG", f"{xg:.1f}"),
             ("xG per shot", f"{xg / n:.2f}"), ("Avg distance", f"{dist:.0f} m"),
             ("Headers", str(int(sh["header"].sum()))), ("Set-piece shots", str(int(sh["set_piece"].sum())))]
    if "on_target" in sh:
        ot = sh["on_target"].astype(str).str.lower().isin(["true", "1"]).mean()
        stats.insert(4, ("On target", f"{ot:.0%}"))
    pts = [dict(x=float(r.x), y=float(r.y), xg=float(0.02 if pd.isna(r.xg) else r.xg), goal=bool(r.goal),
                header=bool(r.header)) for r in sh.itertuples()]
    return dict(points=pts, stats=stats, low=max(52.5, min(66.0, sh["x"].min() - 3)))


def build(p, an, pdf, pool, league, minmin, ps, flags, notes, sims, padj, c1, c2, season="", shots=None):
    uid = p.name
    pct = an["pct"]
    n = len(pdf)
    short = D.POOL_SHORT[pool]
    zr = an["zr"]
    rank = int((zr > zr[uid]).sum()) + 1
    overall = zr.rank(pct=True)[uid] * 100

    # cifras de cabecera
    if pool == "GK":
        stats = [(f"{int(p['minutes']):,}", "MINUTES"), (str(int(p["matches"])), "GAMES"),
                 (str(int(p.get("cs_tot", 0) or 0)), "CLEAN SHEETS")]
        if pd.notna(p.get("savepct")):
            stats.append((f"{p['savepct']:.0f}%", "SAVE %"))
        if pd.notna(p.get("gp_tot")):
            stats.append((f"{p['gp_tot']:+.1f}", "GOALS PREV."))
    else:
        stats = [(f"{int(p['minutes']):,}", "MINUTES"), (str(int(p["matches"])), "GAMES"),
                 (str(int(p["goals_tot"])), "GOALS"), (str(int(p["assists_tot"])), "ASSISTS")]
        if pd.notna(p.get("xg_tot")):
            stats.append((f"{p['xg_tot']:.1f}", "XG"))
        if pd.notna(p.get("xa_tot")):
            stats.append((f"{p['xa_tot']:.1f}", "XA"))
    if pd.notna(p.get("rating")):
        stats.append((f"{p['rating']:.2f}", "FOTMOB RATING"))

    # rol que mejor encaja
    roles = []
    for name, w in ARCHETYPES.get(pool, {}).items():
        w = {k: v for k, v in w.items() if k in pct and pct[k].notna().any()}
        if not w:
            continue
        s = sum(pct[k].fillna(50) * v for k, v in w.items()) / sum(w.values())
        roles.append((name, float(s[uid]), int(s.rank(ascending=False, method="min")[uid])))
    roles.sort(key=lambda r: -r[1])

    # percentiles por bloque
    pillars = []
    for name, ks in D.pillars_for(pool).items():
        ks = [k for k in ks if k in an["keys"]]
        if not ks or name not in an["pillars"]:
            continue
        rows = []
        for k in ks:
            v = pct.loc[uid, k]
            if pd.isna(v):
                continue
            lab = D.LABEL[k] + (" (adj.)" if padj and k in D.PADJ_KEYS else "")
            fl = flags.get(k)
            rows.append(dict(k=k, label=lab, value=C.fmt_val(k, p[k]), p=float(v),
                             flag="↑" if _net(fl) > 0 else "↓" if _net(fl) < 0 else "",
                             tip=" | ".join(t for _, t in fl) if fl else ""))
        if rows:
            pillars.append(dict(name=name, p=float(ps[name]), rows=rows))

    # key points: 3 puntos fuertes (preferiblemente de bloques distintos) + 1 punto a mejorar
    cand = [(k, float(pct.loc[uid, k])) for k in an["keys"] if k in pct and pd.notna(pct.loc[uid, k])]
    cand.sort(key=lambda x: -x[1])
    blk = {k: name for name, ks in D.pillars_for(pool).items() for k in ks}
    strong, used = [], set()
    for k, v in cand:
        if v < 70 or len(strong) == 3:
            break
        if blk.get(k) in used and any(v2 >= 75 and blk.get(k2) not in used for k2, v2 in cand if k2 not in strong):
            continue
        strong.append(k)
        used.add(blk.get(k))
    for k, v in cand:  # completar si hacía falta
        if len(strong) < 3 and v >= 70 and k not in strong:
            strong.append(k)
    points = []
    for k in strong:
        r, tot = _rank(pdf[k], uid, k)
        avg = C.fmt_val(k, pdf[k].mean())
        txt = f"{D.LABEL[k]}: {C.fmt_val(k, p[k])}{_per90(k)}, {r}º of {tot} {short} (league average {avg})."
        net = _net(flags.get(k))
        if net < 0:
            txt += " His team's style holds this number down, so it is worth even more."
        elif net > 0:
            txt += " His team's style helps here."
        points.append((HEAD.get(k, D.LABEL[k]), txt))
    weak = [(k, v) for k, v in cand[::-1] if v <= 35 and k not in strong]
    if weak:
        k = weak[0][0]
        r, tot = _rank(pdf[k], uid, k)
        txt = f"{D.LABEL[k]}: {C.fmt_val(k, p[k])}{_per90(k)}, {r}º of {tot} {short}."
        if _net(flags.get(k)) > 0:
            txt += " Low even with a team style that should boost it."
        elif _net(flags.get(k)) < 0:
            txt += " Partly his team's style."
        points.append((f"Room to grow: {D.LABEL[k].lower()}", txt))

    # posiciones
    br = {}
    if isinstance(p.get("pos_breakdown"), str) and p["pos_breakdown"]:
        for part in p["pos_breakdown"].split(";"):
            try:
                c, s = part.split(":")
                br[int(c)] = br.get(int(c), 0) + float(s)
            except ValueError:
                pass
    elif pd.notna(p.get("position")):
        br[int(p["position"])] = 1.0
    src = {"csv": "Positions listed in the CSV.", "lineups": "Share of minutes from starting line-ups.",
           "squad": "Squad position (no line-up data yet).", "est": "Estimated position.",
           "gk": "Goalkeeper."}.get(p.get("pos_src"), "")

    sim = []
    if sims is not None and len(sims):
        for _, r in sims.iterrows():
            age = "" if pd.isna(r.get("age")) else f" · {int(r['age'])}"
            sim.append(dict(name=r["player"], sub=f"{r['team']} · {r['league']}{age}", v=float(r["sim"]),
                            team_id=r.get("team_id")))

    bits = [p["team"]]
    if pd.notna(p.get("age")):
        bits.append(f"{int(p['age'])} years")
    if pd.notna(p.get("height")):
        bits.append(f"{int(p['height'])} cm")
    if isinstance(p.get("country"), str):
        bits.append(p["country"])
    if pd.notna(p.get("market_value")):
        bits.append(F.fmt_money(p["market_value"]))
    return dict(
        player=p["player"], team=p["team"], team_id=p.get("team_id"), league=league, season=season,
        role=D.ROLE_LABEL.get(p.get("role"), D.POOL_LABEL[pool]), meta=" · ".join(bits), stats=stats,
        overall=overall, rank=rank, n=len(zr), short=short, roles=roles[:3], pillars=pillars, points=points[:4],
        positions=br, pos_note=src, notes=notes, similar=sim, accent=_accent(c1, c2), minmin=minmin,
        updated=p.get("updated", ""), padj=padj, sample=n,
        areas=[(pl["name"], pl["p"]) for pl in pillars], shots=shot_summary(shots) if pool != "GK" else None)


# ---------------------------------------------------------------------------------------------------------
# HTML
def _e(s):
    return _h.escape(str(s))


def _dot(p, accent):
    return accent if p >= 80 else PAPER if p <= 30 else INK


def html(m):
    a = m["accent"]
    css = f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Inter:wght@400;500;600;700&display=swap');
.sh {{background:{PAPER}; color:{INK}; font-family:Inter,system-ui,sans-serif; padding:38px 44px 26px;
      border:1px solid {LINE}; border-radius:4px;}}
.sh * {{box-sizing:border-box;}}
.sh .k {{font-size:11.5px; letter-spacing:.14em; font-weight:600; color:{MUTED}; text-transform:uppercase;}}
.sh .bb {{font-family:'Bebas Neue',sans-serif; font-weight:400; line-height:1;}}
.sh .rule {{border-bottom:1px solid {INK};}}
.sh .hair {{border-bottom:1px solid {HAIR};}}
.sh .grid2 {{display:grid; grid-template-columns:repeat(auto-fit,minmax(340px,1fr)); gap:44px;}}
.sh .grid4 {{display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:30px;}}
.sh .grid3 {{display:grid; grid-template-columns:repeat(auto-fit,minmax(250px,1fr)); gap:40px;}}
.sh .line {{position:relative; height:12px; flex:1;}}
.sh .line .t {{position:absolute; left:0; right:0; top:6px; height:1px; background:{TRACK};}}
.sh .line .f {{position:absolute; left:0; top:5px; height:3px; background:{INK};}}
.sh .line .d {{position:absolute; top:2px; width:10px; height:10px; margin-left:-5px; border-radius:50%;
               border:1.5px solid {INK};}}
.sh .line .m {{position:absolute; left:50%; top:1px; width:1px; height:11px; background:#9A9DA3;}}
</style>"""
    stats = "".join(f'<div style="padding:12px 16px; border-left:1px solid {LINE}">'
                    f'<div class="bb" style="font-size:36px">{_e(v)}</div><div class="k" style="font-size:10px">'
                    f'{_e(l)}</div></div>' for v, l in m["stats"])
    crest = F.crest_url(m["team_id"])
    pts = "".join(f'<div class="hair" style="display:flex; gap:18px; padding:13px 0">'
                  f'<span class="bb" style="font-size:28px; color:{a}; width:30px; flex:none">{i + 1:02d}</span>'
                  f'<p style="margin:0; font-size:14.5px; line-height:1.5; color:{INK2}"><b style="color:{INK}">'
                  f'{_e(h)}.</b> {_e(t)}</p></div>' for i, (h, t) in enumerate(m["points"]))
    role = ""
    if m["roles"]:
        nm, sc, rk = m["roles"][0]
        nxt = " · ".join(f"{_e(n_)} {s_:.0f}" for n_, s_, _ in m["roles"][1:])
        role = (f'<div style="border-left:1px solid {LINE}; padding-left:22px">'
                f'<div class="k" style="font-size:10.5px">Best role fit</div>'
                f'<div style="font-size:19px; font-weight:700; margin:3px 0">{_e(nm)} '
                f'<span style="color:{a}">{sc:.0f}</span></div>'
                f'<div style="font-size:12.5px; color:{MUTED}">{rk}º of {m["n"]}'
                f'{" · next: " + nxt if nxt else ""}</div></div>')
    areas = "".join(f'<div style="display:flex; align-items:center; gap:14px; padding:10px 0; '
                    f'border-top:1px solid {HAIR}"><span style="width:105px; font-size:13.5px; font-weight:600">'
                    f'{_e(n_)}</span><div class="line"><div class="t"></div><div class="m"></div>'
                    f'<div class="d" style="left:{v:.0f}%; background:{a if v >= 80 else INK}"></div></div>'
                    f'<span class="bb" style="width:40px; text-align:right; font-size:23px">P{v:.0f}</span></div>'
                    for n_, v in m["areas"])
    cols = ""
    for g in m["pillars"]:
        rows = ""
        for r in g["rows"]:
            fl = (f' <b title="{_e(r["tip"])}" style="color:{a}; cursor:help">{r["flag"]}</b>'
                  if r["flag"] else "")
            rows += (f'<div class="hair" style="padding:8px 0 7px"><div style="display:flex; '
                     f'justify-content:space-between; font-size:12.5px"><span>{_e(r["label"])}{fl}</span>'
                     f'<span style="color:{MUTED}">{_e(r["value"])}</span></div><div style="display:flex; '
                     f'align-items:center; gap:10px; margin-top:5px"><div class="line"><div class="t"></div>'
                     f'<div class="f" style="width:{r["p"]:.0f}%"></div><div class="d" style="left:{r["p"]:.0f}%; '
                     f'background:{_dot(r["p"], a)}"></div></div><span style="width:32px; text-align:right; '
                     f'font-size:13px; font-weight:700">P{r["p"]:.0f}</span></div></div>')
        cols += (f'<div><div class="rule" style="display:flex; justify-content:space-between; align-items:baseline; '
                 f'padding-bottom:7px"><span style="font-size:14px; font-weight:700">{_e(g["name"])}</span>'
                 f'<span class="bb" style="font-size:25px">P{g["p"]:.0f}</span></div>{rows}</div>')
    # campo solo con líneas
    W, H = 200, 276
    br = m["positions"]
    main = max(br, key=br.get) if br else None
    dots = ""
    for c, s in sorted(br.items(), key=lambda kv: kv[1]):
        x, y = F._xy(c, W, H)
        r_ = 7 + 8 * s ** .5
        big = c == main or s >= .15
        fill = a if c == main else INK if big else PAPER
        txt = "#FFFFFF" if big else INK
        dots += (f'<circle cx="{x:.0f}" cy="{y:.0f}" r="{r_:.0f}" fill="{fill}" stroke="{INK}" stroke-width="1.3"/>'
                 f'<text x="{x:.0f}" y="{y + 3.5:.0f}" text-anchor="middle" font-size="9.5" font-weight="700" '
                 f'font-family="Inter,sans-serif" fill="{txt}">{s:.0%}</text>')
    pitch = (f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="Positions">'
             f'<g fill="none" stroke="{INK}" stroke-width="1"><rect x=".5" y=".5" width="{W - 1}" height="{H - 1}"/>'
             f'<line x1="0" y1="{H / 2}" x2="{W}" y2="{H / 2}"/><circle cx="{W / 2}" cy="{H / 2}" r="24"/>'
             f'<rect x="{W / 2 - 50}" y=".5" width="100" height="40"/>'
             f'<rect x="{W / 2 - 50}" y="{H - 40.5}" width="100" height="40"/></g>{dots}</svg>')
    ctx = "".join(f'<div class="hair" style="display:flex; gap:10px; padding:10px 0; font-size:13px; '
                  f'line-height:1.45; color:{INK2}"><b style="color:{a}">—</b><span>{_e(t)}</span></div>'
                  for t in m["notes"]) or (f'<div style="font-size:13px; color:{MUTED}; padding:10px 0">'
                                           f'No strong style effects for his team.</div>')
    sims = "".join(f'<div class="hair" style="display:flex; align-items:center; gap:12px; padding:9px 0">'
                   f'<img src="{F.crest_url(s["team_id"])}" style="width:24px; height:24px; object-fit:contain">'
                   f'<div style="flex:1; min-width:0"><div style="font-size:13.5px; font-weight:600">{_e(s["name"])}'
                   f'</div><div style="font-size:11.5px; color:{MUTED}; white-space:nowrap; overflow:hidden; '
                   f'text-overflow:ellipsis">{_e(s["sub"])}</div></div><div style="width:64px; height:1px; '
                   f'background:{TRACK}; position:relative"><div style="position:absolute; left:0; top:-1px; '
                   f'height:3px; width:{s["v"]:.0f}%; background:{INK}"></div></div><span class="bb" '
                   f'style="width:26px; text-align:right; font-size:21px">{s["v"]:.0f}</span></div>'
                   for s in m["similar"])
    adj = " · defensive actions possession-adjusted" if m["padj"] else ""
    return css + f"""<div class="sh">
<div class="rule k" style="display:flex; justify-content:space-between; padding-bottom:12px">
<span>Scouting profile · {_e(m['league'])} {_e(m['season'])}</span></div>
<div style="display:flex; justify-content:space-between; align-items:flex-end; gap:20px; padding:28px 0 22px">
<div><div style="display:flex; align-items:center; gap:10px; font-size:12.5px; font-weight:600; letter-spacing:.12em;
color:{a}; text-transform:uppercase"><span style="width:26px; height:2px; background:{a}"></span>{_e(m['role'])}
{(' · ' + _e(m['roles'][0][0])) if m['roles'] else ''}</div>
<div class="bb" style="font-size:clamp(56px,8vw,112px); line-height:.88; margin-top:10px">{_e(m['player'])}</div>
<div style="font-size:16px; color:{INK2}; margin-top:8px">{_e(m['meta'])}</div></div>
<img src="{crest}" style="width:96px; height:96px; object-fit:contain; flex:none"></div>
<div style="display:grid; grid-template-columns:repeat(auto-fit,minmax(110px,1fr)); border-top:1px solid {LINE};
border-bottom:1px solid {LINE}">{stats}</div>
<div class="grid2 hair" style="padding:30px 0 28px; border-color:{LINE}">
<div><div class="k">Key points</div>{pts}</div>
<div><div class="k" style="margin-bottom:18px">At a glance</div>
<div style="display:flex; gap:24px; align-items:flex-end; margin-bottom:18px">
<div><div class="bb" style="font-size:88px; line-height:.85">P{m['overall']:.0f}</div>
<div style="font-size:12px; color:{MUTED}; margin-top:6px">Overall · {m['rank']}º of {m['n']} {_e(m['short'])}</div></div>
{role}</div>{areas}
<div style="display:flex; justify-content:space-between; font-size:11px; color:{MUTED}; padding:4px 54px 0 119px">
<span>1</span><span>50 = league middle</span><span>99</span></div></div></div>
<div class="hair" style="padding:28px 0 26px; border-color:{LINE}">
<div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px; margin-bottom:12px">
<span class="k">Percentiles · vs {m['sample']} {_e(m['league'])} {_e(m['short'])}, {m['minmin']}+ min</span>
<span style="font-size:11.5px; color:{MUTED}">Per 90 · dot filled = P80+, hollow = P30 or less ·
<b style="color:{a}">↑</b> boosted / <b style="color:{a}">↓</b> understated by team style (hover)</span></div>
<div class="grid4">{cols}</div></div>
{_shots_html(m)}
<div class="grid3" style="padding:28px 0 24px">
<div><div class="k" style="margin-bottom:12px">Positions</div>{pitch}
<div style="font-size:11.5px; color:{MUTED}; margin-top:8px; line-height:1.45">{_e(m['pos_note'])} Accent = main
role. Attacking upwards.</div></div>
<div><div class="k">Team context</div>{ctx}</div>
<div><div style="display:flex; justify-content:space-between"><span class="k">Similar profiles</span>
<span style="font-size:11px; color:{MUTED}">similarity 0–100</span></div>{sims}</div></div>
<div class="rule" style="border-bottom:0; border-top:1px solid {INK}; padding-top:12px; font-size:11.5px;
color:{MUTED}">Data: FotMob, {_e(m['updated'])} · per 90 unless stated{adj}</div></div>"""


def _shots_html(m):
    sh = m.get("shots")
    if not sh:
        return ""
    a, k = m["accent"], 6.0  # 6 px por metro
    low = sh["low"]
    Wp, Hp = 72 * k, (108 - low) * k
    X = lambda y: (y + 2) * k  # noqa: E731
    Yp = lambda x: (108 - x) * k  # noqa: E731
    ln = f'stroke="{INK}" stroke-width="1" fill="none"'
    pitch = (f'<rect x="{X(0)}" y="{Yp(105)}" width="{68 * k}" height="{(105 - max(low, 52.5)) * k}" {ln}/>'
             f'<rect x="{X(34 - 20.16)}" y="{Yp(105)}" width="{40.32 * k}" height="{16.5 * k}" {ln}/>'
             f'<rect x="{X(34 - 9.16)}" y="{Yp(105)}" width="{18.32 * k}" height="{5.5 * k}" {ln}/>'
             f'<line x1="{X(34 - 3.66)}" y1="{Yp(105.9)}" x2="{X(34 + 3.66)}" y2="{Yp(105.9)}" stroke="{INK}" '
             f'stroke-width="2.4"/><path d="M {X(34 - 7.3)} {Yp(88.5)} A {9.15 * k} {9.15 * k} 0 0 0 '
             f'{X(34 + 7.3)} {Yp(88.5)}" {ln}/><circle cx="{X(34)}" cy="{Yp(94)}" r="1.5" fill="{INK}"/>')
    dots = ""
    for p in sorted(sh["points"], key=lambda d: d["goal"]):
        r = 3 + 26 * p["xg"] ** .5
        fill = a if p["goal"] else "none"
        cx, cy = X(p["y"]), Yp(p["x"])
        if p["header"]:
            dots += (f'<rect x="{cx - r * .75:.1f}" y="{cy - r * .75:.1f}" width="{r * 1.5:.1f}" height="{r * 1.5:.1f}" '
                     f'transform="rotate(45 {cx:.1f} {cy:.1f})" fill="{fill}" stroke="{INK}" stroke-width="1" '
                     f'opacity="{1 if p["goal"] else .75}"/>')
        else:
            dots += (f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}" stroke="{INK}" stroke-width="1" '
                     f'opacity="{1 if p["goal"] else .75}"/>')
    rows = "".join(f'<div class="hair" style="display:flex; justify-content:space-between; padding:8px 0; '
                   f'font-size:13.5px"><span>{_e(l)}</span><span class="bb" style="font-size:22px">{_e(v)}</span>'
                   f'</div>' for l, v in sh["stats"])
    return (f'<div class="hair" style="padding:28px 0 26px; border-color:{LINE}">'
            f'<div class="k" style="margin-bottom:14px">Shot map · non-penalty shots</div>'
            f'<div style="display:flex; flex-wrap:wrap; gap:44px; align-items:flex-start">'
            f'<svg viewBox="0 0 {Wp:.0f} {Hp:.0f}" style="flex:1 1 380px; max-width:{Wp:.0f}px" role="img" '
            f'aria-label="Shot map">{pitch}{dots}</svg>'
            f'<div style="flex:1 1 240px; min-width:220px">{rows}<div style="font-size:11.5px; color:{MUTED}; '
            f'margin-top:10px">Size = xG · filled = goal · diamond = header</div></div></div></div>')


# ---------------------------------------------------------------------------------------------------------
# PNG (matplotlib)
def png(m, crest_fn, handle):
    a = m["accent"]
    BB = C.TITLE_FONT
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    W = 12.0
    L, R = 0.6, W - 0.6
    colw = (R - L - 0.5) / 2
    pts = [(h, textwrap.wrap(t, 70)) for h, t in m["points"]]
    pts_h = sum(0.34 + 0.2 * len(lines) for _, lines in pts) + 0.35
    glance_h = 1.9 + 0.38 * len(m["areas"]) + 0.3
    rows_max = max((len(g["rows"]) for g in m["pillars"]), default=0)
    perc_h = 0.55 + 0.42 + 0.44 * rows_max
    note_lines = [textwrap.wrap(t, 54) for t in m["notes"]] or [["No strong style effects for his team."]]
    ctx_h = 0.2 + sum(0.34 + 0.2 * (len(x) - 1) for x in note_lines)
    bottom_h = max(3.9, ctx_h + 0.5, 0.25 + 0.42 * len(m["similar"])) + 0.55
    shm = m.get("shots")
    shot_w = 5.2
    shot_h = (0.55 + (108 - shm["low"]) / (72 / shot_w) + 0.35) if shm else 0
    H = 0.45 + 2.2 + 0.85 + max(pts_h, glance_h) + 0.3 + perc_h + shot_h + bottom_h + 0.5
    fig = plt.figure(figsize=(W, H), facecolor=PAPER)
    X = lambda x: x / W  # noqa: E731
    Y = lambda y: 1 - y / H  # noqa: E731
    ov = fig.add_axes([0, 0, 1, 1], facecolor="none")  # capa para los puntos
    ov.set_xlim(0, 1)
    ov.set_ylim(0, 1)
    ov.axis("off")
    ov.set_zorder(3)

    def hline(y, x0=L, x1=R, c=LINE, lw=0.8):
        fig.add_artist(plt.Line2D([X(x0), X(x1)], [Y(y), Y(y)], color=c, lw=lw))

    def kick(x, y, t, **kw):
        fig.text(X(x), Y(y), t.upper(), fontsize=8, fontweight="bold", color=MUTED, **kw)

    def line_dot(x0, x1, y, p, fill_bar=True, size=55, mid=False):
        fig.add_artist(plt.Line2D([X(x0), X(x1)], [Y(y), Y(y)], color=TRACK, lw=0.8))
        xp = x0 + (x1 - x0) * p / 100
        if fill_bar:
            fig.add_artist(plt.Line2D([X(x0), X(xp)], [Y(y), Y(y)], color=INK, lw=2.2))
        if mid:
            xm = (x0 + x1) / 2
            fig.add_artist(plt.Line2D([X(xm), X(xm)], [Y(y - 0.07), Y(y + 0.07)], color="#9A9DA3", lw=0.8))
        ov.scatter([X(xp)], [Y(y)], s=size, color=_dot(p, a), edgecolor=INK, lw=1.2, zorder=5)

    # cabecera
    y = 0.45
    kick(L, y, f"Scouting profile · {m['league']} {m['season']}")
    fig.text(X(R), Y(y), handle.upper(), fontsize=8, fontweight="bold", color=MUTED, ha="right")
    hline(y + 0.14, c=INK, lw=1)
    y += 0.55
    fig.add_artist(plt.Line2D([X(L), X(L + 0.3)], [Y(y), Y(y)], color=a, lw=2))
    role_t = m["role"] + (f" · {m['roles'][0][0]}" if m["roles"] else "")
    fig.text(X(L + 0.4), Y(y), role_t.upper(), fontsize=9.5, fontweight="bold", color=a, va="center")
    name_size = 92 if len(m["player"]) <= 16 else 74 if len(m["player"]) <= 22 else 60
    fig.text(X(L - 0.03), Y(y + 1.05), m["player"], fontsize=name_size, fontfamily=BB, color=INK, va="baseline")
    fig.text(X(L), Y(y + 1.45), m["meta"], fontsize=12, color=INK2)
    C._img(fig, crest_fn(m["team_id"]), X(R - 0.6), Y(y + 0.75), 1.1, 1.1, W, H)
    y += 1.65
    # tira de cifras
    hline(y)
    hline(y + 0.85)
    cw = (R - L) / max(len(m["stats"]), 1)
    for i, (v, l) in enumerate(m["stats"]):
        x = L + i * cw
        fig.add_artist(plt.Line2D([X(x), X(x)], [Y(y), Y(y + 0.85)], color=LINE, lw=0.8))
        fig.text(X(x + 0.16), Y(y + 0.5), v, fontsize=28, fontfamily=BB, color=INK)
        fig.text(X(x + 0.16), Y(y + 0.72), l, fontsize=6.8, fontweight="bold", color=MUTED)
    y += 0.85 + 0.4
    top = y
    # key points
    kick(L, y, "Key points")
    yy = y + 0.2
    for i, (h, lines) in enumerate(pts):
        yy += 0.3
        fig.text(X(L), Y(yy + 0.02), f"{i + 1:02d}", fontsize=21, fontfamily=BB, color=a)
        fig.text(X(L + 0.5), Y(yy - 0.04), h + ".", fontsize=10.5, fontweight="bold", color=INK)
        for j, ln in enumerate(lines):
            fig.text(X(L + 0.5), Y(yy + 0.17 + 0.2 * j), ln, fontsize=9.6, color=INK2)
        yy += 0.04 + 0.2 * len(lines)
        hline(yy, L, L + colw, HAIR)
    # at a glance
    gx = L + colw + 0.5
    kick(gx, y, "At a glance")
    fig.text(X(gx - 0.02), Y(y + 1.15), f"P{m['overall']:.0f}", fontsize=70, fontfamily=BB, color=INK)
    fig.text(X(gx), Y(y + 1.42), f"Overall · {m['rank']}º of {m['n']} {m['short']}", fontsize=8.8, color=MUTED)
    if m["roles"]:
        nm, sc, rk = m["roles"][0]
        rx = gx + 2.2
        fig.add_artist(plt.Line2D([X(rx - 0.2), X(rx - 0.2)], [Y(y + 0.45), Y(y + 1.45)], color=LINE, lw=0.8))
        fig.text(X(rx), Y(y + 0.62), "BEST ROLE FIT", fontsize=7.5, fontweight="bold", color=MUTED)
        t = fig.text(X(rx), Y(y + 0.95), nm, fontsize=14, fontweight="bold", color=INK)
        fig.canvas.draw()
        bb = t.get_window_extent().transformed(fig.transFigure.inverted())
        fig.text(bb.x1 + X(0.08), Y(y + 0.95), f"{sc:.0f}", fontsize=14, fontweight="bold", color=a)
        nxt = " · ".join(f"{n_} {s_:.0f}" for n_, s_, _ in m["roles"][1:])
        fig.text(X(rx), Y(y + 1.2), f"{rk}º of {m['n']}" + (f" · next: {nxt}" if nxt else ""), fontsize=8.5,
                 color=MUTED)
    ay = y + 1.85
    for n_, v in m["areas"]:
        hline(ay - 0.19, gx, R, HAIR)
        fig.text(X(gx), Y(ay), n_, fontsize=10, fontweight="bold", color=INK, va="center")
        line_dot(gx + 1.45, R - 0.65, ay, v, fill_bar=False, size=80, mid=True)
        fig.text(X(R), Y(ay), f"P{v:.0f}", fontsize=19, fontfamily=BB, color=INK, va="center", ha="right")
        ay += 0.38
    fig.text(X(gx + 1.45), Y(ay - 0.05), "1", fontsize=7.5, color=MUTED)
    fig.text(X((gx + 1.45 + R - 0.65) / 2), Y(ay - 0.05), "50 = league middle", fontsize=7.5, color=MUTED,
             ha="center")
    fig.text(X(R - 0.65), Y(ay - 0.05), "99", fontsize=7.5, color=MUTED, ha="right")
    y = top + max(pts_h, glance_h) + 0.1
    hline(y)
    # percentiles
    y += 0.4
    kick(L, y, f"Percentiles · vs {m['sample']} {m['league']} {m['short']}, {m['minmin']}+ min")
    fig.text(X(R), Y(y), "Per 90 · filled dot = P80+, hollow = P30 or less · ↑ boosted / ↓ understated by "
             "team style", fontsize=7.5, color=MUTED, ha="right")
    ng = max(len(m["pillars"]), 1)
    gw = (R - L - 0.35 * (ng - 1)) / ng
    for i, g in enumerate(m["pillars"]):
        x0 = L + i * (gw + 0.35)
        yy = y + 0.45
        fig.text(X(x0), Y(yy), g["name"], fontsize=10.5, fontweight="bold", color=INK)
        fig.text(X(x0 + gw), Y(yy), f"P{g['p']:.0f}", fontsize=19, fontfamily=BB, color=INK, ha="right")
        hline(yy + 0.1, x0, x0 + gw, INK, 1)
        yy += 0.1
        for r in g["rows"]:
            lab = r["label"] if len(r["label"]) <= 26 else r["label"][:25] + "…"
            t = fig.text(X(x0), Y(yy + 0.2), lab, fontsize=8.6, color=INK)
            if r["flag"]:
                fig.canvas.draw()
                bb = t.get_window_extent().transformed(fig.transFigure.inverted())
                fig.text(bb.x1 + X(0.05), Y(yy + 0.2), r["flag"], fontsize=9, fontweight="bold", color=a)
            fig.text(X(x0 + gw), Y(yy + 0.2), r["value"], fontsize=8.3, color=MUTED, ha="right")
            line_dot(x0, x0 + gw - 0.45, yy + 0.33, r["p"])
            fig.text(X(x0 + gw), Y(yy + 0.33), f"P{r['p']:.0f}", fontsize=8.6, fontweight="bold", color=INK,
                     ha="right", va="center")
            yy += 0.44
            hline(yy, x0, x0 + gw, HAIR)
    y += perc_h
    hline(y - 0.15)
    if shm:
        kick(L, y + 0.25, "Shot map · non-penalty shots")
        ph_ = (108 - shm["low"]) / (72 / shot_w)
        sax = fig.add_axes([X(L), Y(y + 0.45 + ph_), shot_w / W, ph_ / H])
        C._half_pitch(sax)
        sax.set_ylim(shm["low"], 108)
        for hd, mk in ((False, "o"), (True, "D")):
            d = [q for q in shm["points"] if q["header"] == hd]
            for gl in (False, True):
                dd = [q for q in d if q["goal"] == gl]
                if not dd:
                    continue
                sz = [(30 + 800 * min(q["xg"], 1)) * (0.7 if hd else 1) for q in dd]
                sax.scatter([q["y"] for q in dd], [q["x"] for q in dd], s=sz, marker=mk,
                            facecolor=a if gl else "none", edgecolor=INK, lw=0.9, alpha=1 if gl else 0.75,
                            zorder=4 if gl else 3)
        sx_ = L + shot_w + 0.6
        yy = y + 0.45
        for lab, val in shm["stats"]:
            yy += 0.36
            fig.text(X(sx_), Y(yy), lab, fontsize=10, color=INK)
            fig.text(X(R), Y(yy), val, fontsize=18, fontfamily=BB, color=INK, ha="right")
            hline(yy + 0.12, sx_, R, HAIR)
        fig.text(X(sx_), Y(yy + 0.42), "Size = xG · filled = goal · diamond = header", fontsize=8, color=MUTED)
        y += shot_h
        hline(y - 0.15)
    # posiciones (campo de líneas)
    y += 0.25
    kick(L, y, "Positions")
    pw, ph = 2.1, 2.9
    ax = fig.add_axes([X(L), Y(y + 0.15 + ph), pw / W, ph / H])
    ax.set_xlim(0, 200)
    ax.set_ylim(276, 0)
    ax.axis("off")
    for art in (Rectangle((0.5, 0.5), 199, 275), Rectangle((50, 0.5), 100, 40), Rectangle((50, 235.5), 100, 40),
                Circle((100, 138), 24)):
        art.set(fill=False, ec=INK, lw=0.9)
        ax.add_patch(art)
    ax.plot([0, 200], [138, 138], color=INK, lw=0.9)
    br = m["positions"]
    main = max(br, key=br.get) if br else None
    for c, s in sorted(br.items(), key=lambda kv: kv[1]):
        x, yp = F._xy(c, 200, 276)
        big = c == main or s >= .15
        ax.add_patch(Circle((x, yp), 7 + 8 * s ** .5, fc=a if c == main else INK if big else PAPER, ec=INK, lw=1.1,
                            zorder=3))
        ax.text(x, yp, f"{s:.0%}", ha="center", va="center", fontsize=6.8, fontweight="bold",
                color="white" if big else INK, zorder=4)
    for j, ln_ in enumerate(textwrap.wrap(f"{m['pos_note']} Accent = main role.", 38)):
        fig.text(X(L), Y(y + ph + 0.42 + 0.16 * j), ln_, fontsize=7.5, color=MUTED)
    # contexto
    cx = L + 2.7
    cw_ = 3.75
    kick(cx, y, "Team context")
    yy = y + 0.15
    for lines in note_lines:
        yy += 0.22
        fig.text(X(cx), Y(yy), "—", fontsize=9.5, fontweight="bold", color=a)
        for j, ln in enumerate(lines):
            fig.text(X(cx + 0.25), Y(yy + 0.2 * j), ln, fontsize=8.8, color=INK2)
        yy += 0.2 * (len(lines) - 1) + 0.12
        hline(yy, cx, cx + cw_, HAIR)
    # similares
    sx = cx + cw_ + 0.45
    kick(sx, y, "Similar profiles")
    fig.text(X(R), Y(y), "similarity 0–100", fontsize=7.5, color=MUTED, ha="right")
    yy = y + 0.15
    for s in m["similar"]:
        yy += 0.42
        C._img(fig, crest_fn(s["team_id"]), X(sx + 0.15), Y(yy - 0.12), 0.26, 0.26, W, H)
        fig.text(X(sx + 0.4), Y(yy - 0.17), s["name"], fontsize=9.6, fontweight="bold", color=INK)
        sub = s["sub"] if len(s["sub"]) <= 34 else s["sub"][:33] + "…"
        fig.text(X(sx + 0.4), Y(yy + 0.01), sub, fontsize=7.6, color=MUTED)
        x1 = R - 0.4
        fig.add_artist(plt.Line2D([X(x1 - 0.7), X(x1)], [Y(yy - 0.1), Y(yy - 0.1)], color=TRACK, lw=0.8))
        fig.add_artist(plt.Line2D([X(x1 - 0.7), X(x1 - 0.7 + 0.7 * s["v"] / 100)], [Y(yy - 0.1), Y(yy - 0.1)],
                                  color=INK, lw=2.2))
        fig.text(X(R), Y(yy - 0.1), f"{s['v']:.0f}", fontsize=16, fontfamily=BB, color=INK, ha="right",
                 va="center")
        hline(yy + 0.1, sx, R, HAIR)
    # pie
    hline(H - 0.42, c=INK, lw=1)
    adj = " · defensive actions possession-adjusted" if m["padj"] else ""
    fig.text(X(L), Y(H - 0.22), f"Data: FotMob, {m['updated']} · per 90 unless stated{adj} · "
             f"Made with Python & matplotlib", fontsize=7.5, color=MUTED)
    fig.text(X(R), Y(H - 0.22), handle, fontsize=9, fontweight="bold", color=INK, ha="right")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=PAPER, dpi=150)
    plt.close(fig)
    return buf.getvalue()
