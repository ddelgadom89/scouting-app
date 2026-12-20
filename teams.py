"""Pestaña «Equipos»: estilo de un equipo, sus métricas de FotMob y los jugadores que mejor encajan."""
import html

import numpy as np
import pandas as pd

import data as D
import style as S

GREEN, YELLOW, ORANGE, INK, MUTED = "#2DB57A", "#E9C84A", "#F08A5D", "#1F2A37", "#7A8594"

# ---------------------------------------------------------------------------
# Métricas de equipo de FotMob: (etiqueta, columna, tipo, mayor = mejor, grupo)
# tipo: pm = ya viene por partido · tot = total de la temporada, se pasa a por partido · keep = total tal cual
TEAM_METRICS = [
    ("Possession %", "possession_percentage", "pm", True, "Control"),
    ("Accurate passes", "accurate_pass", "pm", True, "Control"),
    ("Accurate long balls", "accurate_long_balls", "pm", True, "Control"),
    ("Touches in opp. box", "touches_in_opp_box", "tot", True, "Attack"),
    ("xG", "expected_goals", "tot", True, "Attack"),
    ("Goals", "goals_match", "pm", True, "Attack"),
    ("Big chances", "big_chance", "tot", True, "Attack"),
    ("Shots on target", "ontarget_scoring_att", "pm", True, "Attack"),
    ("Accurate crosses", "accurate_cross", "pm", True, "Attack"),
    ("Set-piece goals (season)", "set_piece_goals", "keep", True, "Attack"),
    ("Possession won, final third", "poss_won_att_3rd", "pm", True, "Pressing"),
    ("Tackles", "total_tackle", "pm", True, "Defence"),
    ("Interceptions", "interception", "pm", True, "Defence"),
    ("xG against", "expected_goals_conceded", "tot", False, "Defence"),
    ("Goals conceded", "goals_conceded_match", "pm", False, "Defence"),
    ("Clean sheets (season)", "clean_sheet", "keep", True, "Defence"),
]


def team_table(league):
    """Métricas por partido de todos los equipos de la liga (FotMob) -> (valores, rankings 1 = mejor)."""
    t = D._read(D.LEAGUES.get(league, {}).get("teams"))
    if t is None or t.empty:
        return None, None
    t = t.drop_duplicates("team_id").set_index("team")
    m = t["matches"].replace(0, np.nan) if "matches" in t else 1
    vals, ranks = {}, {}
    for lab, col, kind, hib, _ in TEAM_METRICS:
        if col not in t or t[col].notna().sum() < 3:
            continue
        v = pd.to_numeric(t[col], errors="coerce")
        v = v / m if kind == "tot" else v
        vals[lab] = v
        ranks[lab] = v.rank(ascending=not hib, method="min")
    return pd.DataFrame(vals), pd.DataFrame(ranks)


def fotmob_style(league):
    """Si no hay CSV de estilo: rankings aproximados con los datos de equipo de FotMob (métricas × equipos)."""
    t = D._read(D.LEAGUES.get(league, {}).get("teams"))
    if t is None or t.empty:
        return None
    t = t.drop_duplicates("team_id").set_index("team")
    m = t["matches"].replace(0, np.nan) if "matches" in t else 1
    g = lambda c: pd.to_numeric(t[c], errors="coerce") if c in t else None  # noqa: E731
    rows = {
        "Possession": (g("possession_percentage"), True),
        "Box touches": (g("touches_in_opp_box") / m if g("touches_in_opp_box") is not None else None, True),
        "Long-ball share": (g("accurate_long_balls") / g("accurate_pass")
                            if g("accurate_long_balls") is not None and g("accurate_pass") is not None else None, True),
        "Possession won high": (g("poss_won_att_3rd"), True),
        "Crosses": (g("accurate_cross"), True),
        "Set-piece goals": (g("set_piece_goals"), True),
        "Goals": (g("goals_match"), True),
        "xG": (g("expected_goals") / m if g("expected_goals") is not None else None, True),
        "Goals conceded": (g("goals_conceded_match"), False),
        "xG against": (g("expected_goals_conceded") / m if g("expected_goals_conceded") is not None else None, False),
    }
    out = {k: v.rank(ascending=not hib, method="min") for k, (v, hib) in rows.items()
           if v is not None and v.notna().sum() >= 3}
    return pd.DataFrame(out).T if out else None


# ---------------------------------------------------------------------------
# Encaje: rasgos de estilo (de los rankings) -> qué métricas pide al jugador de cada posición
# rasgo: (nombre, filas del CSV que lo miden, invertir, {pool: {métrica: peso}})
_ATT = {"W", "CAM", "ST"}
DIMS = [
    ("Possession", {"possession", "field tilt"}, False,
     {**{p: {"passes": .45, "passpct": .35, "drib": .2} for p in ("CAM", "W", "FB", "DM")},
      "CB": {"passes": .5, "passpct": .5}, "ST": {"passpct": .5, "box": .5}, "GK": {"gkpass": 1}}),
    ("Direct play", {"vertical tendency", "long-ball share"}, False,
     {**{p: {"long": .5, "drib": .25, "chances": .25} for p in ("CAM", "DM", "FB", "CB")},
      "W": {"drib": .5, "chances": .25, "xa": .25}, "ST": {"box": .4, "xg": .3, "shots": .3}}),
    ("Patient build-up", {"vertical tendency", "long-ball share"}, True,
     {**{p: {"passpct": .6, "passes": .4} for p in ("CAM", "DM", "FB", "CB", "W")}, "GK": {"gkpass": 1}}),
    ("High press", {"ppda", "high recoveries", "possession won high"}, False,
     {**{p: {"poss3": .5, "recov": .25, "tackles": .25} for p in ("CAM", "W", "ST", "DM", "FB")},
      "CB": {"inter": .4, "tackles": .3, "recov": .3}, "GK": {"sweeper": 1}}),
    ("Deep block", {"possession"}, True,
     {**{p: {"tackles": .3, "inter": .3, "clear": .2, "blocks": .2} for p in ("CB", "FB", "DM")},
      "CAM": {"tackles": .4, "recov": .4, "inter": .2}, "W": {"drib": .5, "recov": .5},
      "ST": {"xg": .5, "shots": .5}, "GK": {"savepct": .5, "saves": .5}}),
    ("Crossing", {"xg within 5s of crosses", "crosses"}, False,
     {"ST": {"box": .5, "xg": .5}, "W": {"chances": .5, "xa": .5}, "FB": {"chances": .5, "xa": .5},
      "CAM": {"chances": .5, "xa": .5}, "GK": {"claims": 1}}),
    ("Set pieces", {"xg within 15s of set pieces", "set-piece goals"}, False,
     {"ST": {"sp_xg": .35, "hdr_xg": .25, "hdr_goals": .2, "height": .2},
      "CB": {"sp_xg": .35, "hdr_xg": .25, "hdr_goals": .2, "height": .2}, "GK": {"claims": 1}}),
]
# carencias: rasgos donde el equipo está en la mitad baja -> lo que debería aportar el fichaje
NEEDS = [
    ("Goals", {"goals", "open play xg", "xg"}, True,
     {"ST": {"xg": .4, "goals": .3, "shots": .3}, "W": {"xg": .4, "goals": .3, "shots": .3},
      "CAM": {"xg": .4, "goals": .3, "shots": .3}}),
    ("Chance creation", {"xt difference", "open play xg", "box touches", "field tilt"}, True,
     {**{p: {"xa": .4, "chances": .3, "bigch": .3} for p in ("CAM", "W", "FB", "ST")},
      "DM": {"long": .5, "chances": .5}}),
    ("Defending", {"open play xga", "goals conceded", "xg against"}, True,
     {**{p: {"tackles": .3, "inter": .3, "recov": .2, "clear": .2} for p in ("CB", "FB", "DM")},
      "GK": {"gp": .5, "savepct": .5}}),
]
DIM_ES = {"Possession": "Posesión", "Direct play": "Juego directo", "Patient build-up": "Salida paciente",
          "High press": "Presión alta", "Deep block": "Bloque bajo", "Crossing": "Centros",
          "Set pieces": "Balón parado", "Goals": "Gol (carencia)", "Chance creation": "Creación (carencia)",
          "Defending": "Defensa (carencia)"}


def _trait(style, col, rows, invert):
    """Intensidad del rasgo 0–1 según los rankings (1 = primero de la liga)."""
    idx = [i for i in style.index if i.strip().lower() in rows]
    r = pd.to_numeric(style.loc[idx, col], errors="coerce").dropna() if idx else pd.Series(dtype=float)
    if r.empty:
        return None
    n = max(style.shape[1], int(style.max().max()))
    s = float(((n - r) / (n - 1)).mean())
    return 1 - s if invert else s


def team_needs(style, col, pool, needs=False):
    """Rasgos activos del equipo para esa posición: [(nombre, intensidad 0–1, peso, {métrica: peso})]."""
    out = []
    for name, rows, inv, wmap in DIMS + (NEEDS if needs else []):
        if pool not in wmap:
            continue
        t = _trait(style, col, rows, inv)
        if t is None:
            continue
        w = max(0.0, t - 0.5) * 2
        if w > 0.05:
            out.append((name, t, w, wmap[pool]))
    return sorted(out, key=lambda x: -x[2])


def candidates(df, pool, minmin, target_league, active, w_fit=0.6, exclude_team=None, leagues=None):
    """Puntúa a los jugadores de esa posición en todas las ligas: encaje con el estilo + nivel ajustado."""
    s_target = D.LEAGUE_STRENGTH.get(target_league, 0.7)
    frames = []
    for lg in leagues or sorted(df["league"].unique()):
        pdf = D.league_pool(df, lg, pool, minmin)
        if len(pdf) < 8:
            continue
        an = D.analyze(pdf, pool)
        pct = an["pct"].copy()
        if "height" in pdf:
            pct["height"] = pdf["height"].rank(pct=True) * 100
        for k in D.SHOT_KEYS:  # del mapa de tiros (si el repo ya lo tiene)
            if k in pdf and pdf[k].notna().sum() >= 8 and pdf[k].nunique() > 1:
                pct[k] = pdf[k].rank(pct=True) * 100
        out = pd.DataFrame(index=pdf.index)
        tot = 0.0
        fit = pd.Series(0.0, index=pdf.index)
        for name, _, w, metrics in active:
            ks = {k: v for k, v in metrics.items() if k in pct and pct[k].notna().any()}
            if not ks:
                continue
            sc = sum(pct[k].fillna(50) * v for k, v in ks.items()) / sum(ks.values())
            out[name] = sc
            fit += w * sc
            tot += w
        out["Encaje"] = fit / tot if tot else 50.0
        adj = an["zr"] + 10 * D.LEVEL_K * (D.LEAGUE_STRENGTH.get(lg, 0.6) - s_target)
        out["Nivel"] = ((adj - 30) / 45 * 100).clip(0, 100)  # 30 -> 0, 75 -> 100
        out["Z-Rating"] = an["zr"]
        frames.append(out)
    if not frames:
        return pd.DataFrame()
    res = pd.concat(frames)
    res["Score"] = w_fit * res["Encaje"] + (1 - w_fit) * res["Nivel"]
    extra = [c for c in ("hdr_goals_tot", "sp_goals_tot", "hdr_xg_tot", "sp_xg_tot") if c in df]
    res = res.join(df[["player", "team", "league", "age", "market_value", "minutes", "team_id"] + extra])
    if exclude_team is not None:
        res = res[~((res["league"] == target_league) & (res["team"] == exclude_team))]
    return res.sort_values("Score", ascending=False)


# ---------------------------------------------------------------------------
# HTML
def chips(tags):
    return "".join(f'<span style="display:inline-block; background:#E8F6EF; color:#1C7A52; border-radius:14px; '
                   f'padding:3px 11px; margin:0 6px 6px 0; font-size:12.5px; font-weight:700">{html.escape(t)}</span>'
                   for t in tags)


def header(team, league, logo_url, tags, source):
    img = f'<img src="{logo_url}">' if logo_url else ""
    return (f'<div class="fx-head">{img}<div><div class="fx-name">{html.escape(team)}</div>'
            f'<div class="fx-sub">{html.escape(league)} · style from {html.escape(source)}</div>'
            f'<div style="margin-top:10px">{chips(tags).replace("#E8F6EF", "rgba(255,255,255,.14)").replace("#1C7A52", "white")}'
            f'</div></div></div>')


def metrics_card(vals, ranks, team):
    if vals is None or team not in vals.index:
        return None
    n = len(vals)
    rows, last = "", None
    order = sorted(TEAM_METRICS, key=lambda x: ["Control", "Attack", "Pressing", "Defence"].index(x[4]))
    for lab, _, kind, _, grp in order:
        if lab not in vals:
            continue
        v, r = vals.loc[team, lab], ranks.loc[team, lab]
        if pd.isna(v):
            continue
        if grp != last:
            rows += (f'<div style="font-size:10.5px; letter-spacing:.08em; color:{MUTED}; font-weight:800; '
                     f'margin:12px 0 2px">{grp.upper()}</div>')
            last = grp
        avg = vals[lab].mean()
        fmt = (lambda x: f"{x:.1f}%") if "%" in lab else (lambda x: f"{x:.0f}") if kind == "keep" or abs(avg) >= 50 \
            else (lambda x: f"{x:.2f}") if abs(avg) < 5 else (lambda x: f"{x:.1f}")
        score = (n - r + 1) / n * 100
        c = GREEN if r <= n / 3 else YELLOW if r <= 2 * n / 3 else ORANGE
        rows += (f'<div style="display:flex; align-items:center; gap:12px; padding:5px 0; border-bottom:1px solid #EEF0F3">'
                 f'<div style="width:210px; font-size:13.5px; color:{INK}">{html.escape(lab)}</div>'
                 f'<div style="width:58px; text-align:right; font-size:13.5px; font-weight:700; color:{INK}">{fmt(v)}</div>'
                 f'<div style="width:62px; text-align:right; font-size:11.5px; color:{MUTED}">avg {fmt(avg)}</div>'
                 f'<div class="fx-bar" style="height:9px"><div style="width:{score:.0f}%; background:{c}"></div></div>'
                 f'<div style="width:52px; text-align:right; font-size:13px; font-weight:800; color:{INK}">'
                 f'{int(r)}º<span style="color:{MUTED}; font-weight:400">/{n}</span></div></div>')
    return (f'<div class="fx-card"><div class="fx-title">TEAM METRICS · FOTMOB</div>{rows}'
            f'<div class="fx-note">Per match unless stated. avg = league average. 1º = best in the league '
            f'(for xG against and goals conceded, 1º = fewest).</div></div>')


def strengths_card(style, col):
    n = max(style.shape[1], int(style.max().max()))
    r = pd.to_numeric(style[col], errors="coerce").dropna()
    # métricas de estilo (no son ni buenas ni malas): fuera de fortalezas y carencias
    neutral = ("opponent", "vertical tendency", "long-ball share")
    r = r[~r.index.str.lower().str.contains("|".join(neutral))]
    top, bot = r.sort_values().head(4), r.sort_values().tail(4)[::-1]
    li = lambda s, c: "".join(f'<div style="display:flex; justify-content:space-between; padding:5px 0; '  # noqa: E731
                              f'border-bottom:1px solid #EEF0F3; font-size:13.5px; color:{INK}"><span>{html.escape(m)}'
                              f'</span><b style="color:{c}">{int(v)}º/{n}</b></div>' for m, v in s.items())
    return (f'<div class="fx-card"><div class="fx-title">STRENGTHS</div>{li(top, GREEN)}'
            f'<div class="fx-title" style="margin-top:18px">WEAKNESSES</div>{li(bot, ORANGE)}</div>')


def needs_card(active, pool, team):
    if not active:
        return (f'<div class="fx-card"><div class="fx-title">WHAT THEY ASK OF {D.POOL_SHORT[pool].upper()}'
                f'</div><div class="fx-note">No style trait stands out: the ranking '
                f'falls back to level.</div></div>')
    rows = ""
    for name, t, w, metrics in active:
        mets = ", ".join("Height" if k == "height" else D.SHOT_LABEL.get(k) or D.LABEL.get(k, k) for k in metrics)
        rows += (f'<div style="padding:7px 0; border-bottom:1px solid #EEF0F3">'
                 f'<div style="display:flex; align-items:center; gap:12px">'
                 f'<div style="width:150px; font-size:14px; font-weight:700; color:{INK}">{html.escape(name)}</div>'
                 f'<div class="fx-bar" style="height:9px"><div style="width:{w * 100:.0f}%; background:{GREEN}"></div></div>'
                 f'<div style="width:40px; text-align:right; font-size:12.5px; color:{MUTED}">{w * 100:.0f}%</div></div>'
                 f'<div style="font-size:12px; color:{MUTED}; margin-top:2px">{html.escape(mets)}</div></div>')
    return (f'<div class="fx-card"><div class="fx-title">WHAT THEY ASK OF {D.POOL_SHORT[pool].upper()}</div>{rows}'
            f'<div class="fx-note">Weight = how far above the league median the team is in that trait. '
            f'Only traits above the median count.</div></div>')


# ---------------------------------------------------------------------------
# Al revés: para un jugador, ¿en qué equipos encaja mejor? (estilo + formación)
NEAR = {"W": {"AM", "FB"}, "AM": {"W", "CM"}, "CM": {"DM", "AM"}, "DM": {"CM", "CB"},
        "FB": {"W", "CB"}, "CB": {"DM", "FB"}, "ST": {"AM", "W"}, "GK": set()}
ROLE_ES = {"GK": "portero", "CB": "central", "FB": "lateral / carrilero", "DM": "pivote", "CM": "interior",
           "AM": "mediapunta", "W": "extremo", "ST": "delantero"}


def formation_roles(form):
    """'4-2-3-1' -> {'GK','CB','FB','DM','CM','AM','W','ST'} (papeles que existen en ese dibujo)."""
    try:
        ln = [int(x) for x in str(form).split("-")]
    except ValueError:
        return None
    if len(ln) < 3:
        return None
    back, mids, st_ = ln[0], ln[1:-1], ln[-1]
    roles = {"GK", "CB", "FB", "ST"}
    for i, n in enumerate(mids):
        deep = i == 0
        if deep:
            roles |= {1: {"DM"}, 2: {"DM", "CM"}, 3: {"DM", "CM"}, 4: {"CM", "W"} if back >= 4 else {"CM", "DM"},
                      5: {"CM", "DM"}}.get(n, {"CM"})
        else:
            roles |= {1: {"AM"}, 2: {"AM"}, 3: {"AM", "W"}, 4: {"W", "CM"}}.get(n, {"AM"})
    if st_ >= 3:
        roles.add("W")
    return roles


def formation_fit(role, form):
    rs = formation_roles(form)
    if not rs or role not in NEAR:
        return 60.0, "sin dato"
    if role in rs:
        return 100.0, f"usa {ROLE_ES[role]}"
    if NEAR[role] & rs:
        return 65.0, f"sin {ROLE_ES[role]} puro"
    return 25.0, f"sin {ROLE_ES[role]}"


def player_fit(p, ppct, pool, df, styles, leagues, needs=False, w_form=0.3, w_lvl=0.2):
    """p: fila del jugador; ppct: sus percentiles (Series métrica -> P en su liga y posición)."""
    s_own = D.LEAGUE_STRENGTH.get(p["league"], 0.6)
    teams_all = df.groupby(["league", "team"]).agg(team_id=("team_id", "first"), formation=("formation", "first"))
    rows = []
    for lg in leagues:
        sty = styles.get(lg)
        src = "CSV"
        if sty is None:
            sty, src = fotmob_style(lg), "FotMob"
        if sty is None or lg not in teams_all.index.get_level_values(0):
            continue
        tl = teams_all.loc[lg]
        for col in sty.columns:
            fm = S.match_team(col, tl.index)
            if fm is None:
                continue
            active = team_needs(sty, col, pool, needs)
            tot, fit, why = 0.0, 0.0, []
            for name, _, w, metrics in active:
                ks = {k: v for k, v in metrics.items() if k in ppct and pd.notna(ppct[k])}
                if not ks:
                    continue
                sc = sum(ppct[k] * v for k, v in ks.items()) / sum(ks.values())
                fit += w * sc
                tot += w
                why.append((w * sc, f"{DIM_ES.get(name, name)} P{sc:.0f}"))
            style_fit = fit / tot if tot else 50.0
            form = tl.loc[fm, "formation"]
            ffit, fnote = formation_fit(p.get("role"), form)
            adj = p["_zr"] + 10 * D.LEVEL_K * (s_own - D.LEAGUE_STRENGTH.get(lg, 0.6))
            real = float(np.clip(100 - 3 * abs(adj - 55), 0, 100))  # 55 = titular sólido en esa liga
            rows.append(dict(team=fm, league=lg, team_id=tl.loc[fm, "team_id"],
                             formation=form if isinstance(form, str) else "–",
                             score=(1 - w_form - w_lvl) * style_fit + w_form * ffit + w_lvl * real,
                             style=style_fit, form_fit=ffit, form_note=fnote, level=float(adj), real=real,
                             why=" · ".join(t for _, t in sorted(why, reverse=True)[:3]), src=src,
                             current=(lg == p["league"] and fm == p["team"])))
    return pd.DataFrame(rows).sort_values(["score", "style"], ascending=False) if rows else pd.DataFrame()


def fit_cards(top, crest_url):
    out = ""
    for i, r in enumerate(top.itertuples(), 1):
        out += (f'<div style="flex:1 1 230px; border-top:2px solid {INK}; padding:12px 2px 4px">'
                f'<div style="display:flex; align-items:center; gap:10px">'
                f'<span style="font-family:\'Bebas Neue\',sans-serif; font-size:30px; color:#C8102E">{i:02d}</span>'
                f'<img src="{crest_url(r.team_id)}" style="width:30px; height:30px; object-fit:contain">'
                f'<div><div style="font-weight:700; font-size:15px; color:{INK}">{html.escape(r.team)}</div>'
                f'<div style="font-size:12px; color:#5C5F66">{html.escape(r.league)} · {html.escape(r.formation)}</div>'
                f'</div><span style="margin-left:auto; font-family:\'Bebas Neue\',sans-serif; font-size:34px; '
                f'color:{INK}">{r.score:.0f}</span></div>'
                f'<div style="font-size:12.5px; color:#3A3D44; margin-top:8px; line-height:1.45">'
                f'{html.escape(r.why or "No marked style traits for this position")}<br>'
                f'<span style="color:#5C5F66">Formation: {html.escape(r.form_note)}</span></div></div>')
    return f'<div style="display:flex; flex-wrap:wrap; gap:26px; margin:6px 0 16px">{out}</div>'


# ---------------------------------------------------------------------------
# Versión minimalista (misma línea que la ficha): una sola hoja para el equipo
PAPER, INK2, MUTED2, LINE, HAIR, TRACK = "#FAFAF7", "#3A3D44", "#5C5F66", "#DCDCD5", "#E8E8E2", "#CFCFC7"
_CSS = f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Inter:wght@400;500;600;700&display=swap');
.tm {{background:{PAPER}; color:{INK}; font-family:Inter,system-ui,sans-serif; padding:34px 40px 24px;
      border:1px solid {LINE}; border-radius:4px;}}
.tm * {{box-sizing:border-box;}}
.tm .k {{font-size:11.5px; letter-spacing:.14em; font-weight:600; color:{MUTED2}; text-transform:uppercase;}}
.tm .bb {{font-family:'Bebas Neue',sans-serif; font-weight:400; line-height:1;}}
.tm .row {{display:flex; align-items:center; gap:12px; padding:7px 0; border-bottom:1px solid {HAIR}; font-size:13px;}}
.tm .line {{position:relative; height:12px; flex:1; min-width:60px;}}
.tm .line .t {{position:absolute; left:0; right:0; top:6px; height:1px; background:{TRACK};}}
.tm .line .f {{position:absolute; left:0; top:5px; height:3px; background:{INK};}}
.tm .line .d {{position:absolute; top:2px; width:10px; height:10px; margin-left:-5px; border-radius:50%;
               border:1.5px solid {INK};}}
.tm .g2 {{display:grid; grid-template-columns:repeat(auto-fit,minmax(340px,1fr)); gap:44px;}}
</style>"""


def _rank_row(label, r, n, accent, value="", avg=""):
    pos = (n - r) / max(n - 1, 1) * 100
    dot = accent if r <= n / 3 else PAPER if r > 2 * n / 3 else INK
    val = (f'<span style="width:56px; text-align:right; font-weight:700">{html.escape(value)}</span>'
           f'<span style="width:62px; text-align:right; font-size:11px; color:{MUTED2}">avg {html.escape(avg)}</span>'
           if value else "")
    return (f'<div class="row"><span style="width:170px">{html.escape(label)}</span>{val}<div class="line">'
            f'<div class="t"></div><div class="f" style="width:{pos:.0f}%"></div>'
            f'<div class="d" style="left:{pos:.0f}%; background:{dot}"></div></div>'
            f'<span style="width:50px; text-align:right; font-weight:700">{int(r)}º<span style="color:{MUTED2}; '
            f'font-weight:400">/{n}</span></span></div>')


def team_sheet(sty, col, league, logo, source, vals, ranks, fm_team, accent, note=""):
    n = int(max(sty.shape[1], sty.max().max()))
    tags = S.tags(sty, col)
    # estilo agrupado
    order = sorted(sty.index, key=lambda m: [g for g, _ in S.GROUPS + [("Other", [])]].index(S._group(m)))
    left, last = "", None
    for m in order:
        r = sty.loc[m, col]
        if pd.isna(r):
            continue
        g = S._group(m)
        if g != last:
            left += f'<div class="k" style="font-size:10px; margin:16px 0 2px">{g}</div>'
            last = g
        left += _rank_row(m, r, n, accent)
    # fortalezas / carencias (sin métricas de estilo neutras; solo mitad alta / mitad baja)
    rr = pd.to_numeric(sty[col], errors="coerce").dropna()
    rr = rr[~rr.index.str.lower().str.contains("opponent|vertical tendency|long-ball share")]
    top = rr[rr <= n / 2].sort_values().head(4)
    bot = rr[rr > n / 2].sort_values(ascending=False).head(4)
    li = lambda s, c: "".join(f'<div class="row" style="justify-content:space-between"><span>{html.escape(m)}</span>'  # noqa
                              f'<b style="color:{c}">{int(v)}º/{n}</b></div>' for m, v in s.items()) or \
        f'<div class="row" style="color:{MUTED2}">None stands out</div>'
    sw = (f'<div style="display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:26px">'
          f'<div><div class="k" style="margin-bottom:4px">Strengths</div>{li(top, accent)}</div>'
          f'<div><div class="k" style="margin-bottom:4px">Weaknesses</div>{li(bot, INK)}</div></div>')
    # métricas FotMob
    mets = ""
    if vals is not None and fm_team in vals.index:
        nn, last = len(vals), None
        ordm = sorted(TEAM_METRICS, key=lambda x: ["Control", "Attack", "Pressing", "Defence"].index(x[4]))
        for lab, _, kind, _, grp in ordm:
            if lab not in vals or pd.isna(vals.loc[fm_team, lab]):
                continue
            if grp != last:
                mets += f'<div class="k" style="font-size:10px; margin:16px 0 2px">{grp}</div>'
                last = grp
            v, avg = vals.loc[fm_team, lab], vals[lab].mean()
            fmt = (lambda x: f"{x:.1f}%") if "%" in lab else (lambda x: f"{x:.0f}") \
                if kind == "keep" or abs(avg) >= 50 else (lambda x: f"{x:.2f}") if abs(avg) < 5 else (lambda x: f"{x:.1f}")
            mets += _rank_row(lab, ranks.loc[fm_team, lab], nn, accent, fmt(v), fmt(avg))
        mets = (f'<div style="margin-top:26px"><div class="k">Team metrics · FotMob, per match</div>{mets}</div>')
    img = f'<img src="{logo}" style="width:88px; height:88px; object-fit:contain; flex:none">' if logo else ""
    tagline = " · ".join(tags) if tags else "No marked style traits"
    return _CSS + f"""<div class="tm">
<div class="k" style="display:flex; justify-content:space-between; padding-bottom:12px; border-bottom:1px solid {INK}">
<span>Team profile · {html.escape(league)}</span><span>Style from {html.escape(source)}</span></div>
<div style="display:flex; justify-content:space-between; align-items:flex-end; gap:20px; padding:24px 0 22px;
border-bottom:1px solid {LINE}"><div>
<div style="display:flex; align-items:center; gap:10px; font-size:12.5px; font-weight:600; letter-spacing:.1em;
color:{accent}; text-transform:uppercase"><span style="width:26px; height:2px; background:{accent}"></span>
{html.escape(tagline)}</div>
<div class="bb" style="font-size:clamp(48px,7vw,96px); line-height:.9; margin-top:10px">{html.escape(col)}</div></div>
{img}</div>
<div class="g2" style="padding-top:20px">
<div><div class="k">Style · league rank</div>{left}</div>
<div>{sw}{mets}</div></div>
<div style="margin-top:22px; padding-top:10px; border-top:1px solid {INK}; font-size:11.5px; color:{MUTED2}">
{html.escape(note or "1º = highest in the league (for goals and xG conceded, 1º = fewest). Filled dot = top third, hollow = bottom third.")}
</div></div>"""


def needs_sheet(active, pool, accent):
    rows = ""
    for name, t, w, metrics in active:
        mets = ", ".join("Height" if k == "height" else D.SHOT_LABEL.get(k) or D.LABEL.get(k, k) for k in metrics)
        rows += (f'<div class="row" style="flex-wrap:wrap"><b style="width:170px">{html.escape(name)}</b>'
                 f'<div class="line"><div class="t"></div><div class="f" style="width:{w * 100:.0f}%; '
                 f'background:{accent}"></div></div><span style="width:44px; text-align:right">{w * 100:.0f}%</span>'
                 f'<div style="flex-basis:100%; font-size:11.5px; color:{MUTED2}; margin-top:2px">{html.escape(mets)}'
                 f'</div></div>')
    if not rows:
        rows = f'<div class="row" style="color:{MUTED2}">No style trait stands out: the ranking falls back to level.</div>'
    return _CSS + (f'<div class="tm" style="padding:24px 40px 18px"><div class="k" style="padding-bottom:8px; '
                   f'border-bottom:1px solid {INK}">What they ask of {D.POOL_SHORT[pool]}</div>{rows}'
                   f'<div style="font-size:11.5px; color:{MUTED2}; margin-top:10px">Weight = how far above the league '
                   f'median the team is in that trait. Only traits above the median count.</div></div>')


# ---------------------------------------------------------------------------
# Datos extra por equipo a partir de los CSV que ya genera el repo: tiros, alineaciones y posiciones
# (etiqueta, columna, ¿más alto = mejor?, grupo, formato)
EXTRA_METRICS = [
    ("xG per shot", "xg_shot", True, "Shot quality", "{:.3f}"),
    ("xG per shot against", "xg_shot_a", False, "Shot quality", "{:.3f}"),
    ("Shots from inside the box", "box_share", True, "Shot quality", "{:.0f}%"),
    ("Shots conceded inside the box", "box_share_a", False, "Shot quality", "{:.0f}%"),
    ("Set-piece xG for, per match", "sp_xg", True, "Shot quality", "{:.2f}"),
    ("Set-piece xG against, per match", "sp_xg_a", False, "Shot quality", "{:.2f}"),
    ("Goals minus xG (non-pen.)", "g_xg", True, "Finishing & goalkeeping", "{:+.1f}"),
    ("xG against minus goals conceded", "xga_g", True, "Finishing & goalkeeping", "{:+.1f}"),
    ("XI continuity (starters kept)", "cont", True, "Squad", "{:.1f}"),
    ("Core players (80% of XI minutes)", "core", False, "Squad", "{:.0f}"),
    ("Average age, by minutes", "age_w", False, "Squad", "{:.1f}"),
    ("Minutes to U23 players", "u23", True, "Squad", "{:.0f}%"),
]
EXTRA_NOTE = {"Average age, by minutes": "1º = youngest", "Core players (80% of XI minutes)": "1º = fewest"}


def team_extras(league):
    """-> (vals, ranks, info) por team_id, o (None, None, None) si no hay alineaciones/tiros."""
    cfg = D.LEAGUES.get(league, {})
    if not cfg.get("lineups"):
        return None, None, None
    out, info = {}, {}
    lu = D._read(f"{cfg['lineups']}/lineups.csv")
    if lu is not None and "league" in lu:
        lu = lu[lu["league"] == cfg["lkey"]].dropna(subset=["team_id", "player_id"]).copy()
        lu["team_id"] = lu["team_id"].astype(int)
        lu["player_id"] = lu["player_id"].astype(int)
        lu["minutes"] = pd.to_numeric(lu["minutes"], errors="coerce").fillna(0)
        lu["date"] = pd.to_datetime(lu["date"], errors="coerce")
        pos = D._read(cfg.get("positions"))
        if pos is not None and "birth_date" in pos:
            bd = pos.drop_duplicates("player_id").set_index("player_id")["birth_date"]
            lu["age"] = (lu["date"] - pd.to_datetime(lu["player_id"].map(bd), errors="coerce")).dt.days / 365.25
        for tid, g in lu.groupby("team_id"):
            r = {}
            mins = g.groupby("player_id")["minutes"].sum().sort_values(ascending=False)
            r["core"] = int((mins.cumsum() / mins.sum() < 0.8).sum() + 1) if mins.sum() else np.nan
            xi = [set(x["player_id"]) for _, x in g.sort_values("date").groupby("match_id", sort=False)]
            r["cont"] = np.mean([len(a & b) for a, b in zip(xi, xi[1:])]) if len(xi) > 1 else np.nan
            if "age" in g and g["age"].notna().sum() > len(g) * 0.6:
                ga = g.dropna(subset=["age"])
                r["age_w"] = np.average(ga["age"], weights=ga["minutes"].clip(lower=1))
                r["u23"] = ga.loc[ga["age"] < 23, "minutes"].sum() / ga["minutes"].sum() * 100
            out[tid] = r
            fm = g["formation"].dropna().value_counts() if "formation" in g else pd.Series(dtype=int)
            info[tid] = dict(team=g["team"].iloc[0], matches=g["match_id"].nunique(),
                             formation=fm.index[0] if len(fm) else "",
                             form_share=fm.iloc[0] / fm.sum() if len(fm) else np.nan)
    sh = D.load_shots(league)
    if sh is not None:
        sh = sh.dropna(subset=["team_id"]).copy()
        sh["team_id"] = sh["team_id"].astype(int)
        sh["box"] = (sh["x"] >= 105 - 16.5) & sh["y"].between(34 - 20.16, 34 + 20.16)
        npn = sh[~sh["penalty"]]
        for tid in set(sh["team_id"]) | set(sh["opp_id"].dropna().astype(int)):
            f, a = npn[npn["team_id"] == tid], npn[npn["opp_id"] == tid]
            m = sh.loc[(sh["team_id"] == tid) | (sh["opp_id"] == tid), "match_id"].nunique() or np.nan
            r = out.setdefault(tid, {})
            r["xg_shot"] = f["xg"].mean() if len(f) else np.nan
            r["xg_shot_a"] = a["xg"].mean() if len(a) else np.nan
            r["box_share"] = f["box"].mean() * 100 if len(f) else np.nan
            r["box_share_a"] = a["box"].mean() * 100 if len(a) else np.nan
            r["sp_xg"] = f.loc[f["set_piece"], "xg"].sum() / m
            r["sp_xg_a"] = a.loc[a["set_piece"], "xg"].sum() / m
            r["g_xg"] = f["goal"].sum() - f["xg"].sum()
            r["xga_g"] = a["xg"].sum() - a["goal"].sum()
    if not out:
        return None, None, None
    vals = pd.DataFrame(out).T
    vals = vals[[c for _, c, *_ in EXTRA_METRICS if c in vals and vals[c].notna().sum() >= 3]]
    hib = {c: h for _, c, h, *_ in EXTRA_METRICS}
    ranks = pd.DataFrame({c: vals[c].rank(ascending=not hib[c], method="min") for c in vals})
    return vals, ranks, info


def extras_sheet(vals, ranks, info, tid, accent):
    """Segunda hoja del equipo (mismo estilo): calidad de tiro, definición/portería y plantilla."""
    if vals is None or tid not in vals.index:
        return ""
    n = int(vals.notna().any(axis=1).sum())
    cols, last = {"Shot quality": "", "Finishing & goalkeeping": "", "Squad": ""}, None
    for lab, c, _, grp, fmt in EXTRA_METRICS:
        if c not in vals or pd.isna(vals.at[tid, c]):
            continue
        nn = int(vals[c].notna().sum())
        lab2 = f"{lab} ({EXTRA_NOTE[lab]})" if lab in EXTRA_NOTE else lab
        cols[grp] += _rank_row(lab2, ranks.at[tid, c], nn, accent, fmt.format(vals.at[tid, c]),
                               fmt.format(vals[c].mean()))
    i = (info or {}).get(tid, {})
    head = ""
    if i.get("formation"):
        head = (f'<div class="row" style="justify-content:space-between"><span>Most used formation</span>'
                f'<b>{html.escape(str(i["formation"]))} <span style="color:{MUTED2}; font-weight:400">'
                f'· {i["form_share"]:.0%} of {i["matches"]} games</span></b></div>')
    blocks = "".join(f'<div><div class="k" style="margin-bottom:2px">{g}</div>{(head if g == "Squad" else "") + b}</div>'
                     for g, b in cols.items() if b)
    return _CSS + f"""<div class="tm" style="margin-top:14px">
<div class="k" style="padding-bottom:12px; border-bottom:1px solid {INK}">Shots, finishing & squad · from match data</div>
<div class="g2" style="padding-top:18px">{blocks}</div>
<div style="margin-top:22px; padding-top:10px; border-top:1px solid {INK}; font-size:11.5px; color:{MUTED2}">
Non-penalty shots. Goals minus xG over the season: + means finishing above the chances. xG against minus goals
conceded: + means conceding less than expected (goalkeeping, luck). Continuity: starters kept from the previous game.
Squad figures use starting XIs only.</div></div>"""


def team_matrix(league):
    """Todas las métricas de equipo juntas (FotMob + tiros/alineaciones), una fila por team_id.
    -> (df con columna 'team', meta {etiqueta: (más alto = mejor, formato)})"""
    meta, parts = {}, []
    t = D._read(D.LEAGUES.get(league, {}).get("teams"))
    vals, _ = team_table(league)
    if t is not None and vals is not None and "team_id" in t:
        ids = t.drop_duplicates("team_id").set_index("team")["team_id"]
        fm = vals.copy()
        fm.index = [int(ids[n]) for n in fm.index]
        parts.append(fm)
        for lab, _, kind, hib, _g in TEAM_METRICS:
            if lab in fm:
                avg = fm[lab].abs().mean()
                meta[lab] = (hib, "{:.1f}%" if "%" in lab else "{:.0f}" if kind == "keep" or avg >= 50
                             else "{:.2f}" if avg < 5 else "{:.1f}")
        names = {int(ids[n]): n for n in vals.index}
    else:
        names = {}
    ev, _, info = team_extras(league)
    if ev is not None:
        lab_of = {c: (lab, h, f) for lab, c, h, _g, f in EXTRA_METRICS}
        ev = ev.rename(columns={c: lab_of[c][0] for c in ev})
        parts.append(ev)
        for c, (lab, h, f) in lab_of.items():
            if lab in ev:
                meta[lab] = (h, f)
        for k, i in (info or {}).items():
            names.setdefault(k, i["team"])
    if not parts:
        return None, {}
    m = pd.concat(parts, axis=1)
    m.index = m.index.astype(int)
    m["team"] = [names.get(k, str(k)) for k in m.index]
    return m, meta


TEAM_SCATTER_PRESETS = [
    ("Attack vs defence", "xG", "xG against"),
    ("Chance quality", "xG", "xG per shot"),
    ("Finishing vs goalkeeping", "Goals minus xG (non-pen.)", "xG against minus goals conceded"),
    ("Set pieces", "Set-piece xG for, per match", "Set-piece xG against, per match"),
    ("Youth and rotation", "Average age, by minutes", "Minutes to U23 players"),
    ("Stability", "XI continuity (starters kept)", "Core players (80% of XI minutes)"),
    ("Control vs pressing", "Possession %", "Possession won, final third"),
    ("Where the shots come from", "Shots from inside the box", "Shots conceded inside the box"),
]


# ---------------------------------------------------------------------------
# Plantilla y necesidades: once tipo, siguiente en la rotación y urgencia de cada puesto
# plantillas por dibujo: (pool, x 0-100 de izquierda a derecha, y 0-100 desde la portería propia)
SHAPES = {
    "4-2-3-1": [("GK", 50, 6), ("FB", 12, 26), ("CB", 37, 22), ("CB", 63, 22), ("FB", 88, 26), ("DM", 37, 44),
                ("DM", 63, 44), ("W", 14, 66), ("CAM", 50, 64), ("W", 86, 66), ("ST", 50, 86)],
    "4-1-4-1": [("GK", 50, 6), ("FB", 12, 26), ("CB", 37, 22), ("CB", 63, 22), ("FB", 88, 26), ("DM", 50, 40),
                ("W", 12, 62), ("CAM", 37, 58), ("CAM", 63, 58), ("W", 88, 62), ("ST", 50, 86)],
    "4-3-3": [("GK", 50, 6), ("FB", 12, 26), ("CB", 37, 22), ("CB", 63, 22), ("FB", 88, 26), ("DM", 50, 40),
              ("CAM", 30, 56), ("CAM", 70, 56), ("W", 14, 78), ("ST", 50, 86), ("W", 86, 78)],
    "4-4-2": [("GK", 50, 6), ("FB", 12, 26), ("CB", 37, 22), ("CB", 63, 22), ("FB", 88, 26), ("W", 12, 56),
              ("DM", 37, 50), ("CAM", 63, 50), ("W", 88, 56), ("ST", 37, 84), ("ST", 63, 84)],
    "3-4-2-1": [("GK", 50, 6), ("CB", 25, 22), ("CB", 50, 20), ("CB", 75, 22), ("FB", 10, 48), ("DM", 37, 44),
                ("DM", 63, 44), ("FB", 90, 48), ("CAM", 32, 68), ("CAM", 68, 68), ("ST", 50, 86)],
    "3-4-3": [("GK", 50, 6), ("CB", 25, 22), ("CB", 50, 20), ("CB", 75, 22), ("FB", 10, 48), ("DM", 37, 44),
              ("DM", 63, 44), ("FB", 90, 48), ("W", 18, 76), ("ST", 50, 86), ("W", 82, 76)],
    "3-5-2": [("GK", 50, 6), ("CB", 25, 22), ("CB", 50, 20), ("CB", 75, 22), ("FB", 10, 50), ("DM", 50, 40),
              ("CAM", 30, 58), ("CAM", 70, 58), ("FB", 90, 50), ("ST", 37, 84), ("ST", 63, 84)],
    "3-4-1-2": [("GK", 50, 6), ("CB", 25, 22), ("CB", 50, 20), ("CB", 75, 22), ("FB", 10, 48), ("DM", 37, 44),
                ("DM", 63, 44), ("FB", 90, 48), ("CAM", 50, 66), ("ST", 37, 86), ("ST", 63, 86)],
}
SHAPES["5-3-2"] = SHAPES["3-5-2"]
SHAPES["5-4-1"] = SHAPES["3-4-2-1"]
SHAPES["4-1-2-1-2"] = [("GK", 50, 6), ("FB", 12, 26), ("CB", 37, 22), ("CB", 63, 22), ("FB", 88, 26),
                       ("DM", 50, 38), ("CAM", 28, 54), ("CAM", 72, 54), ("CAM", 50, 68), ("ST", 37, 86),
                       ("ST", 63, 86)]
SHAPES["4-3-1-2"] = SHAPES["4-1-2-1-2"]
SHAPES["4-2-2-2"] = [("GK", 50, 6), ("FB", 12, 26), ("CB", 37, 22), ("CB", 63, 22), ("FB", 88, 26),
                     ("DM", 37, 42), ("DM", 63, 42), ("CAM", 22, 64), ("CAM", 78, 64), ("ST", 37, 86), ("ST", 63, 86)]
POS_EN = {"GK": "Goalkeeper", "CB": "Centre-back", "FB": "Full-back", "DM": "Defensive midfield",
          "CAM": "Central midfield", "W": "Winger", "ST": "Striker"}
POS_ES = {"GK": "Portero", "CB": "Central", "FB": "Lateral", "DM": "Pivote", "CAM": "Interior / mediapunta",
          "W": "Extremo", "ST": "Delantero"}


def _surname(n):
    p = str(n).split()
    return p[-1] if len(p) > 1 and len(n) > 10 else str(n)


def _xi_from_lineups(league, tid, form, team):
    """Once tipo con las alineaciones reales: en cada casilla de FotMob (fila*10+columna) el que más veces la ocupó
    en ese dibujo. -> [dict(pool, x, y, starter uid, backup uid)] o None."""
    cfg = D.LEAGUES.get(league, {})
    if not cfg.get("lineups"):
        return None
    lu = D._read(f"{cfg['lineups']}/lineups.csv")
    if lu is None or "position_id" not in lu:
        return None
    lu = lu[(lu["league"] == cfg["lkey"]) & (lu["team_id"] == tid)].dropna(subset=["position_id", "player_id"])
    if lu.empty or not (lu["formation"] == form).any():
        return None
    lu = lu.assign(uid=league + ":" + lu["player_id"].astype(int).astype(str), pos=lu["position_id"].astype(int),
                   w=np.where(lu["formation"] == form, 1.0, 0.5))  # en otros dibujos, misma casilla: medio voto
    slots = list(dict.fromkeys(lu.loc[lu["formation"] == form, "pos"]))
    lu = lu[lu["uid"].isin(team.index)]
    cnt = lu[lu["pos"].isin(slots)].groupby(["pos", "uid"]).agg(n=("w", "sum"), m=("minutes", "sum")).reset_index()
    cnt = cnt.sort_values(["n", "m"], ascending=False)
    used, start = set(), {}
    for _, r in cnt.iterrows():  # reparto voraz: cada casilla y cada jugador una sola vez
        if r["pos"] not in start and r["uid"] not in used:
            start[r["pos"]] = r["uid"]
            used.add(r["uid"])
    out = []
    for pos in sorted(slots):
        role = D.role_of(pos)
        pool = {"CM": "CAM", "AM": "CAM"}.get(role, role)
        if pool is None:
            continue
        row, col = divmod(pos, 10)
        stu = start.get(pos)
        if stu is None:  # su habitual ya está en otra casilla: el de esa posición con más minutos libre
            pl = team[(team["pool"] == pool) & (~team.index.isin(used))].sort_values("minutes", ascending=False)
            stu = pl.index[0] if len(pl) else None
            if stu is not None:
                used.add(stu)
        bk = cnt[(cnt["pos"] == pos) & (~cnt["uid"].isin(used))]
        out.append(dict(pool=pool, x=50 if row <= 1 else 8 + (8 - min(max(col, 2), 8)) / 6 * 84, y=6 + (row - 1) / 10 * 82,
                        starter=stu, backup=bk["uid"].iloc[0] if len(bk) else None))
    return out if len(out) >= 10 else None


def squad_needs(df, league, tid, minmin, formation=None):
    """-> dict(formation, slots=[{pool,x,y,starter,backup}], needs=[{pool, score, tag, reasons, starter_nivel}])"""
    team = df[(df["league"] == league) & (df["team_id"] == tid)]
    if team.empty:
        return None
    form = formation or "4-2-3-1"
    # rating y puesto en la liga de cada jugador del equipo (en su propia posición)
    info = {}
    for pool in D.POOL_LABEL:
        lp = D.league_pool(df, league, pool, minmin)
        if len(lp) < 6:
            continue
        zr = D.analyze(lp, pool)["zr"]
        zr = zr if isinstance(zr, pd.Series) else zr.iloc[:, 0]
        rk = zr.rank(ascending=False, method="min")
        for u in team.index.intersection(lp.index):
            info[u] = dict(zr=float(zr[u]), rank=int(rk[u]), n=len(lp), pool=pool,
                           pct=float((len(lp) - rk[u]) / max(len(lp) - 1, 1)))
    # 1) once real de las alineaciones; 2) si no hay, plantilla del dibujo + minutos por posición
    xi = _xi_from_lineups(league, tid, form, team)
    source = "lineups"
    if xi is None:
        source = "minutes"
        shape = SHAPES.get(form, SHAPES["4-2-3-1"])
        form = form if form in SHAPES else "4-2-3-1"
        xi, used = [], set()
        for pool, x, y in shape:
            pl = team[(team["pool"] == pool) & (~team.index.isin(used))].sort_values("minutes", ascending=False)
            stu = pl.index[0] if len(pl) else None
            if stu is not None:
                used.add(stu)
            xi.append(dict(pool=pool, x=x, y=y, starter=stu, backup=None))
    used = {s_["starter"] for s_ in xi if s_["starter"]}
    taken = set()
    for s_ in xi:  # suplente: el de la casilla, o el jugador de esa posición con más minutos que no es titular
        if s_["backup"] in taken or s_["backup"] not in team.index:
            s_["backup"] = None
        if s_["backup"] is None:
            pl = team[(team["pool"] == s_["pool"]) & (~team.index.isin(used | taken))].sort_values(
                "minutes", ascending=False)
            s_["backup"] = pl.index[0] if len(pl) else None
        if s_["backup"] is not None:
            taken.add(s_["backup"])
    pinfo = lambda u: None if u is None or u not in team.index else dict(  # noqa: E731
        name=team.at[u, "player"], age=team.at[u, "age"], minutes=team.at[u, "minutes"], **info.get(u, {}))
    slots = [dict(pool=s_["pool"], x=s_["x"], y=s_["y"], starter=pinfo(s_["starter"]), backup=pinfo(s_["backup"]))
             for s_ in xi]
    tm, _meta = team_matrix(league)
    weak_att = weak_def = 0.0
    if tm is not None and tid in tm.index:
        if "xG" in tm:
            weak_att = 1 - (tm["xG"].rank()[tid] - 1) / max(tm["xG"].notna().sum() - 1, 1)
        if "xG against" in tm:
            weak_def = (tm["xG against"].rank()[tid] - 1) / max(tm["xG against"].notna().sum() - 1, 1)
    needs = []
    for pool in dict.fromkeys(s_["pool"] for s_ in xi):
        st_u = [s_["starter"] for s_ in xi if s_["pool"] == pool]
        k = len(st_u)
        st_u = [u for u in st_u if u is not None and u in team.index]
        reasons = []
        rated = [(u, info[u]) for u in st_u if u in info]
        worst = None
        if len(st_u) < k:
            weak = 1.0
            reasons.append(f"Only {len(st_u)} of {k} starting spots covered")
        elif rated:
            wu, worst = min(rated, key=lambda t: t[1]["zr"])
            weak = 1 - worst["pct"]
            reasons.append(f"{team.at[wu, 'player']}: {worst['rank']}º of {worst['n']} "
                           f"{D.POOL_SHORT[worst['pool']]} (rating {worst['zr']:.0f})")
        else:
            weak = 0.7
            reasons.append("Starters below the minutes threshold")
        bks = [s_["backup"] for s_ in xi if s_["pool"] == pool and s_["backup"] is not None]
        bks = [u for u in bks if team.at[u, "minutes"] >= 270]
        if pool == "GK":  # los porteros apenas rotan: no penalizar la falta de suplente con minutos
            depth = 0.3
        elif not bks:
            depth = 1.0
            reasons.append("No backup with minutes")
        else:
            bi = info.get(bks[0])
            depth = 1 - bi["pct"] if bi else 0.6
            if bi and bi["pct"] < 0.35:
                reasons.append(f"Backup {team.at[bks[0], 'player']} rated {bi['zr']:.0f}")
        ages = [team.at[u, "age"] for u in st_u if pd.notna(team.at[u, "age"])]
        old = max(ages) if ages else 0
        agef = 1.0 if old >= 32 else 0.5 if old >= 30 else 0.0
        if agef:
            reasons.append(f"Starter aged {old:.0f}")
        teamf = weak_att if pool in ("ST", "W", "CAM") else weak_def
        if teamf >= 0.6:
            reasons.append("Team in the bottom third for " + ("xG" if pool in ("ST", "W", "CAM") else "xG against"))
        score = 100 * (0.5 * weak + 0.25 * depth + 0.12 * agef + 0.13 * teamf)
        needs.append(dict(pool=pool, score=score, reasons=reasons,
                          starter_nivel=None if worst is None else (worst["zr"] - 30) / 45 * 100))
    needs.sort(key=lambda d: -d["score"])
    for i, n_ in enumerate(needs):
        n_["tag"] = ("Most urgent" if i == 0 and n_["score"] >= 40 else
                     "Needed" if i <= 2 and n_["score"] >= 45 else "Watch" if n_["score"] >= 38 else "Covered")
    return dict(formation=form, slots=slots, needs=needs, source=source)


def squad_sheet(m, team, league, form_note, accent):
    """Pizarra minimalista (once tipo + siguiente en la rotación) y lista de puestos por urgencia."""
    urgent = {n["pool"] for n in m["needs"] if n["tag"] in ("Most urgent", "Needed")}
    W, H = 340, 470
    px = lambda x: 20 + x / 100 * (W - 40)  # noqa: E731
    py = lambda y: H - 18 - y / 100 * (H - 36)  # noqa: E731
    g = [f'<rect x="10" y="8" width="{W-20}" height="{H-16}" fill="none" stroke="{LINE}" stroke-width="1.2"/>',
         f'<line x1="10" y1="{H/2}" x2="{W-10}" y2="{H/2}" stroke="{LINE}"/>',
         f'<circle cx="{W/2}" cy="{H/2}" r="38" fill="none" stroke="{LINE}"/>',
         f'<rect x="{W/2-75}" y="{H-8-62}" width="150" height="62" fill="none" stroke="{LINE}"/>',
         f'<rect x="{W/2-75}" y="8" width="150" height="62" fill="none" stroke="{LINE}"/>']
    for s in m["slots"]:
        x, y = px(s["x"]), py(s["y"])
        st_, bk = s["starter"], s["backup"]
        hot = s["pool"] in urgent
        if st_ is None:
            g.append(f'<circle cx="{x}" cy="{y}" r="15" fill="{PAPER}" stroke="{accent}" stroke-dasharray="3 3" '
                     f'stroke-width="1.5"/><text x="{x}" y="{y+4}" text-anchor="middle" font-size="11" '
                     f'fill="{accent}" font-weight="700">?</text>')
            continue
        zr = st_.get("zr")
        lab = f"{zr:.0f}" if zr is not None else "–"
        pct = st_.get("pct", 0.5)
        fill = INK if pct >= 0.66 else PAPER
        txt = PAPER if pct >= 0.66 else INK
        g.append(f'<circle cx="{x}" cy="{y}" r="15" fill="{fill}" stroke="{accent if hot else INK}" '
                 f'stroke-width="{2 if hot else 1.2}"/>'
                 f'<text x="{x}" y="{y+4}" text-anchor="middle" font-size="11" font-weight="700" fill="{txt}">{lab}</text>'
                 f'<text x="{x}" y="{y+28}" text-anchor="middle" font-size="10.5" font-weight="700" fill="{INK}">'
                 f'{html.escape(_surname(st_["name"]))}</text>')
        if bk is not None:
            g.append(f'<text x="{x}" y="{y+40}" text-anchor="middle" font-size="9" fill="{MUTED2}">'
                     f'{html.escape(_surname(bk["name"]))}</text>')
        if hot:
            g.append(f'<circle cx="{x+12}" cy="{y-12}" r="3.5" fill="{accent}"/>')
    pitch = f'<svg viewBox="0 0 {W} {H}" width="100%" style="max-width:{W}px">{"".join(g)}</svg>'
    rows = ""
    for i, n in enumerate(m["needs"], 1):
        col = accent if n["tag"] in ("Most urgent", "Needed") else INK if n["tag"] == "Watch" else MUTED2
        rows += (f'<div style="padding:12px 0; border-bottom:1px solid {HAIR}">'
                 f'<div style="display:flex; align-items:baseline; gap:10px">'
                 f'<span class="bb" style="font-size:22px; width:22px; color:{MUTED2}">{i}</span>'
                 f'<span style="font-weight:700; font-size:14px; flex:1">{POS_EN[n["pool"]]}</span>'
                 f'<span style="font-size:10.5px; letter-spacing:.12em; font-weight:700; color:{col}; '
                 f'text-transform:uppercase">{n["tag"]}</span></div>'
                 f'<div class="line" style="margin:6px 0 4px 32px"><div class="t"></div>'
                 f'<div class="f" style="width:{n["score"]:.0f}%; background:{col}"></div>'
                 f'<div class="d" style="left:{n["score"]:.0f}%; background:{col}; border-color:{col}"></div></div>'
                 f'<div style="margin-left:32px; font-size:12px; color:{MUTED2}">'
                 f'{" · ".join(html.escape(r) for r in n["reasons"]) or "Well covered"}</div></div>')
    return _CSS + f"""<div class="tm">
<div class="k" style="padding-bottom:12px; border-bottom:1px solid {INK}">Squad needs · {html.escape(league)}</div>
<div style="display:flex; gap:40px; flex-wrap:wrap; padding-top:18px">
<div style="flex:0 0 340px"><div class="k" style="margin-bottom:6px">{html.escape(m["formation"])} · {html.escape(form_note)}</div>
{pitch}
<div style="font-size:11px; color:{MUTED2}; margin-top:6px">Number: rating in the league (dark = top third).
Under each name: next in line. <span style="color:{accent}">●</span> position to strengthen.</div></div>
<div style="flex:1; min-width:320px"><div class="k" style="margin-bottom:2px">Where {html.escape(team)} needs help</div>{rows}</div>
</div>
<div style="margin-top:18px; padding-top:10px; border-top:1px solid {INK}; font-size:11.5px; color:{MUTED2}">
Urgency (0–100) mixes the weakest starter's league rank (50%), the quality of the next in line (25%), the starter's
age (12%) and the team's xG / xG against (13%). {"Starting XI: who started most often in each spot of that shape."
if m.get("source") == "lineups" else "Starting XI: players with most minutes in each position."}</div></div>"""
