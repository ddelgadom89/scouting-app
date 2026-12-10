"""Estilo de equipos desde un CSV de rankings (métricas × equipos, 1 = primero de la liga)."""
import difflib
import html
import io
import re
import unicodedata

import pandas as pd

GREEN, YELLOW, ORANGE, INK, MUTED = "#2DB57A", "#E9C84A", "#F08A5D", "#1F2A37", "#7A8594"

# grupos para ordenar las métricas en la ficha (lo que no encaje va a "Other")
GROUPS = [
    ("Control", ["possession", "field tilt", "xt difference", "box touches"]),
    ("Build-up", ["vertical tendency", "xg per 1 xt", "long-ball share"]),
    ("Attack", ["goals", "open play xg", "xg within", "xpts", "xg", "crosses", "set-piece"]),
    ("Defence", ["conceded", "xga", "against", "opponent"]),
    ("Pressing", ["ppda", "high recoveries", "possession won"]),
]
CHECK_ORDER = ["Defence", "Pressing", "Control", "Build-up", "Attack"]  # "Goals Conceded" -> Defence

# etiquetas de estilo (métrica, condición sobre el ranking, texto). Se asume 1 = el más alto de la liga.
TAGS = [
    ("possession", "top", "Possession-based"),
    ("possession", "bottom", "Low possession"),
    ("field tilt", "top", "Dominates territory"),
    ("vertical tendency", "top", "Direct / vertical"),
    ("vertical tendency", "bottom", "Patient build-up"),
    ("ppda", "top", "High press"),
    ("high recoveries", "top", "Wins the ball high"),
    ("xg within 5s of crosses", "top", "Crossing threat"),
    ("xg within 15s of set pieces", "top", "Set-piece threat"),
    ("long-ball share", "top", "Direct / vertical"),
    ("long-ball share", "bottom", "Patient build-up"),
    ("possession won high", "top", "Wins the ball high"),
    ("crosses", "top", "Crossing threat"),
    ("set-piece goals", "top", "Set-piece threat"),
]


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = s.replace("&", " ")
    s = re.sub(r"\b(fc|cf|sc|ks|fk|sk|ac|afc|club|de|the|and)\b", " ", s)
    s = s.replace("warszawa", "warsaw")
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def parse(file_bytes):
    """CSV con métricas en filas y equipos en columnas (o al revés) -> DataFrame métricas × equipos."""
    raw = pd.read_csv(io.BytesIO(file_bytes), index_col=0)
    raw = raw.dropna(how="all").dropna(axis=1, how="all")
    raw.index = raw.index.map(lambda x: str(x).strip())
    raw.columns = [str(c).strip() for c in raw.columns]
    # si las filas parecen equipos (más filas que columnas numéricas de métricas), trasponer
    metric_words = "possession|xg|ppda|goals|tilt|tendency|recover"
    if not any(re.search(metric_words, i.lower()) for i in raw.index):
        raw = raw.T
    return raw.apply(pd.to_numeric, errors="coerce")


def match_team(team, columns):
    cols = {norm(c): c for c in columns}
    t = norm(team)
    if t in cols:
        return cols[t]
    best = difflib.get_close_matches(t, list(cols), n=1, cutoff=0.6)
    return cols[best[0]] if best else None


def tags(style, col):
    n = style.shape[1]
    out = []
    for key, cond, label in TAGS:
        rows = [i for i in style.index if i.lower() == key or (key in i.lower() and "opponent" not in i.lower()
                                                               and "against" not in i.lower())]
        if not rows:
            continue
        r = style.loc[rows[0], col]
        if pd.isna(r):
            continue
        if (cond == "top" and r <= max(3, n * 0.2)) or (cond == "bottom" and r > n - max(3, n * 0.2)):
            out.append(label)
    return list(dict.fromkeys(out))


def _group(metric):
    m = metric.lower()
    keys = dict(GROUPS)
    for g in CHECK_ORDER:
        if any(k in m for k in keys[g]):
            return g
    return "Other"


def card(style, team, note=None):
    col = match_team(team, style.columns)
    if col is None:
        return None
    n = int(max(style.shape[1], style.max().max()))
    chips = "".join(f'<span style="display:inline-block; background:#E8F6EF; color:#1C7A52; border-radius:14px; '
                    f'padding:3px 11px; margin:0 6px 6px 0; font-size:12.5px; font-weight:700">{html.escape(t)}</span>'
                    for t in tags(style, col))
    rows = ""
    order = sorted(style.index, key=lambda m: [g for g, _ in GROUPS + [("Other", [])]].index(_group(m)))
    last = None
    for m in order:
        r = style.loc[m, col]
        if pd.isna(r):
            continue
        g = _group(m)
        if g != last:
            rows += (f'<div style="font-size:10.5px; letter-spacing:.08em; color:{MUTED}; font-weight:800; '
                     f'margin:12px 0 2px">{g.upper()}</div>')
            last = g
        score = (n - r + 1) / n * 100
        c = GREEN if r <= n / 3 else YELLOW if r <= 2 * n / 3 else ORANGE
        rows += (f'<div style="display:flex; align-items:center; gap:12px; padding:5px 0; border-bottom:1px solid #EEF0F3">'
                 f'<div style="width:230px; font-size:13.5px; color:{INK}">{html.escape(m)}</div>'
                 f'<div class="fx-bar" style="height:9px"><div style="width:{score:.0f}%; background:{c}"></div></div>'
                 f'<div style="width:52px; text-align:right; font-size:13px; font-weight:800; color:{INK}">'
                 f'{int(r)}º<span style="color:{MUTED}; font-weight:400">/{n}</span></div></div>')
    return (f'<div class="fx-card"><div class="fx-title">TEAM STYLE · {html.escape(col).upper()}</div>'
            f'<div>{chips}</div>{rows}<div class="fx-note">{note or "League rank in each metric from your CSV (1º = best in the league). Tags assume 1º = highest value / most intense."}</div></div>')


# ============================================================================
# Contexto: cómo el estilo del equipo puede inflar o penalizar las métricas del jugador
# ============================================================================
CSV_FACTORS = {  # factor -> función que reconoce la métrica del CSV
    "possession": lambda m: m == "possession",
    "vertical": lambda m: m == "vertical tendency",
    "press": lambda m: m == "ppda" or m == "high recoveries",
    "crosses": lambda m: m == "xg within 5s of crosses",
    "set pieces": lambda m: m == "xg within 15s of set pieces",
    "xg": lambda m: m == "open play xg",
    "conceded": lambda m: m in ("open play xga", "goals conceded"),
}
FACTOR_NAME = {"possession": "possession", "vertical": "vertical tendency", "press": "pressing",
               "crosses": "crossing threat", "set pieces": "set-piece threat", "xg": "chance creation",
               "conceded": "chances conceded", "long balls": "long balls", "box": "touches in the box"}

OUTFIELD = {"CB", "FB", "DM", "CAM", "W", "ST"}
DEF_KEYS = ["tackles", "inter", "recov", "clear", "blocks"]
# (factor, top|bottom, posiciones, [(métrica, ↑/↓)], frase)
RULES = [
    ("possession", "top", OUTFIELD, [("passes", 1), ("passpct", 1)] + [(k, -1) for k in DEF_KEYS],
     "{team} keep the ball a lot ({r}): passing volume is inflated and defensive actions understated."),
    ("possession", "bottom", OUTFIELD, [("passes", -1)] + [(k, 1) for k in DEF_KEYS],
     "{team} have little of the ball ({r}): more defending inflates his defensive actions; fewer passes."),
    ("vertical", "top", OUTFIELD, [("long", 1), ("passpct", -1)],
     "{team} play direct ({r}): more long balls, lower pass accuracy than in a patient side."),
    ("vertical", "bottom", OUTFIELD, [("passpct", 1)],
     "{team} build up patiently ({r}): safer passing lifts his pass accuracy."),
    ("long balls", "top", OUTFIELD, [("long", 1)], "{team} go long often ({r}): accurate long balls are boosted."),
    ("press", "top", OUTFIELD, [("poss3", 1), ("recov", 1)],
     "{team} press high ({r}): ball wins in the final third and recoveries come easier."),
    ("press", "bottom", OUTFIELD, [("poss3", -1)],
     "{team} barely press ({r}): his final-third ball wins are probably understated."),
    ("crosses", "top", {"FB", "W", "CAM"}, [("chances", 1), ("xa", 1), ("assists", 1)],
     "{team} live off crosses ({r}): wide creators' chances and xA are boosted by the system."),
    ("crosses", "top", {"ST"}, [("xg", 1), ("box", 1), ("goals", 1)],
     "{team} cross a lot ({r}): the striker's xG and box touches benefit from the service."),
    ("set pieces", "top", {"CB"}, [("goals", 1), ("xg", 1)],
     "{team} are a set-piece threat ({r}): centre-backs' goals and xG are inflated by dead balls."),
    ("xg", "top", {"ST", "W", "CAM"}, [("xg", 1), ("shots", 1), ("box", 1)],
     "{team} create a lot ({r}): attackers get more shots and xG than in a weaker side."),
    ("xg", "bottom", {"ST", "W", "CAM"}, [("xg", -1), ("shots", -1)],
     "{team} create little ({r}): his shooting numbers may undersell him."),
    ("box", "top", {"ST", "W"}, [("box", 1)], "{team} get into the box a lot ({r}): box touches are boosted."),
    ("conceded", "top", {"CB", "FB", "DM"}, [("clear", 1), ("blocks", 1), ("inter", 1)],
     "{team} concede a lot ({r}): defenders face more action, so clearances and blocks pile up."),
    ("conceded", "top", {"GK"}, [("saves", 1), ("cspct", -1)],
     "{team} concede a lot ({r}): more saves to make, fewer clean sheets."),
    ("conceded", "bottom", {"GK"}, [("saves", -1), ("cspct", 1)],
     "{team} concede little ({r}): fewer saves, clean sheets come easier."),
]


def factor_ranks(team, csv_style=None, fotmob_ranks=None):
    """-> {factor: (rank, n, fuente)}; el CSV manda sobre FotMob."""
    out = {}
    if fotmob_ranks is not None:
        col = match_team(team, fotmob_ranks.columns)
        if col is not None:
            n = fotmob_ranks.shape[1]
            for f in fotmob_ranks.index:
                r = fotmob_ranks.loc[f, col]
                if pd.notna(r):
                    out[f] = (int(r), n, "FotMob")
    if csv_style is not None:
        col = match_team(team, csv_style.columns)
        if col is not None:
            n = csv_style.shape[1]
            for f, test in CSV_FACTORS.items():
                rows = [m for m in csv_style.index if test(m.lower())]
                if rows:
                    r = csv_style.loc[rows[0], col]
                    if pd.notna(r):
                        # en el CSV 1º = mejor; en "encajadas" el mejor es el que menos encaja -> invertir
                        r = n - int(r) + 1 if f == "conceded" else int(r)
                        out[f] = (int(r), n, "your CSV")
    return out


def context(pool, team, ranks, padj=False):
    """-> (avisos por métrica {key: [(dir, frase)]}, frases)."""
    flags, notes = {}, []
    for factor, side, pools, effects, text in RULES:
        if pool not in pools or factor not in ranks:
            continue
        r, n, src = ranks[factor]
        third = n / 3
        if (side == "top" and r <= third) or (side == "bottom" and r > n - third):
            eff = effects
            if padj and factor == "possession":
                eff = [(k, d) for k, d in effects if k not in DEF_KEYS]
            if not eff:
                continue
            label = f"{r}º of {n} in {FACTOR_NAME[factor]}, {src}"
            if factor == "conceded":
                label = f"{n - r + 1}º of {n} in fewest chances conceded, {src}"
            sent = text.format(team=team, r=label)
            if padj and factor == "possession":
                tail = ("passing volume is inflated" if side == "top"
                        else "his passing volume is lower than it would be in a side with more of the ball")
                sent = sent.split(":")[0] + f": {tail} (defensive actions are already possession-adjusted)."
            notes.append(sent)
            for k, d in eff:
                flags.setdefault(k, []).append((d, sent))
    return flags, notes


def context_card(notes, padj):
    if not notes:
        body = f'<div style="font-size:13.5px; color:{INK}">No strong style effects detected for his team.</div>'
    else:
        body = "".join(f'<div style="font-size:13.5px; color:{INK}; padding:6px 0; border-bottom:1px solid #EEF0F3">'
                       f'• {html.escape(n)}</div>' for n in notes)
    adj = "Defensive actions are possession-adjusted." if padj else "Defensive actions are raw (not possession-adjusted)."
    return (f'<div class="fx-card"><div class="fx-title">CONTEXT · HOW HIS TEAM SHAPES THE NUMBERS</div>{body}'
            f'<div class="fx-note">↑ = metric likely boosted by team style · ↓ = likely understated. {adj}</div></div>')
