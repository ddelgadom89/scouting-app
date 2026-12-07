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
    ("Control", ["possession", "field tilt", "xt difference"]),
    ("Build-up", ["vertical tendency", "xg per 1 xt"]),
    ("Attack", ["goals", "open play xg", "xg within", "xpts"]),
    ("Defence", ["conceded", "xga", "against", "opponent"]),
    ("Pressing", ["ppda", "high recoveries"]),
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
]


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\b(fc|cf|sc|ks|fk|sk|ac|club|de|the)\b", " ", s)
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


def card(style, team):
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
            f'<div>{chips}</div>{rows}<div class="fx-note">League rank in each metric from your CSV '
            f'(1º = first in the league). Tags assume 1º = highest value.</div></div>')
