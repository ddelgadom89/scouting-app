"""Ficha de jugador (HTML para la pestaña «Ficha»): cabecera, tarjetas, pilares y mapa de posiciones."""
import html

import numpy as np
import pandas as pd

import data as D

NAVY, GREEN, YELLOW, ORANGE, INK, MUTED, CARD = "#22364D", "#2DB57A", "#E9C84A", "#F08A5D", "#1F2A37", "#7A8594", "#FFFFFF"

CSS = f"""
<style>
.fx-card {{background:{CARD}; border:1px solid #E6E9EE; border-radius:10px; padding:18px 22px; height:100%;}}
.fx-top {{min-height:330px;}}
.fx-title {{font-size:13px; font-weight:800; letter-spacing:.06em; color:{INK}; margin-bottom:12px;}}
.fx-head {{background:{NAVY}; border-radius:10px; padding:22px 26px; color:white; display:flex; gap:22px; align-items:center;}}
.fx-head img {{width:74px; height:74px; object-fit:contain; background:white; border-radius:50%; padding:8px;}}
.fx-name {{font-size:26px; font-weight:800; letter-spacing:.02em; text-transform:uppercase;}}
.fx-team {{font-size:17px; font-weight:600; margin-top:4px; display:flex; gap:10px; align-items:center;}}
.fx-pill {{border:1.5px solid white; border-radius:20px; padding:2px 11px; font-size:12.5px; font-weight:600;}}
.fx-sub {{font-size:13.5px; opacity:.85; margin-top:6px;}}
.fx-big {{font-size:30px; font-weight:800; color:{INK}; text-align:center; line-height:1.1;}}
.fx-lab {{font-size:10.5px; letter-spacing:.08em; color:{MUTED}; text-align:center; text-transform:uppercase; margin-top:4px;}}
.fx-row {{display:flex; align-items:center; gap:14px; padding:9px 0; border-bottom:1px solid #EEF0F3;}}
.fx-row .n {{width:170px; font-size:15px; font-weight:600; color:{INK};}}
.fx-row .v {{width:58px; text-align:right; font-size:12.5px; color:{MUTED};}}
.fx-row .s {{width:46px; text-align:right; font-size:14px; font-weight:800; color:{INK};}}
.fx-row .r {{width:62px; text-align:right; font-size:11.5px; color:{MUTED};}}
.fx-bar {{flex:1; height:12px; background:#E9ECF0; border-radius:7px; overflow:hidden;}}
.fx-bar div {{height:100%; border-radius:7px;}}
.fx-stat {{display:flex; justify-content:space-between; font-size:12.5px; color:{MUTED}; padding:4px 0;
           letter-spacing:.05em; text-transform:uppercase;}}
.fx-stat b {{color:{INK}; font-size:15px; letter-spacing:0;}}
.fx-sim {{display:flex; gap:10px; align-items:center; padding:8px 0; border-bottom:1px solid #EEF0F3;}}
.fx-sim img {{width:30px; height:30px; object-fit:contain;}}
.fx-note {{font-size:11.5px; color:{MUTED}; margin-top:8px;}}
</style>
"""


def color(v):
    return GREEN if v >= 66 else YELLOW if v >= 40 else ORANGE


def esc(s):
    return html.escape(str(s))


def crest_url(team_id):
    if pd.isna(team_id):  # CSV externo: sin escudo
        return "data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='10' height='10'></svg>"
    return f"https://images.fotmob.com/image_resources/logo/teamlogo/{int(team_id)}.png"


def fmt_money(v):
    if pd.isna(v):
        return "–"
    v = float(v)
    return f"€{v / 1e6:.1f}M" if v >= 1e6 else f"€{v / 1e3:.0f}K"


def header(p):
    sub = []
    if pd.notna(p.get("age")):
        sub.append(f"{int(p['age'])} years")
    if pd.notna(p.get("height")):
        sub.append(f"{int(float(p['height']))} cm")
    if isinstance(p.get("country"), str):
        sub.append(esc(p["country"]))
    sub.append(f"{esc(p['league'])} {esc(p['season'])}")
    return f"""<div class="fx-head"><img src="{crest_url(p['team_id'])}">
      <div><div class="fx-name">{esc(p['player'])}</div>
      <div class="fx-team">{esc(p['team'])} <span class="fx-pill">{esc(D.ROLE_LABEL[p['role']])}</span></div>
      <div class="fx-sub">{'  |  '.join(sub)}</div></div></div>"""


def ring(value, label, sub, unit="percentile", prefix="P"):
    v = max(0, min(100, value))
    r, c = 52, 2 * np.pi * 52
    return f"""<div class="fx-card fx-top" style="text-align:center"><div class="fx-title" style="text-align:left">{label}</div>
      <svg width="150" height="150" viewBox="0 0 150 150">
        <circle cx="75" cy="75" r="{r}" fill="none" stroke="#EDF0F3" stroke-width="16"/>
        <circle cx="75" cy="75" r="{r}" fill="none" stroke="{color(v)}" stroke-width="16" stroke-linecap="round"
          stroke-dasharray="{c * v / 100:.1f} {c:.1f}" transform="rotate(-90 75 75)"/>
        <text x="75" y="80" text-anchor="middle" font-size="34" font-weight="800" fill="{INK}">{prefix}{value:.0f}</text>
        <text x="75" y="102" text-anchor="middle" font-size="12" fill="{MUTED}">{unit}</text></svg>
      <div class="fx-note">{sub}</div></div>"""


def stats_card(p, zr, rank, n, pool):
    rows = [("Minutes", f"{p['minutes']:,}"), ("Games", p["matches"])]
    if pool == "GK":
        rows += [("Clean sheets", int(p["cs_tot"]))]
        if pd.notna(p.get("savepct")):
            rows.append(("Save %", f"{p['savepct']:.0f}%"))
    else:
        rows += [("Goals", int(p["goals_tot"])), ("Assists", int(p["assists_tot"]))]
        if pd.notna(p.get("xg_tot")):
            rows.append(("xG", f"{p['xg_tot']:.1f}"))
        if pd.notna(p.get("xa_tot")):
            rows.append(("xA", f"{p['xa_tot']:.1f}"))
    if pd.notna(p.get("rating")):
        rows.append(("FotMob rating", f"{p['rating']:.2f}"))
    rows.append(("Z-Rating", f"{zr:.1f} · {rank}º of {n}"))
    body = "".join(f'<div class="fx-stat">{k}<b>{v}</b></div>' for k, v in rows)
    return f'<div class="fx-card fx-top"><div class="fx-title">BASIC STATS</div>{body}</div>'


def value_card(p):
    form = "–"
    if isinstance(p.get("formation"), str) and pd.notna(p.get("formation_n")):
        n = int(p["formation_n"])
        form = f"{esc(p['formation'])}"
        fsub = f"{round(p['formation_share'] * n)} of {n} games"
    else:
        fsub = "team shape"
    share = f"{p['pos_share']:.0%}" if pd.notna(p.get("pos_share")) else "–"
    return f"""<div class="fx-card fx-top"><div class="fx-title">PROFILE</div>
      <div style="display:flex; justify-content:space-around; margin-top:18px">
        <div><div class="fx-big">{fmt_money(p.get('market_value'))}</div><div class="fx-lab">Market value (FotMob)</div></div>
        <div><div class="fx-big">{form}</div><div class="fx-lab">{esc(p['team'])} · {fsub}</div></div>
        <div><div class="fx-big">{share}</div><div class="fx-lab">Mins in main position</div></div>
      </div></div>"""


def flag_html(fl):
    """Flechas de contexto: ↑ favorecida por el estilo del equipo, ↓ penalizada."""
    if not fl:
        return ""
    net = sum(d for d, _ in fl)
    tip = esc(" | ".join(t for _, t in fl))
    if net > 0:
        return f' <span title="{tip}" style="color:#E07B39; font-weight:800; cursor:help">↑</span>'
    if net < 0:
        return f' <span title="{tip}" style="color:#3B82C4; font-weight:800; cursor:help">↓</span>'
    return f' <span title="{tip}" style="color:{MUTED}; font-weight:800; cursor:help">↕</span>'


def bar_row(name, score, value_txt="", flag="", rank_txt="", prefix="P"):
    """Fila con barra. El número de la derecha es un percentil ("P89": supera al 89 % del grupo), nunca un %."""
    score = 0 if pd.isna(score) else score
    rk = f'<div class="r">{rank_txt}</div>' if rank_txt else ""
    return f"""<div class="fx-row"><div class="n">{esc(name)}{flag}</div><div class="v">{value_txt}</div>
      <div class="fx-bar"><div style="width:{max(2, score):.0f}%; background:{color(score)}"></div></div>
      <div class="s">{prefix}{score:.0f}</div>{rk}</div>"""


def rank_txt(series, uid, higher_better=True):
    """Puesto dentro de la muestra como apoyo: "4º/36"."""
    s = series.dropna()
    if uid not in s.index:
        return ""
    r = int((s > s[uid]).sum() if higher_better else (s < s[uid]).sum()) + 1
    return f"{r}º/{len(s)}"


def pillar_scores(an, uid):
    """Pilar en escala 0-100: percentil de la nota del pilar dentro del grupo."""
    pp = an["pillars"].rank(pct=True) * 100
    return pp.loc[uid]


# --- mapa de posiciones -------------------------------------------------------
def _xy(code, W=250, H=330):
    row, col = divmod(int(code), 10)
    if row <= 1:
        col = 5  # portero en el centro
    y = H - 22 - (row - 1) / 10.5 * (H - 44)       # fila 1 = portería propia (abajo)
    x = W - (col / 10) * W                           # columna 2 = derecha (atacando hacia arriba)
    return x, y


GRID = [11, 32, 34, 36, 38, 33, 35, 37, 51, 59, 64, 66, 65, 72, 74, 76, 78, 73, 77, 83, 85, 87, 84, 86, 103, 105,
        107, 115]


def pitch(p):
    W, H = 250, 330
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
    lines = f"""
      <rect x="0" y="0" width="{W}" height="{H}" fill="#2B3F57" rx="4"/>
      {''.join(f'<rect x="0" y="{i * H / 10}" width="{W}" height="{H / 10}" fill="#304660"/>' for i in range(0, 10, 2))}
      <rect x="2" y="2" width="{W - 4}" height="{H - 4}" fill="none" stroke="#5C7290" stroke-width="1.2"/>
      <line x1="2" y1="{H / 2}" x2="{W - 2}" y2="{H / 2}" stroke="#5C7290" stroke-width="1.2"/>
      <circle cx="{W / 2}" cy="{H / 2}" r="28" fill="none" stroke="#5C7290" stroke-width="1.2"/>
      <rect x="{W / 2 - 55}" y="2" width="110" height="46" fill="none" stroke="#5C7290" stroke-width="1.2"/>
      <rect x="{W / 2 - 55}" y="{H - 48}" width="110" height="46" fill="none" stroke="#5C7290" stroke-width="1.2"/>
      <rect x="{W / 2 - 24}" y="2" width="48" height="16" fill="none" stroke="#5C7290" stroke-width="1.2"/>
      <rect x="{W / 2 - 24}" y="{H - 18}" width="48" height="16" fill="none" stroke="#5C7290" stroke-width="1.2"/>"""
    dots = ""
    for c in GRID:
        if c not in br:
            x, y = _xy(c, W, H)
            dots += f'<circle cx="{x:.0f}" cy="{y:.0f}" r="8" fill="#1B2A3B" opacity=".75"/>'
    main = max(br, key=br.get) if br else None
    for c, s in sorted(br.items(), key=lambda kv: kv[1]):
        x, y = _xy(c, W, H)
        a = 0.35 + 0.65 * min(1, s / max(br.values()))
        ring_ = ' stroke="#F2C94C" stroke-width="3"' if c == main else ""
        dots += (f'<circle cx="{x:.0f}" cy="{y:.0f}" r="{9 + 7 * s:.0f}" fill="{GREEN}" fill-opacity="{a:.2f}"{ring_}/>'
                 f'<text x="{x:.0f}" y="{y + 4:.0f}" text-anchor="middle" font-size="10.5" font-weight="700" '
                 f'fill="white">{s:.0%}</text>')
    src = {"csv": "Positions listed in the CSV (first = main).",
           "lineups": "From starting line-ups: % of minutes in each position.",
           "squad": "Squad position (line-up data not available yet).",
           "est": "Estimated position (no squad data yet).", "gk": "Goalkeeper."}.get(p.get("pos_src"), "")
    return f"""<div class="fx-card"><div class="fx-title">POSITIONS</div>
      <div style="text-align:center"><svg width="{W}" height="{H}" viewBox="0 0 {W} {H}">{lines}{dots}</svg></div>
      <div class="fx-note">{src} Attacking upwards; yellow ring = main position.</div></div>"""


def similar_card(sims):
    if sims is None or not len(sims):
        return ""
    rows = ""
    for _, r in sims.iterrows():
        age = "" if pd.isna(r.get("age")) else f" · {int(r['age'])}"
        rows += f"""<div class="fx-sim"><img src="{crest_url(r['team_id'])}" title="Similarity 0–100 (not a percentile)">
          <div style="flex:1"><div style="font-weight:700; color:{INK}">{esc(r['player'])}</div>
          <div style="font-size:12px; color:{MUTED}">{esc(r['team'])}, {esc(r['league'])}{age}</div></div>
          <div style="width:90px" class="fx-bar"><div style="width:{r['sim']:.0f}%; background:{NAVY}"></div></div>
          <div style="width:30px; text-align:right; font-weight:800; color:{INK}">{r['sim']:.0f}</div></div>"""
    return (f'<div class="fx-card"><div class="fx-title">SIMILAR PROFILES</div>{rows}'
            f'<div class="fx-note">Similarity score 0–100 (100 = identical profile). Not a percentile.</div></div>')
