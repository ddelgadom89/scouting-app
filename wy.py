"""Datos desde un CSV externo (p. ej. export de Wyscout en percentiles) con la misma lógica de la app.

El CSV trae una fila por jugador con Player, Age, League, Position, Team y métricas. Si las métricas vienen
en 0–1 (percentiles) se usan tal cual (×100); si vienen en valores brutos se pasan a percentil dentro de
cada posición.
"""
import io
import re

import numpy as np
import pandas as pd

import data as D

ID_COLS = {"player", "age", "league", "position", "team", "birth country", "team within selected timeframe",
           "minutes played", "matches played", "market value", "contract expires", "height", "foot"}

# posición Wyscout -> código FotMob aproximado (para el mapa) y rol de la app
WY_POS = {
    "GK": 11, "RB": 32, "RCB": 34, "CB": 35, "LCB": 36, "LB": 38, "RB5": 31, "LB5": 39, "RCB3": 34, "LCB3": 36,
    "RWB": 52, "LWB": 58, "DMF": 65, "RDMF": 64, "LDMF": 66, "RCMF": 74, "CMF": 75, "LCMF": 76, "RCMF3": 74,
    "LCMF3": 76, "AMF": 85, "RAMF": 83, "LAMF": 87, "RW": 82, "LW": 88, "RWF": 103, "LWF": 107, "CF": 115,
}

# pilar por palabras clave en el nombre de la columna (minúsculas). Orden = prioridad.
PILLAR_RULES = [
    ("Defending", ["blocked"]),
    ("On the ball", ["fouls suffered"]),
    ("Shot stopping", ["save", "prevented", "conceded", "shots against", "clean sheet"]),
    ("Box & sweeping", ["exits", "aerial duels per 90 (gk)"]),
    ("Creating", ["assist", "xa ", "xa per", "smart pass", "cross", "key pass", "deep completion", "through pass",
                  "passes to penalty", "1st, 2nd, 3rd"]),
    ("Attacking", ["goal", "npxg", "xg", "shot", "touches in box", "conversion", "head"]),
    ("Defending", ["tkl", "tackle", "interception", "defensive", "duel", "aerial", "blocked", "recover", "foul",
                   "card"]),
    ("On the ball", ["dribbl", "progressive", "pass", "acceleration", "received", "carr", "offensive duels"]),
]
GK_WORDS = ["save", "prevented", "conceded", "shots against", "exits", "clean sheet"]
NEGATIVE = ["fouls per 90", "cards per 90", "conceded goals", "shots against", "yellow", "red cards",
            "% of passes\nbeing lateral", "% of passes being lateral"]

# roles por posición: dos ejes con palabras clave (se toman las columnas disponibles que encajen)
ROLE_RULES = {
    "ST": ("Complete strikers", ("Finishing", ["non-penalty goals", "npxg per 90", "conversion", "touches in box",
                                               "shots per 90"]),
           ("Link-up", ["xa per 90", "shot assists", "progressive passes", "passes per 90", "received"])),
    "W": ("Complete wingers", ("Box threat", ["npxg per 90", "touches in box", "xa per 90", "shot assists"]),
          ("Beats his man", ["successful dribbles", "progressive runs", "accelerations", "fouls suffered"])),
    "CAM": ("Complete midfielders", ("Creation", ["xa per 90", "shot assists", "smart passes", "key passes"]),
            ("Ball progression", ["progressive passes", "progressive runs", "accurate passes", "passes per 90"])),
    "DM": ("Complete No. 6s", ("Ball winning", ["tkl+int", "defensive actions", "defensive duels", "interceptions"]),
           ("Distribution", ["passes per 90", "accurate passes", "progressive passes", "long passes"])),
    "FB": ("Complete full-backs", ("Defending", ["tkl+int", "defensive duels", "defensive actions", "interceptions"]),
           ("Attacking", ["crosses", "xa per 90", "progressive runs", "touches in box"])),
    "CB": ("Complete centre-backs", ("Defending", ["defensive duels", "aerial duels won", "tkl+int", "interceptions",
                                                   "shots blocked"]),
           ("On the ball", ["accurate passes", "progressive passes", "long passes", "passes per 90"])),
    "GK": ("Complete goalkeepers", ("Shot stopping", ["save rate", "prevented goals", "goals prevented"]),
           ("Command of the box", ["exits", "aerial"])),
}
VENN_RULES = {"ST": ["npxg per 90", "touches in box", "xa per 90"], "W": ["npxg per 90", "successful dribbles", "xa per 90"],
              "CAM": ["xa per 90", "progressive passes", "successful dribbles"],
              "DM": ["tkl+int", "accurate passes", "progressive passes"],
              "FB": ["crosses", "tkl+int", "progressive runs"], "CB": ["aerial duels won", "tkl+int", "long passes"],
              "GK": ["save rate", "prevented goals", "exits"]}


def slug(c):
    return "wy_" + re.sub(r"[^a-z0-9]+", "_", c.lower()).strip("_")


def clean_label(c):
    return re.sub(r"\s+", " ", c.replace("\n", " ")).strip()


def role_from_positions(pos):
    first = str(pos).split(",")[0].strip().upper()
    code = WY_POS.get(first)
    if code is None:
        return None, None
    return D.role_of(code), code


def season_from_league(league):
    m = re.search(r"(\d{2})[-/](\d{2})\b", str(league))
    if m:
        return f"20{m.group(1)}/{m.group(2)}"
    m = re.search(r"\b(20\d{2})\b", str(league))
    return m.group(1) if m else ""


def parse(files):
    """files: lista de (nombre, bytes). -> (df jugadores, {key: etiqueta}, {key: columna original})."""
    frames = []
    for name, b in files:
        d = pd.read_csv(io.BytesIO(b))
        if d.columns[0].startswith("Unnamed") or d.columns[0] == "":
            d = d.drop(columns=d.columns[0])
        d["__file"] = name
        frames.append(d)
    raw = pd.concat(frames, ignore_index=True)
    cols = {c.lower().strip(): c for c in raw.columns}
    get = lambda *names: next((cols[n] for n in names if n in cols), None)  # noqa: E731
    c_player, c_team, c_league = get("player", "name"), get("team", "club"), get("league", "competition")
    c_pos, c_age = get("position", "positions"), get("age")
    if c_player is None or c_pos is None:
        raise ValueError("El CSV necesita al menos las columnas Player y Position.")
    metric_cols = [c for c in raw.columns if c.lower().strip() not in ID_COLS and c != "__file"
                   and pd.api.types.is_numeric_dtype(raw[c])]
    out = pd.DataFrame({
        "player": raw[c_player].astype(str),
        "team": raw[c_team].astype(str) if c_team else "",
        "league": raw[c_league].astype(str) if c_league else "CSV",
        "age": pd.to_numeric(raw[c_age], errors="coerce") if c_age else np.nan,
        "positions": raw[c_pos].astype(str),
        "country": raw[get("birth country", "passport country", "country")] if get("birth country", "passport country",
                                                                                    "country") else None,
    })
    rp = out["positions"].map(role_from_positions)
    out["role"], out["position"] = rp.map(lambda x: x[0]), rp.map(lambda x: x[1])
    out["pool"] = out["role"].map(D.POOL_OF)
    out["season"] = out["league"].map(season_from_league)
    out["league"] = out["league"].map(lambda s: re.sub(r"\s*\d{2}[-/]\d{2}\s*$", "", s).strip() or s)
    out["team_id"] = np.nan
    out["minutes"] = pd.to_numeric(raw[get("minutes played")], errors="coerce") if get("minutes played") else np.nan
    out["updated"] = pd.Timestamp.today().strftime("%Y-%m-%d")
    labels, origin = {}, {}
    vals = raw[metric_cols].astype(float)
    is_pct = vals.max().max() <= 1.0001 and vals.min().min() >= 0
    for c in metric_cols:
        k = slug(c)
        labels[k], origin[k] = clean_label(c), c
        v = vals[c] * 100 if is_pct else vals[c].groupby(out["pool"]).rank(pct=True) * 100
        if any(w in c.lower() for w in NEGATIVE):
            v = 100 - v
        out[k] = v
    # desglose de posiciones para el mapa: la primera pesa más
    def breakdown(pos):
        codes = [WY_POS.get(x.strip().upper()) for x in str(pos).split(",")]
        codes = [c for c in codes if c]
        if not codes:
            return None
        w = [0.6] + [0.4 / (len(codes) - 1)] * (len(codes) - 1) if len(codes) > 1 else [1.0]
        return ";".join(f"{c}:{x:.2f}" for c, x in zip(codes, w))
    out["pos_breakdown"] = out["positions"].map(breakdown)
    out["pos_src"] = "csv"
    out = out[out["pool"].notna()].copy()
    out.index = [f"CSV:{i}" for i in range(len(out))]
    return out, labels, origin, is_pct


_LABELS = {}


def LBL(k):
    return _LABELS.get(k) or D.LABEL.get(k, str(k))


def register(labels, *modules):
    """Añade las etiquetas del CSV a las de la app (para reutilizar los gráficos).
    Se aplica a todos los módulos `data` que haya en memoria (Streamlit a veces conserva copias antiguas)."""
    _LABELS.clear()
    _LABELS.update(labels)
    mods = {id(D): D}
    for m in modules:
        dm = getattr(m, "D", None)
        if dm is not None:
            mods[id(dm)] = dm
    for dm in mods.values():
        dm.LABEL.update(labels)
        dm.PCT_KEYS.update(labels)


def metric_keys(df, pool, labels):
    keys = []
    for k, lab in labels.items():
        low = lab.lower()
        gk_metric = any(w in low for w in GK_WORDS)
        if (pool == "GK") != gk_metric and not (pool == "GK" and "pass" in low):
            continue
        s = df.loc[df["pool"] == pool, k]
        if s.notna().sum() >= 3 and s.nunique() > 1:
            keys.append(k)
    return keys


def pillar_of(label):
    low = label.lower()
    for name, words in PILLAR_RULES:
        if any(w in low for w in words):
            return name
    return "On the ball"


def pillars(keys, labels, pool):
    order = (["Shot stopping", "Box & sweeping", "On the ball"] if pool == "GK"
             else ["Attacking", "Creating", "On the ball", "Defending"])
    out = {p: [] for p in order}
    for k in keys:
        p = pillar_of(labels[k])
        if pool == "GK" and p not in out:
            p = "On the ball"
        if p in out:
            out[p].append(k)
    return {p: ks for p, ks in out.items() if ks}


def analyze(pool_df, pool, labels):
    """Mismo formato que data.analyze: percentiles, pilares (media de percentiles) y nota global 0–100."""
    keys = metric_keys(pool_df, pool, labels)
    pct = pool_df[keys].astype(float)
    pil_def = pillars(keys, labels, pool)
    pil = pd.DataFrame({p: pct[ks].mean(axis=1) for p, ks in pil_def.items()}, index=pool_df.index)
    w = dict(zip(D.pillars_for(pool), D.WEIGHTS[pool])) if pool != "GK" else {}
    ww = np.array([w.get(c, 1.0) for c in pil.columns], dtype=float)
    score = (pil.to_numpy() * ww).sum(axis=1) / ww.sum()
    return dict(keys=keys, pct=pct, pillars=pil, zr=pd.Series(score, index=pool_df.index), pillar_def=pil_def)


def similar(pool_df, uid, an, n=5):
    keys = an["keys"]
    Z = (pool_df[keys].astype(float) - 50) / 50
    cnt = pd.Series([pillar_of(LBL(k)) for k in keys]).value_counts()
    sw = np.sqrt(np.array([1 / cnt[pillar_of(LBL(k))] for k in keys]))
    M = Z.fillna(0).to_numpy() * sw
    v = Z.loc[uid].fillna(0).to_numpy() * sw
    prof = np.clip(M @ v / (np.linalg.norm(M, axis=1) * np.linalg.norm(v) + 1e-9) * 100, 0, 100)
    lvl = np.clip(100 - np.abs(an["zr"].to_numpy() - an["zr"][uid]) * 2.5, 0, 100)
    res = pool_df.assign(profile=prof, level=lvl, level_gap=(an["zr"] - an["zr"][uid]) / 20,
                         sim=0.7 * prof + 0.3 * lvl).drop(index=uid)
    res = res.sort_values("sim", ascending=False).head(n).copy()
    zm = Z.loc[uid]
    shared, differs = [], []
    for u in res.index:
        zo = Z.loc[u]
        both = pd.Series({k: min(abs(zm[k]), abs(zo[k])) if (zm[k] * zo[k] > 0) else 0 for k in keys}).fillna(0)
        both = both[both >= 0.4].sort_values(ascending=False)
        shared.append(", ".join(LBL(k) for k in both.index[:3]))
        d = (zo - zm).abs().idxmax()
        differs.append(f"{LBL(d)} ({'more' if zo[d] > zm[d] else 'less'})")
    res["shared"], res["differs"] = shared, differs
    return res, len(keys)


def _match(keys, words):
    out = []
    for w in words:
        for k in keys:
            if w in LBL(k).lower() and k not in out:
                out.append(k)
                break
    return out


def role_scores(pool_df, pool, an):
    title, (xa, xw), (ya, yw) = ROLE_RULES[pool]
    pct = an["pct"]
    used = {}
    out = pd.DataFrame(index=pool_df.index)
    for name, words in ((xa, xw), (ya, yw)):
        ks = _match(an["keys"], words)
        used[name] = {k: 1 for k in ks}
        s = pct[ks].mean(axis=1) if ks else pd.Series(50, index=pool_df.index)
        out[name] = D._minmax(s)
    out["Index"] = D._minmax((out[xa] + out[ya]) / 2)
    k1 = next(iter(used[xa]), None)
    k2 = next(iter(used[ya]), None)
    out["k1"] = pct[k1] if k1 else np.nan
    out["k2"] = pct[k2] if k2 else np.nan
    return out.round(0), dict(title=title, x=xa, y=ya, used=used, k1=k1, k2=k2)


def venn_defaults(pool, keys):
    ks = _match(keys, VENN_RULES.get(pool, []))
    return (ks + [k for k in keys if k not in ks])[:3]


# --- escudos: equipo del CSV -> id de FotMob ---------------------------------------
def _norm_team(s):
    import unicodedata
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = s.replace("grod.", "grodzisk").replace("warszawa", "warsaw").replace("bielsko-biala", "bielsko biala")
    s = re.sub(r"\b(fc|cf|sc|ks|fk|sk|ac|afc|club|cd|ud|sv|tsv|vfb|vfl|nk|hnk|gnk|ofk|mks|gks|rks|kks|the)\b", " ", s)
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def match_known(teams, known):
    """known: {nombre FotMob: id}. -> {equipo CSV: id} por nombre normalizado (exacto o muy parecido)."""
    import difflib
    kn = {}
    for name, tid in known.items():
        kn.setdefault(_norm_team(name), tid)
    out = {}
    for t in teams:
        n = _norm_team(t)
        if n in kn:
            out[t] = kn[n]
            continue
        best = difflib.get_close_matches(n, list(kn), n=1, cutoff=0.86)
        if best:
            out[t] = kn[best[0]]
    return out


def search_fotmob(team, session_get):
    """Busca el equipo en el buscador de FotMob. session_get(url) -> objeto JSON o None."""
    import difflib
    import urllib.parse
    term = urllib.parse.quote(re.sub(r"[^\w\s-]", " ", str(team)).strip())
    cands = []
    for url in (f"https://www.fotmob.com/api/search/suggest?term={term}&lang=en",
                f"https://apigw.fotmob.com/searchapi/suggest?term={term}&lang=en",
                f"https://www.fotmob.com/api/data/search/suggest?term={term}&lang=en"):
        j = session_get(url)
        if not j:
            continue

        def walk(o):
            if isinstance(o, dict):
                typ = str(o.get("type", "")).lower()
                if ("team" in typ or "teamId" in o) and (o.get("id") or o.get("teamId")) and o.get("name"):
                    cands.append((str(o["name"]), int(str(o.get("teamId") or o.get("id")).split(",")[0])))
                for v in o.values():
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)
        walk(j)
        if cands:
            break
    if not cands:
        return None
    n = _norm_team(team)
    scored = sorted(cands, key=lambda c: -difflib.SequenceMatcher(None, n, _norm_team(c[0])).ratio())
    best = scored[0]
    return best[1] if difflib.SequenceMatcher(None, n, _norm_team(best[0])).ratio() >= 0.55 else None


# --- contexto de equipo: avisos de style.py (claves FotMob) -> métricas del CSV ------------------
FLAG_MAP = {  # prefijos del nombre de la métrica del CSV (en minúsculas)
    "passes": ["passes per 90", "received passes"], "passpct": ["accurate passes, %", "accurate short / medium passes"],
    "long": ["long passes per 90", "accurate long passes"], "poss3": ["recoveries in", "high recover"],
    "recov": ["recoveries"], "chances": ["shot assists per 90", "key passes"], "xa": ["xa per 90"],
    "assists": ["assists per 90"], "xg": ["npxg per 90", "xg per 90"], "shots": ["shots per 90"],
    "box": ["touches in box"], "goals": ["non-penalty goals", "goals per 90"],
    "tackles": ["successful defensive actions", "tkl+int", "tackles per 90"], "inter": ["interceptions per 90"],
    "clear": ["clearances"], "blocks": ["shots blocked"], "drib": ["successful dribbles per 90"],
    "saves": ["saves per 90", "shots against"], "cspct": ["clean sheets"],
}
POSS_KEYS = {"passes", "tackles", "inter", "recov", "clear", "blocks"}


def map_flags(flags, keys):
    """{clave FotMob: [(dir, frase)]} -> {clave CSV: [(dir, frase)]}.
    Las métricas «PAdj» del CSV ya están ajustadas por posesión: no se marcan por la posesión del equipo."""
    out = {}
    for fk, items in flags.items():
        for word in FLAG_MAP.get(fk, []):
            for k in keys:
                lab = LBL(k).lower()
                if not lab.startswith(word):
                    continue
                its = items
                if lab.startswith("padj"):
                    its = [it for it in items if "possession" not in it[1]]
                if its:
                    out.setdefault(k, []).extend(its)
    return {k: list(dict.fromkeys(v)) for k, v in out.items()}
