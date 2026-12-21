"""Carga de datos FotMob, roles por posición, percentiles, Z-Rating y similitud."""
import os

import numpy as np
import pandas as pd

RAW = "https://raw.githubusercontent.com/ddelgadom89"
LOCAL = os.environ.get("DATA_LOCAL")  # pruebas en local con los repos clonados

EK, CZ, SK, T5 = (f"{RAW}/fotmob-ekstraklasa/main/data", f"{RAW}/fotmob-czech-1liga/main/data",
                  f"{RAW}/fotmob-slovakia/main/data/slovakia", f"{RAW}/fotmob-top5/main/data")

# nombre -> archivos de jugadores de campo, porteros, posiciones, id FotMob, big five
LEAGUES = {
    "Ekstraklasa": dict(files=[f"{EK}/fotmob_attack_latest.csv", f"{EK}/fotmob_defence_latest.csv"],
                        gk=f"{EK}/fotmob_gk_latest.csv", positions=f"{EK}/positions.csv", fid=196, big5=False,
                        lineups=EK, lkey="ekstraklasa", teams=f"{EK}/fotmob_teams_latest.csv"),
    "Czech 1. liga": dict(files=[f"{CZ}/fotmob_attack_latest.csv", f"{CZ}/fotmob_defence_latest.csv"],
                          gk=f"{CZ}/fotmob_gk_latest.csv", positions=f"{CZ}/positions.csv", fid=122, big5=False,
                          lineups=CZ, lkey="czech", teams=f"{CZ}/fotmob_teams_latest.csv"),
    "Slovakia 1. liga": dict(files=[f"{SK}/fotmob_attack_latest.csv", f"{SK}/fotmob_defence_latest.csv"],
                             gk=f"{SK}/fotmob_gk_latest.csv",
                             positions=f"{RAW}/fotmob-slovakia/main/data/positions.csv", fid=176, big5=False,
                             lineups=f"{RAW}/fotmob-slovakia/main/data", lkey="slovakia",
                             teams=f"{SK}/fotmob_teams_latest.csv"),
}
for name, slug, fid in [("Premier League", "premier_league", 47), ("LaLiga", "laliga", 87),
                        ("Serie A", "serie_a", 55), ("Bundesliga", "bundesliga", 54), ("Ligue 1", "ligue_1", 53)]:
    LEAGUES[name] = dict(files=[f"{T5}/{slug}_players_latest.csv"], gk=f"{T5}/{slug}_gk_latest.csv",
                         positions=f"{T5}/positions.csv", fid=fid, big5=True, lineups=T5, lkey=slug,
                         teams=f"{T5}/{slug}_teams_latest.csv")
LG = f"{RAW}/fotmob-ligas/main/data"
for name, slug, fid in [("Serie B", "serie_b", 86), ("LaLiga 2", "laliga2", 140), ("Liga Portugal", "primeira_liga", 61),
                        ("Eliteserien", "eliteserien", 59), ("Allsvenskan", "allsvenskan", 67),
                        ("Superligaen", "superligaen", 46), ("Veikkausliiga", "veikkausliiga", 51)]:
    LEAGUES[name] = dict(files=[f"{LG}/{slug}/players_latest.csv"], gk=f"{LG}/{slug}/gk_latest.csv",
                         positions=f"{LG}/positions.csv", fid=fid, big5=False, lineups=LG, lkey=slug,
                         teams=f"{LG}/{slug}/teams_latest.csv")
EU = f"{RAW}/fotmob-ligas-europa/main/data"
for name, slug, fid in [("Eredivisie", "eredivisie", 57), ("Pro League (BEL)", "belgium", 40),
                        ("Bundesliga (AUT)", "austria", 38), ("Super League (SUI)", "switzerland", 69),
                        ("HNL (CRO)", "croatia", 252), ("SuperLiga (SRB)", "serbia", 182),
                        ("Super League (GRE)", "greece", 135), ("Süper Lig", "turkey", 71),
                        ("Championship", "championship", 48), ("2. Bundesliga", "bundesliga2", 146),
                        ("Ligue 2", "ligue2", 110), ("Scottish Premiership", "scotland", 64)]:
    LEAGUES[name] = dict(files=[f"{EU}/{slug}/players_latest.csv"], gk=f"{EU}/{slug}/gk_latest.csv",
                         positions=f"{EU}/positions.csv", fid=fid, big5=False, lineups=EU, lkey=slug,
                         teams=f"{EU}/{slug}/teams_latest.csv")
EE = f"{RAW}/fotmob-ligas-este/main/data"
# Hungría, Bulgaria, Eslovenia, Chipre y Ucrania: FotMob solo publica goles, asistencias y tarjetas -> fuera
for name, slug, fid in [("Liga I (ROU)", "romania", 189)]:
    LEAGUES[name] = dict(files=[f"{EE}/{slug}/players_latest.csv"], gk=f"{EE}/{slug}/gk_latest.csv",
                         positions=f"{EE}/positions.csv", fid=fid, big5=False, lineups=EE, lkey=slug,
                         teams=f"{EE}/{slug}/teams_latest.csv")
MY_LEAGUES = [k for k, v in LEAGUES.items() if not v["big5"]]
BIG5 = [k for k, v in LEAGUES.items() if v["big5"]]

# --- posiciones -------------------------------------------------------------
ROLE_LABEL = {"GK": "Goalkeeper", "CB": "Centre-back", "FB": "Full-back", "DM": "Defensive midfielder",
              "CM": "Central midfielder", "AM": "Attacking midfielder", "W": "Winger", "ST": "Striker"}
POOL_OF = {"GK": "GK", "CB": "CB", "FB": "FB", "DM": "DM", "CM": "CAM", "AM": "CAM", "W": "W", "ST": "ST"}
POOL_LABEL = {"CAM": "Central & attacking midfielders", "W": "Wingers", "ST": "Strikers",
              "DM": "Defensive midfielders", "FB": "Full-backs & wing-backs", "CB": "Centre-backs", "GK": "Goalkeepers"}
POOL_SHORT = {"CAM": "central & attacking midfielders", "W": "wingers", "ST": "strikers",
              "DM": "defensive midfielders", "FB": "full-backs & wing-backs", "CB": "centre-backs", "GK": "goalkeepers"}


def role_of(code):
    """Código FotMob (fila*10 + columna en la pizarra) -> rol."""
    if pd.isna(code):
        return None
    c = int(code)
    row, col = divmod(c, 10)
    if row <= 1:
        return "GK" if c == 11 else None
    if row in (2, 3, 4, 5):
        return "CB" if 3 <= col <= 7 and row != 5 else "FB"
    if row == 6:
        return "FB" if col <= 2 or col >= 8 else "DM"  # 62/68 = carrileros de un 3-4-x
    if row == 7:
        return "CM" if 3 <= col <= 7 else "W"
    if row in (8, 9):
        return "AM" if 4 <= col <= 6 else "W"
    if row == 10:
        return "ST" if 4 <= col <= 6 else "W"
    return "ST"


# --- métricas ---------------------------------------------------------------
# key: (etiqueta, columna, tipo)  tipo: tot -> total a p90 | p90 | pct (no se rellena)
OUT_METRICS = {
    "goals": ("Goals", "goals", "tot"), "xg": ("xG", "expected_goals", "tot"),
    "shots": ("Shots", "total_scoring_att", "p90"), "sot": ("Shots on target", "ontarget_scoring_att", "p90"),
    "box": ("Touches in box", "touches_in_opp_box", "p90"),
    "assists": ("Assists", "goal_assist", "tot"), "xa": ("xA", "expected_assists", "tot"),
    "chances": ("Chances created", "total_att_assist", "tot"),
    "bigch": ("Big chances created", "big_chance_created", "tot"),
    "drib": ("Successful dribbles", "won_contest", "p90"), "dribpct": ("Dribble success", "won_contest_sub", "pct"),
    "passes": ("Accurate passes", "accurate_pass", "p90"), "passpct": ("Pass accuracy", "accurate_pass_sub", "pct"),
    "long": ("Accurate long balls", "accurate_long_balls", "p90"),
    "longpct": ("Long ball accuracy", "accurate_long_balls_sub", "pct"),
    "recov": ("Ball recoveries", "ball_recovery", "p90"), "tackles": ("Tackles", "total_tackle", "p90"),
    "inter": ("Interceptions", "interception", "p90"), "clear": ("Clearances", "effective_clearance", "p90"),
    "blocks": ("Blocks", "outfielder_block", "p90"), "poss3": ("Possession won, final third", "poss_won_att_3rd", "p90"),
}
GK_METRICS = {
    "savepct": ("Save %", "_save_percentage", "pct"), "gp": ("Goals prevented", "_goals_prevented", "tot"),
    "saves": ("Saves", "saves", "p90"), "gc": ("Goals conceded", "goals_conceded", "p90"),
    "cspct": ("Clean sheet %", None, "pct"), "claims": ("High claims", "total_high_claim", "p90"),
    "sweeper": ("Sweeper actions", "total_keeper_sweeper", "p90"), "gkpass": ("Accurate passes", "accurate_pass", "p90"),
}
INVERT = {"gc"}
# cuota del jugador en la producción de su equipo (p90 del jugador / media por partido del equipo)
SHARE = {"sh_xg": ("xG share", "xg"), "sh_goals": ("Goals share", "goals"),
         "sh_sot": ("Shots on target share", "sot"), "sh_bigch": ("Big chances created share", "bigch"),
         "sh_box": ("Box touches share", "box"), "sh_passes": ("Passes share", "passes")}
LABEL = {k: v[0] for k, v in {**OUT_METRICS, **GK_METRICS}.items()}
LABEL.update({k: v[0] for k, v in SHARE.items()})
# del mapa de tiros (por 90): goles y xG de cabeza, goles y xG a balón parado (córner, falta, saque)
SHOT_KEYS = ["hdr_goals", "hdr_xg", "sp_goals", "sp_xg"]
SHOT_LABEL = {"hdr_goals": "Headed goals", "hdr_xg": "Headed xG", "sp_goals": "Set-piece goals",
              "sp_xg": "Set-piece xG"}
LABEL.update(SHOT_LABEL)
PCT_KEYS = {k for k, v in {**OUT_METRICS, **GK_METRICS}.items() if v[2] == "pct"} | set(SHARE)

DEF_STD = ["recov", "tackles", "inter", "poss3"]
DEF_BACK = ["tackles", "inter", "clear", "blocks", "recov"]
OUT_PILLARS = {"Attacking": ["goals", "xg", "shots", "box"], "Creating": ["assists", "xa", "chances", "bigch"],
               "On the ball": ["drib", "passes", "passpct", "long"], "Defending": DEF_STD}
GK_PILLARS = {"Shot stopping": ["savepct", "gp", "saves"], "Results": ["gc", "cspct"],
              "Box & sweeping": ["claims", "sweeper"], "Distribution": ["gkpass"]}
PILLAR_SHORT = {"Attacking": "ATT", "Creating": "CRE", "On the ball": "BALL", "Defending": "DEF",
                "Shot stopping": "STOP", "Results": "RES", "Box & sweeping": "BOX", "Distribution": "DIST"}
# peso de cada pilar en el Z-Rating según la posición (centrocampistas: media simple)
WEIGHTS = {"CAM": [1, 1, 1, 1], "W": [.35, .3, .25, .1], "ST": [.5, .25, .15, .1], "DM": [.1, .2, .35, .35],
           "FB": [.15, .25, .25, .35], "CB": [.1, .1, .3, .5], "GK": [.45, .25, .2, .1]}


def pillars_for(pool):
    if pool == "GK":
        return GK_PILLARS
    p = dict(OUT_PILLARS)
    if pool in ("CB", "FB"):
        p["Defending"] = DEF_BACK
    return p


# --- carga ------------------------------------------------------------------
_CACHE = {}


def _read(url):
    if url in _CACHE:
        c = _CACHE[url]
        return None if c is None else c.copy()
    _CACHE[url] = df = _read_raw(url)
    return None if df is None else df.copy()


def _read_full(url):
    """Lee un *_latest.csv; si FotMob devolvió una foto incompleta (minutos a 0, p. ej. en el parón),
    usa la última foto completa del *_history.csv del mismo repo."""
    df = _read(url)
    if df is None or "minutes" not in df or pd.to_numeric(df["minutes"], errors="coerce").fillna(0).sum() > 0 \
            or "_latest" not in str(url):
        return df
    hist = _read(str(url).replace("_latest", "_history"))
    if hist is None or "fecha" not in hist or "minutes" not in hist:
        return df
    ok = hist.groupby("fecha")["minutes"].apply(lambda m: pd.to_numeric(m, errors="coerce").fillna(0).sum() > 0)
    ok = ok[ok]
    if ok.empty:
        return df
    snap = hist[hist["fecha"] == ok.index.max()].dropna(axis=1, how="all").copy()
    return snap


def _read_raw(url):
    if not url:
        return None
    path = url
    if LOCAL:
        rel = url.replace(RAW + "/", "")
        repo, rest = rel.split("/main/", 1)
        path = os.path.join(LOCAL, repo, rest)
        if not os.path.exists(path):
            return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def _num(raw, col):
    return raw[col] if col and col in raw else pd.Series(np.nan, index=raw.index)


def _metrics(raw, spec):
    out = {}
    mins = raw["minutes"].clip(lower=1)
    for key, (_, col, kind) in spec.items():
        s = _num(raw, col).astype(float)
        if kind != "pct" and s.notna().any():
            s = s.fillna(0)  # FotMob no lista a quien no llega al top -> 0
        if kind == "tot":
            s = s / mins * 90
        out[key] = s
    return pd.DataFrame(out, index=raw.index)


def season_of(date):
    try:
        d = pd.Timestamp(date)
        y = d.year if d.month >= 7 else d.year - 1
        return f"{y}/{(y + 1) % 100:02d}"
    except Exception:
        return ""


def load_league(name, cfg):
    """-> (jugadores de campo, porteros) con columnas comunes y métricas."""
    frames = [f for f in (_read_full(u) for u in cfg["files"]) if f is not None]
    if not frames:
        return None, None
    raw = frames[0]
    for f in frames[1:]:
        new = [c for c in f.columns if c not in raw.columns or c == "player_id"]
        raw = raw.merge(f[new], on="player_id", how="outer")
        for c in ("player", "team_id", "team", "minutes", "matches", "position", "grupo", "fecha"):
            if c in f.columns and c in raw.columns and c != "player_id":
                raw[c] = raw[c].fillna(raw["player_id"].map(f.drop_duplicates("player_id").set_index("player_id")[c]))
    if "position" not in raw:
        raw["position"] = np.nan
    raw["pos_src"] = np.where(raw["position"].notna(), "squad", None)
    pos = _read(cfg["positions"])
    if pos is not None and "position" in pos:
        raw["position"] = raw["position"].fillna(raw["player_id"].map(pos.drop_duplicates("player_id")
                                                                      .set_index("player_id")["position"]))
        raw["pos_src"] = np.where(raw["position"].notna(), "squad", None)
    # edad, altura, valor (de las plantillas)
    bio = pos.drop_duplicates("player_id").set_index("player_id") if pos is not None else None
    today = pd.Timestamp.today()
    for c in ("age", "height", "market_value", "country", "birth_date"):
        raw[c] = raw["player_id"].map(bio[c]) if bio is not None and c in bio else np.nan
    dob = pd.to_datetime(raw["birth_date"], errors="coerce")
    raw["age"] = ((today - dob).dt.days / 365.25).where(dob.notna(), pd.to_numeric(raw["age"], errors="coerce"))
    # posición real según alineaciones (la más jugada en minutos): tiene prioridad
    raw["pos_share"] = np.nan
    raw["pos_breakdown"] = None
    lp = _read(f"{cfg['lineups']}/player_positions.csv") if cfg.get("lineups") else None
    if lp is not None and "position" in lp:
        lp = lp.drop_duplicates("player_id").set_index("player_id")
        hit = raw["player_id"].isin(lp.index)
        raw.loc[hit, "position"] = raw.loc[hit, "player_id"].map(lp["position"])
        raw.loc[hit, "pos_share"] = raw.loc[hit, "player_id"].map(lp["position_share"])
        if "positions" in lp:
            raw.loc[hit, "pos_breakdown"] = raw.loc[hit, "player_id"].map(lp["positions"])
        raw.loc[hit, "pos_src"] = "lineups"
    tf = _read(f"{cfg['lineups']}/team_formations.csv") if cfg.get("lineups") else None
    if tf is not None and "league" not in tf:
        tf = None
    if tf is not None:
        tf = tf[tf["league"] == cfg["lkey"]].drop_duplicates("team_id").set_index("team_id")
    updated = str(raw["fecha"].max()) if "fecha" in raw else ""

    gkraw = _read(cfg["gk"])
    gk_ids = set(gkraw["player_id"]) if gkraw is not None else set()

    base_cols = ["player_id", "player", "team_id", "team", "minutes", "matches"]
    out = raw[base_cols].copy()
    out["position"] = raw["position"]
    out["pos_src"], out["pos_share"], out["pos_breakdown"] = raw["pos_src"], raw["pos_share"], raw["pos_breakdown"]
    for c in ("age", "height", "market_value", "country"):
        out[c] = raw[c]
    out["role"] = out["position"].map(role_of)
    out["pos_est"] = False
    out["rating"] = _num(raw, "rating")
    out["goals_tot"] = _num(raw, "goals").fillna(0)
    out["assists_tot"] = _num(raw, "goal_assist").fillna(0)
    out["xg_tot"] = _num(raw, "expected_goals")
    out["xa_tot"] = _num(raw, "expected_assists")
    out = pd.concat([out, _metrics(raw, OUT_METRICS)], axis=1)
    out = out[(out["role"] != "GK") & ~out["player_id"].isin(gk_ids)]
    # remates de cabeza y a balón parado (mapa de tiros de cada partido: data/player_shots.csv)
    ps = _read(f"{cfg['lineups']}/player_shots.csv") if cfg.get("lineups") else None
    if ps is not None and "league" in ps:
        ps = ps[ps["league"] == cfg["lkey"]].drop_duplicates("player_id").set_index("player_id")
        if len(ps):
            mins = out["minutes"].where(out["minutes"] > 0)
            for c in SHOT_KEYS:
                tot = out["player_id"].map(ps[c]).fillna(0) if c in ps else np.nan
                out[c + "_tot"] = tot
                out[c] = tot / mins * 90

    gk = None
    if gkraw is not None and len(gkraw):
        gk = gkraw[base_cols].copy()
        gk["position"], gk["role"], gk["pos_est"], gk["pos_src"], gk["pos_share"] = 11, "GK", False, "gk", np.nan
        gk["pos_breakdown"] = "11:1.00"
        for c in ("age", "height", "market_value", "country"):
            gk[c] = gkraw["player_id"].map(raw.drop_duplicates("player_id").set_index("player_id")[c]) \
                if c in raw else np.nan
            if bio is not None and c in bio:
                gk[c] = gk[c].fillna(gkraw["player_id"].map(bio[c]))
        dobg = pd.to_datetime(gkraw["player_id"].map(bio["birth_date"]), errors="coerce") \
            if bio is not None and "birth_date" in bio else None
        if dobg is not None:
            gk["age"] = ((today - dobg).dt.days / 365.25).where(dobg.notna(), pd.to_numeric(gk["age"], errors="coerce"))
        gk["rating"] = _num(gkraw, "rating")
        gk["cs_tot"] = _num(gkraw, "clean_sheet").fillna(0)
        gk["gp_tot"] = _num(gkraw, "_goals_prevented")
        m = _metrics(gkraw, GK_METRICS)
        m["cspct"] = gk["cs_tot"] / gkraw["matches"].clip(lower=1) * 100
        gk = pd.concat([gk, m], axis=1)
    teams = _read(cfg.get("teams"))
    team90 = None
    if teams is not None:
        t = teams.drop_duplicates("team_id").set_index("team_id")
        m = t["matches"].clip(lower=1)
        team90 = pd.DataFrame({
            "xg": t["expected_goals"] / m if "expected_goals" in t else np.nan,
            "goals": t["goals_match"] if "goals_match" in t else np.nan,
            "sot": t["ontarget_scoring_att"] if "ontarget_scoring_att" in t else np.nan,
            "bigch": t["big_chance"] / m if "big_chance" in t else np.nan,
            "box": t["touches_in_opp_box"] / m if "touches_in_opp_box" in t else np.nan,
            "passes": t["accurate_pass"] if "accurate_pass" in t else np.nan,
        }, index=t.index)
    team_poss = (teams.drop_duplicates("team_id").set_index("team_id")["possession_percentage"]
                 if teams is not None and "possession_percentage" in teams else None)
    season = season_of(updated)
    if "season" in raw and raw["season"].notna().any():
        season = str(raw["season"].dropna().iloc[0]).replace("/20", "/")  # 2026/2027 -> 2026/27
    for d in (out, gk):
        if d is not None:
            d["league"], d["updated"], d["season"] = name, updated, season
            d["team_poss"] = d["team_id"].map(team_poss) if team_poss is not None else np.nan
            for sk, (_, base) in SHARE.items():
                if team90 is not None and base in d and d is out:
                    den = d["team_id"].map(team90[base]).replace(0, np.nan)
                    d[sk] = (d[base] / den * 100).clip(upper=100)
                else:
                    d[sk] = np.nan
            d["formation"], d["formation_share"], d["formation_n"] = None, np.nan, np.nan
            if tf is not None:
                d["formation"] = d["team_id"].map(tf["formation"])
                d["formation_share"] = d["team_id"].map(tf["formation_share"])
                d["formation_n"] = d["team_id"].map(tf["matches"])
            d["big5"] = cfg["big5"]
    return out, gk


def estimate_roles(df):
    """Para jugadores sin posición: rol de los 7 vecinos más parecidos entre los que sí la tienen.
    Solo hace falta hasta que el repo tenga data/positions.csv."""
    feats_all = ["goals", "xg", "shots", "sot", "box", "chances", "bigch", "assists", "xa", "drib", "dribpct",
                 "passes", "passpct", "long", "recov", "tackles", "inter", "clear", "blocks", "poss3"]
    Z = df[feats_all].astype(float).groupby(df["league"]).transform(
        lambda s: (s - s.mean()) / (s.std() or 1))
    known = df["role"].notna() & (df["minutes"] >= 300)
    for lg in df.loc[df["role"].isna(), "league"].unique():
        miss = df["role"].isna() & (df["league"] == lg)
        feats = [f for f in feats_all if df.loc[df["league"] == lg, f].notna().any()]
        lab = known.copy()
        for f in feats:  # solo ligas de referencia con todas esas métricas
            lab &= df.groupby("league")[f].transform(lambda s: s.notna().any())
        if not lab.any():
            continue
        A, B = Z.loc[lab, feats].fillna(0).to_numpy(), Z.loc[miss, feats].fillna(0).to_numpy()
        roles = df.loc[lab, "role"].to_numpy()
        d = ((B[:, None, :] - A[None, :, :]) ** 2).sum(-1)
        nn = np.argsort(d, axis=1)[:, :7]
        df.loc[miss, "role"] = [pd.Series(roles[r]).mode().iloc[0] for r in nn]
        df.loc[miss, "pos_est"] = True
        df.loc[miss, "pos_src"] = "est"
    return df


# --- ajuste por posesión --------------------------------------------------------
PADJ_KEYS = ["tackles", "inter", "recov", "clear", "blocks", "poss3"]


def possession_adjust(df):
    """Acciones defensivas ajustadas por posesión: valor × 50 / posesión del rival.
    Un equipo con 60 % de posesión defiende menos minutos: sus jugadores se multiplican por 1,25."""
    out = df.copy()
    f = 50 / (100 - out["team_poss"])
    f = f.where(out["team_poss"].notna() & (out["pool"] != "GK"), 1.0)
    for k in PADJ_KEYS:
        out[k] = out[k] * f
    return out


def team_context(league):
    """Rankings de estilo de cada equipo a partir del archivo de equipos de FotMob (1 = el valor más alto)."""
    cfg = LEAGUES.get(league, {})
    t = _read(cfg.get("teams"))
    if t is None:
        return None
    t = t.drop_duplicates("team_id").set_index("team")
    cols = {"possession": "possession_percentage", "crosses": "accurate_cross", "long balls": "accurate_long_balls",
            "press": "poss_won_att_3rd", "set pieces": "set_piece_goals", "box": "touches_in_opp_box",
            "xg": "expected_goals", "conceded": "expected_goals_conceded"}
    if "expected_goals_conceded" not in t:
        cols["conceded"] = "goals_conceded_match"
    if "expected_goals" not in t:
        cols["xg"] = "goals_match"
    r = pd.DataFrame({k: t[c].rank(ascending=False, method="min") for k, c in cols.items() if c in t}).T
    return r


def load_all():
    _CACHE.clear()
    outs, gks = [], []
    for name, cfg in LEAGUES.items():
        o, g = load_league(name, cfg)
        if o is not None:
            outs.append(o)
        if g is not None:
            gks.append(g)
    out = estimate_roles(pd.concat(outs, ignore_index=True))
    gk = pd.concat(gks, ignore_index=True) if gks else pd.DataFrame()
    df = pd.concat([out, gk], ignore_index=True)
    df["pool"] = df["role"].map(POOL_OF)
    df = df[df["pool"].notna()].copy()
    df["minutes"] = df["minutes"].fillna(0).astype(int)
    df["matches"] = df["matches"].fillna(0).astype(int)
    df["uid"] = df["league"] + ":" + df["player_id"].astype(str)
    return df.set_index("uid")


# --- análisis ---------------------------------------------------------------
def metric_keys(pool):
    return list(GK_METRICS) if pool == "GK" else list(OUT_METRICS)


def has_data(df, keys):
    return [k for k in keys if k in df and df[k].notna().any() and df[k].nunique() > 1]


def analyze(pool_df, pool):
    """Percentiles, z, pilares y Z-Rating dentro de un grupo (misma liga y posición)."""
    keys = has_data(pool_df, metric_keys(pool))
    X = pool_df[keys].astype(float)
    pct = X.rank(pct=True) * 100
    z = (X - X.mean()) / X.std(ddof=0).replace(0, np.nan)
    for k in keys:
        if k in INVERT:
            pct[k] = 100 - pct[k] + 100 / len(X)
            z[k] = -z[k]
    z = z.clip(-3, 3)
    pil = {}
    for name, ks in pillars_for(pool).items():
        ks = [k for k in ks if k in keys]
        if ks:
            pil[name] = 50 + 10 * z[ks].mean(axis=1, skipna=True).fillna(0)
    pil = pd.DataFrame(pil, index=pool_df.index)
    w = dict(zip(pillars_for(pool), WEIGHTS[pool]))
    ww = np.array([w[c] for c in pil.columns], dtype=float)
    zr = (pil.to_numpy() * ww).sum(axis=1) / ww.sum()
    return dict(keys=keys, pct=pct, z=z, pillars=pil, zr=pd.Series(zr, index=pool_df.index))


def league_pool(df, league, pool, minmin):
    return df[(df["league"] == league) & (df["pool"] == pool) & (df["minutes"] >= minmin)]


# Fuerza aproximada de cada liga (1 = Premier League). Estimación propia a partir de coeficientes
# UEFA y Elo de clubes: ajústala si no estás de acuerdo.
LEAGUE_STRENGTH = {
    "Premier League": 1.00, "LaLiga": 0.93, "Serie A": 0.92, "Bundesliga": 0.91, "Ligue 1": 0.85,
    "Liga Portugal": 0.78, "Superligaen": 0.68, "Czech 1. liga": 0.67, "Serie B": 0.66, "LaLiga 2": 0.66,
    "Eliteserien": 0.64, "Ekstraklasa": 0.63, "Allsvenskan": 0.62, "Slovakia 1. liga": 0.55, "Veikkausliiga": 0.50,
    "Eredivisie": 0.80, "Championship": 0.78, "Pro League (BEL)": 0.77, "Süper Lig": 0.74, "Bundesliga (AUT)": 0.72,
    "2. Bundesliga": 0.72, "Super League (SUI)": 0.70, "Super League (GRE)": 0.70, "Ligue 2": 0.68,
    "HNL (CRO)": 0.66, "Scottish Premiership": 0.66, "SuperLiga (SRB)": 0.62,
    "Premier League (UKR)": 0.66, "1. Division (CYP)": 0.62, "Liga I (ROU)": 0.60, "NB I (HUN)": 0.60,
    "First League (BUL)": 0.55, "PrvaLiga (SVN)": 0.55,
}
LEVEL_K = 5.0     # cuántos z vale 1 punto de fuerza de liga (0,29 de diferencia ≈ 1,5 z)
LEVEL_SPAN = 2.5  # diferencia de nivel (en z) que deja la similitud de nivel en 0

# pilar de cada métrica para equilibrar la similitud
SIM_PILLAR = {**{k: "Attacking" for k in ("goals", "xg", "shots", "sot", "box")},
              **{k: "Creating" for k in ("assists", "xa", "chances", "bigch")},
              **{k: "On the ball" for k in ("drib", "dribpct", "passes", "passpct", "long", "longpct")},
              **{k: "Defending" for k in ("recov", "tackles", "inter", "clear", "blocks", "poss3")},
              **{k: "Shot stopping" for k in ("savepct", "gp", "saves")},
              **{k: "Results" for k in ("gc", "cspct")},
              **{k: "Box & sweeping" for k in ("claims", "sweeper")}, "gkpass": "Distribution"}


def similar(df, uid, pool, minmin, leagues, n=5, w_profile=0.7, filt=None):
    """Perfiles similares.
    1) z-score de cada métrica dentro de su liga y posición
    2) cada pilar pesa lo mismo (peso de una métrica = 1 / nº de métricas de su pilar)
    3) perfil = similitud coseno ponderada; nivel = calidad dentro de la liga + fuerza de la liga
    4) similitud final = w_profile·perfil + (1−w_profile)·nivel, y en qué se parecen / diferencian
    """
    me = df.loc[uid]
    cand = df[(df["league"].isin(set(leagues) | {me["league"]})) & (df["pool"] == pool) & (df["minutes"] >= minmin)]
    own = has_data(cand[cand["league"] == me["league"]], metric_keys(pool))
    keys = [k for k in own if all(cand.loc[cand["league"] == lg, k].notna().any()
                                  for lg in cand["league"].unique())]
    Z = cand[keys].astype(float).groupby(cand["league"]).transform(
        lambda s: (s - s.mean()) / (s.std(ddof=0) or 1)).fillna(0).clip(-3, 3)
    for k in keys:
        if k in INVERT:
            Z[k] = -Z[k]
    cnt = pd.Series([SIM_PILLAR.get(k, k) for k in keys]).value_counts()
    w = np.array([1 / cnt[SIM_PILLAR.get(k, k)] for k in keys])
    sw = np.sqrt(w)
    M = Z.to_numpy() * sw
    v = Z.loc[uid].to_numpy() * sw
    prof = M @ v / (np.linalg.norm(M, axis=1) * np.linalg.norm(v) + 1e-9)
    prof = np.clip(prof * 100, 0, 100)
    # nivel: media ponderada de z (calidad en su liga) + ajuste por fuerza de liga
    q = (Z.to_numpy() * w).sum(axis=1) / w.sum()
    strength = cand["league"].map(LEAGUE_STRENGTH).fillna(0.6).to_numpy()
    lvl = q + LEVEL_K * (strength - 1)
    me_lvl = lvl[list(cand.index).index(uid)]
    lsim = np.clip(100 * (1 - np.abs(lvl - me_lvl) / LEVEL_SPAN), 0, 100)
    res = cand.assign(profile=prof, level=lsim, level_gap=lvl - me_lvl,
                      sim=w_profile * prof + (1 - w_profile) * lsim)
    res = res[(res.index != uid) & (res["league"].isin(leagues))]
    if filt is not None:
        res = filt(res)
    res = res.sort_values("sim", ascending=False).head(n).copy()
    # en qué se parecen: ambos destacan (mismo signo) | en qué difieren: mayor distancia
    zm = Z.loc[uid]
    shared, differs = [], []
    for u in res.index:
        zo = Z.loc[u]
        both = pd.Series({k: min(abs(zm[k]), abs(zo[k])) if zm[k] * zo[k] > 0 else 0 for k in keys})
        both = both[both >= 0.4].sort_values(ascending=False)
        shared.append(", ".join(LABEL[k] if LABEL[k].startswith("x") else LABEL[k].lower() for k in both.index[:3]))
        d = (zo - zm).abs().idxmax()
        differs.append(f"{LABEL[d] if LABEL[d].startswith('x') else LABEL[d].lower()} "
                       f"({'more' if zo[d] > zm[d] else 'less'})")
    res["shared"], res["differs"] = shared, differs
    return res, len(keys)


# --- roles (rankings tipo "Complete wingers") ----------------------------------
# pool -> (título, (nombre eje X, {métrica: peso}, descripción), (eje Y ...))
ROLES = {
    "W": ("Complete wingers", ("Box threat", {"xg": .35, "box": .25, "xa": .2, "chances": .2}),
          ("Beats his man", {"drib": .6, "dribpct": .4})),
    "ST": ("Complete strikers", ("Finishing", {"goals": .35, "xg": .3, "sot": .2, "shots": .15}),
           ("Link-up", {"xa": .3, "chances": .3, "passes": .2, "drib": .2})),
    "CAM": ("Complete midfielders", ("Creation", {"xa": .3, "chances": .3, "bigch": .2, "assists": .2}),
            ("Ball progression", {"passes": .3, "long": .25, "drib": .25, "passpct": .2})),
    "DM": ("Complete No. 6s", ("Ball winning", {"tackles": .3, "inter": .3, "recov": .25, "poss3": .15}),
           ("Distribution", {"passes": .4, "passpct": .3, "long": .3})),
    "FB": ("Complete full-backs", ("Defending", {"tackles": .3, "inter": .25, "recov": .25, "clear": .2}),
           ("Attacking", {"chances": .35, "xa": .25, "drib": .2, "box": .2})),
    "CB": ("Complete centre-backs", ("Defending", {"clear": .3, "inter": .25, "tackles": .25, "blocks": .2}),
           ("On the ball", {"passes": .4, "passpct": .3, "long": .3})),
    "GK": ("Complete goalkeepers", ("Shot stopping", {"savepct": .4, "gp": .4, "saves": .2}),
           ("Command of the box", {"claims": .5, "sweeper": .5})),
}


def _minmax(s):
    lo, hi = s.min(), s.max()
    return (s - lo) / (hi - lo) * 100 if hi > lo else s * 0 + 50


# Combinaciones de ejes por posición para el cuadrante y el ranking de rol: (título, (eje X, pesos), (eje Y, pesos))
ROLE_PRESETS = {
    "W": [ROLES["W"],
          ("Inside forwards", ("Goal threat", {"xg": .4, "shots": .3, "box": .3}),
           ("Carrying", {"drib": .6, "dribpct": .4})),
          ("Creative wingers", ("Chance creation", {"xa": .35, "chances": .35, "bigch": .3}),
           ("Dribbling", {"drib": .6, "dribpct": .4})),
          ("Two-way wingers", ("Final-third output", {"xg": .3, "xa": .3, "chances": .2, "box": .2}),
           ("Defensive work", {"poss3": .4, "recov": .3, "tackles": .3})),
          ("Wide playmakers", ("Creation", {"xa": .35, "chances": .35, "bigch": .3}),
           ("Ball security", {"passpct": .5, "passes": .5}))],
    "ST": [ROLES["ST"],
           ("Box strikers", ("Box presence", {"box": .5, "xg": .5}), ("Shot volume", {"shots": .5, "sot": .5})),
           ("Clinical finishers", ("Chance quality", {"xg": .6, "box": .4}), ("Goals scored", {"goals": 1})),
           ("Pressing forwards", ("Goal threat", {"xg": .4, "goals": .3, "shots": .3}),
            ("Pressing", {"poss3": .5, "recov": .3, "tackles": .2})),
           ("False nines", ("Creation", {"xa": .35, "chances": .35, "bigch": .3}),
            ("Ball involvement", {"passes": .5, "drib": .3, "passpct": .2})),
           ("Aerial strikers", ("Box presence", {"box": .5, "xg": .5}),
            ("Aerial threat", {"hdr_xg": .5, "hdr_goals": .3, "sp_xg": .2}))],
    "CAM": [ROLES["CAM"],
            ("Goal-scoring midfielders", ("Goal threat", {"xg": .4, "shots": .3, "box": .3}),
             ("Creation", {"xa": .35, "chances": .35, "bigch": .3})),
            ("Box-to-box midfielders", ("Attacking output", {"xg": .3, "xa": .3, "box": .2, "shots": .2}),
             ("Defensive work", {"recov": .35, "tackles": .35, "inter": .3})),
            ("Deep playmakers", ("Distribution", {"passes": .4, "long": .35, "passpct": .25}),
             ("Ball winning", {"recov": .4, "inter": .3, "tackles": .3})),
            ("Dribblers vs passers", ("Carrying", {"drib": .6, "dribpct": .4}),
             ("Passing", {"passes": .5, "passpct": .5}))],
    "DM": [ROLES["DM"],
           ("Destroyers", ("Tackling", {"tackles": .6, "recov": .4}), ("Reading the game", {"inter": .6, "blocks": .4})),
           ("Regista", ("Distribution", {"passes": .4, "long": .4, "passpct": .2}),
            ("Creation", {"chances": .5, "xa": .5})),
           ("Pressing No. 6s", ("Winning it high", {"poss3": .6, "recov": .4}),
            ("Ball security", {"passpct": .5, "passes": .5}))],
    "FB": [ROLES["FB"],
           ("Wing-backs", ("Final-third output", {"chances": .3, "xa": .3, "box": .2, "drib": .2}),
            ("Ball progression", {"long": .4, "passes": .3, "drib": .3})),
           ("Inverted full-backs", ("Build-up", {"passes": .5, "passpct": .5}),
            ("Defending", {"tackles": .3, "inter": .3, "recov": .2, "clear": .2})),
           ("Aggressive full-backs", ("Creation", {"chances": .4, "xa": .4, "bigch": .2}),
            ("Pressing", {"poss3": .5, "tackles": .3, "recov": .2}))],
    "CB": [ROLES["CB"],
           ("Front-foot vs readers", ("Front-foot defending", {"tackles": .6, "recov": .4}),
            ("Reading the game", {"inter": .6, "blocks": .4})),
           ("Box defenders", ("Box defending", {"clear": .5, "blocks": .5}),
            ("Ball playing", {"long": .5, "passes": .5})),
           ("Progressive centre-backs", ("Long passing", {"long": .6, "passpct": .4}), ("Carrying", {"drib": 1})),
           ("Set-piece centre-backs", ("Defending", {"clear": .4, "blocks": .3, "inter": .3}),
            ("Set-piece threat", {"sp_xg": .4, "hdr_xg": .4, "hdr_goals": .2}))],
    "GK": [ROLES["GK"],
           ("Shot-stopping vs results", ("Shot stopping", {"savepct": .5, "gp": .5}),
            ("Results", {"gc": .5, "cspct": .5})),
           ("Modern keepers", ("Distribution", {"gkpass": 1}), ("Sweeping", {"sweeper": .6, "claims": .4})),
           ("Busy vs efficient", ("Workload", {"saves": 1}), ("Efficiency", {"savepct": .5, "gp": .5}))],
}


def load_shots(league):
    """Tiros de la liga (mapa de tiros de FotMob) con coordenadas; None si el repo aún no las tiene.
    Añade opp_id (el rival en ese partido) y escala a un campo de 105 x 68."""
    cfg = LEAGUES.get(league, {})
    if not cfg.get("lineups"):
        return None
    sh = _read(f"{cfg['lineups']}/shots.csv")
    if sh is None or "x" not in sh or "league" not in sh:
        return None
    sh = sh[(sh["league"] == cfg["lkey"]) & sh["player_id"].notna() & sh["x"].notna()].copy()
    if sh.empty:
        return None
    sh = sh[~sh["own_goal"].astype(str).str.lower().isin(["true", "1"])]
    for c in ("x", "y", "xg", "xgot"):
        if c in sh:
            sh[c] = pd.to_numeric(sh[c], errors="coerce")
    if sh["x"].max() <= 100.5 and sh["y"].max() <= 100.5 and sh["y"].max() > 68.5:  # escala 0–100
        sh["x"], sh["y"] = sh["x"] * 1.05, sh["y"] * 0.68
    sh["player_id"] = sh["player_id"].astype(int)
    teams = sh.groupby("match_id")["team_id"].agg(lambda s: list(set(s.dropna())))
    sh["opp_id"] = [next((t for t in teams.get(m, []) if t != tid), np.nan) for m, tid in zip(sh["match_id"],
                                                                                           sh["team_id"])]
    sh["goal"] = sh["event"].str.lower().eq("goal")
    sh["header"] = sh["shot_type"].str.lower().str.contains("head")
    sit = sh["situation"].str.lower()
    sh["penalty"] = sit.eq("penalty")
    sh["set_piece"] = sit.isin(["fromcorner", "setpiece", "freekick", "throwinsetpiece"])
    return sh


def role_pct(pool_df, pool, an=None):
    """Percentiles del análisis + los del mapa de tiros (cabeza y balón parado) si el repo los tiene."""
    an = an or analyze(pool_df, pool)
    pct = an["pct"].copy()
    for k in SHOT_KEYS:
        if k in pool_df and pool_df[k].notna().sum() >= 8 and pool_df[k].nunique() > 1:
            pct[k] = pool_df[k].rank(pct=True) * 100
    return pct


def preset_ok(spec, pct):
    """La combinación tiene al menos una métrica con datos en cada eje."""
    return all(any(k in pct and pct[k].notna().any() for k in w) for _, w in (spec[1], spec[2]))


def role_scores(pool_df, pool, spec=None):
    title, (xa, xw), (ya, yw) = spec or ROLES[pool]
    if xa == ya:
        ya = ya + " (Y)"
    pct = role_pct(pool_df, pool)
    used = {}
    out = pd.DataFrame(index=pool_df.index)
    for name, w in ((xa, xw), (ya, yw)):
        w = {k: v for k, v in w.items() if k in pct and pct[k].notna().any()}
        used[name] = w
        tot = sum(w.values())
        out[name] = _minmax(sum(pct[k].fillna(50) * v for k, v in w.items()) / tot) if w else 50
    out["Index"] = _minmax((out[xa] + out[ya]) / 2)
    k1 = max(used[xa], key=used[xa].get) if used[xa] else None
    k2 = max(used[ya], key=used[ya].get) if used[ya] else None
    out["k1"] = pct[k1] if k1 else np.nan
    out["k2"] = pct[k2] if k2 else np.nan
    return out.round(0), dict(title=title, x=xa, y=ya, used=used, k1=k1, k2=k2)
