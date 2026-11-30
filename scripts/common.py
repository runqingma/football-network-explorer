"""Shared helpers: StatsBomb <-> PFF matching, coordinate conversion, colour ramps."""
import json
import os
import unicodedata

import matplotlib
import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PHD = os.path.dirname(ROOT)
SITE_DATA = os.path.join(ROOT, "docs", "data")
DN = os.path.join(PHD, "defensive-network", "scripts")
CH3 = os.path.join(PHD, "GNN", "ch3", "cache")


def load_vpn():
    with open(os.path.join(SITE_DATA, "vpn.js")) as f:
        return json.loads(f.read()[len("window.VPN_DATA = "):].rstrip().rstrip(";"))


def write_js(path, var, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(f"{var} = ")
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
        f.write(";\n")
    return os.path.getsize(path)


def ramp(cmap, lo, hi, n=9):
    cm = matplotlib.colormaps[cmap]
    return ["#%02x%02x%02x" % tuple(int(255 * c) for c in cm(t)[:3]) for t in np.linspace(lo, hi, n)]


def match_map(vpn):
    """PFF match id -> StatsBomb match id, matched on the pair of teams."""
    meta = pd.read_csv(os.path.join(DN, "meta_worldcup.csv"))
    # Croatia and Morocco met twice, so a pair of teams can have two matches: pair them up in time order
    # (StatsBomb ids grow with the date).
    sb = {}
    for m in sorted(vpn["matches"], key=lambda m: m["id"]):
        sb.setdefault(frozenset((m["home"], m["away"])), []).append(m["id"])
    out = {}
    for r in meta.sort_values("date").itertuples():
        out[int(r.match_id)] = sb[frozenset((r.home_team_name, r.guest_team_name))].pop(0)
    teams = {**dict(zip(meta.home_team_id, meta.home_team_name)), **dict(zip(meta.guest_team_id, meta.guest_team_name))}
    return out, {int(k): v for k, v in teams.items()}


def _plain(s):
    s = unicodedata.normalize("NFKD", str(s))
    return "".join(c for c in s if not unicodedata.combining(c)).lower().replace("-", " ")


# low fuzzy scores that were checked by hand and are the same person
CHECKED_BY_HAND = {"Hossein Kanaani", "Bono"}


def player_map(pff_players, lineups):
    """{(team, pff_name): statsbomb_full_name}, one-to-one per team via fuzzy scores + Hungarian assignment.

    pff_players: DataFrame with columns team, name. lineups: cached StatsBomb lineups {match: {team: {full: {...}}}}.
    """
    sb_by_team = {}
    for teams in lineups.values():
        for team, players in teams.items():
            for full, v in players.items():
                sb_by_team.setdefault(team, {})[full] = v["nickname"]
    out, weak = {}, []
    for team, grp in pff_players.drop_duplicates(["team", "name"]).groupby("team"):
        pff = list(grp["name"])
        sb = list(sb_by_team.get(team, {}))
        score = np.array([[max(fuzz.token_set_ratio(_plain(p), _plain(s)),
                               fuzz.token_set_ratio(_plain(p), _plain(sb_by_team[team][s])),
                               fuzz.ratio(_plain(p), _plain(sb_by_team[team][s])))
                           for s in sb] for p in pff])
        rows, cols = linear_sum_assignment(-score)
        for r, c in zip(rows, cols):
            if score[r, c] >= 70 or pff[r] in CHECKED_BY_HAND:
                out[(team, pff[r])] = sb[c]
            else:  # usually a player of the other team that slipped into a pass row; left unmatched
                weak.append((team, pff[r], sb[c], int(score[r, c])))
    return out, weak


# PFF pitch: metres, centre origin, 105 x 68. StatsBomb pitch: 120 x 80, origin top-left.
def to_sb(x, y, sx=1, sy=1):
    return 60 + sx * np.asarray(x, float) * 120 / 105, 40 + sy * np.asarray(y, float) * 80 / 68


def orientation(pff_xy, sb_xy):
    """Signs (sx, sy) that best align PFF positions with StatsBomb positions of the same players.

    pff_xy, sb_xy: {player: (x, y)}. Returns (sx, sy, n, corr_x, corr_y)."""
    common = [p for p in pff_xy if p in sb_xy]
    if len(common) < 4:
        return None
    a = np.array([pff_xy[p] for p in common], float)
    b = np.array([sb_xy[p] for p in common], float)
    cx = np.corrcoef(a[:, 0], b[:, 0])[0, 1]
    cy = np.corrcoef(a[:, 1], b[:, 1])[0, 1]
    return (1 if cx >= 0 else -1), (1 if cy >= 0 else -1), len(common), cx, cy
