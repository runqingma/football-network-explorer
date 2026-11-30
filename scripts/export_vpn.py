"""Export value passing networks (VPN) for every 2022 World Cup team-match to docs/data/vpn.js.

Definitions follow the Ch1 paper figures (statsbombpy-master/250508xt_CPN_VPN_visualization.py):
  xT per pass   = xT(end cell) - xT(start cell) on the 16 x 12 World Cup grid
  VPN edge      = only passes with positive xT count towards the edge value (negative passes excluded)
  node position = mean start location of all the player's passes
Plot encoding follows the co-defending paper figure (defensive-network/scripts/2026-07-28_fig_codefending_NL.py):
  edge colour = value (magma_r truncated to 0.05-0.90), edge width = pass count,
  node colour = starter #feffce / substitute #bebada.

Run with an env that has mplsoccer and statsbombpy (e.g. PHD/ch3-env):
    ../ch3-env/bin/python scripts/export_vpn.py
"""
import json
import os
import warnings

import matplotlib
import numpy as np
import pandas as pd
from mplsoccer import Pitch

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(os.path.dirname(ROOT), "statsbombpy-master")
OUT = os.path.join(ROOT, "docs", "data", "vpn.js")
LINEUP_CACHE = os.path.join(HERE, "lineups_worldcup2022.json")

pitch = Pitch(line_zorder=2)
BINS = (16, 12)
xt_grid = pd.read_csv(os.path.join(SRC, "xt_plot_worldcup.csv"), header=None).values  # (12, 16)


def xt_added(moves):
    start = pitch.bin_statistic(moves["x"], moves["y"], bins=BINS)["binnumber"]
    end = pitch.bin_statistic(moves["end_x"], moves["end_y"], bins=BINS)["binnumber"]
    return xt_grid[end[1], end[0]] - xt_grid[start[1], start[0]]


def load_lineups(match_ids):
    """Starting XI per match from StatsBomb open data, cached locally after the first download."""
    cache = {}
    if os.path.exists(LINEUP_CACHE):
        with open(LINEUP_CACHE) as f:
            cache = json.load(f)
    missing = [m for m in match_ids if str(m) not in cache]
    if missing:
        from statsbombpy import sb
        for m in missing:
            cache[str(m)] = {
                team: {r.player_name: {"starter": any(p.get("start_reason") == "Starting XI" for p in r.positions),
                                       "jersey": int(r.jersey_number),
                                       "nickname": r.player_nickname or r.player_name}
                       for r in df.itertuples()}
                for team, df in sb.lineups(match_id=int(m)).items()}
        with open(LINEUP_CACHE, "w") as f:
            json.dump(cache, f, ensure_ascii=False)
    return cache


events = pd.read_csv(os.path.join(SRC, "xt_worldcup.csv"))
events = events[events["type"].isin(["Pass", "Carry"])].dropna(subset=["x", "y", "end_x", "end_y"]).copy()
events["xt"] = xt_added(events)
events["xt_pos"] = events["xt"].clip(lower=0)

nick = pd.read_csv(os.path.join(SRC, "player_names_and_nicknames_worldcup.csv"))
nick = dict(zip(nick["Player Name"], nick["Nickname"]))
info = pd.read_csv(os.path.join(SRC, "matches_info_worldcup.csv")).set_index("match_id")
lineups = load_lineups(sorted(events["match_id"].unique()))


def network(ev, starters, jerseys):
    passes = ev[ev["type"] == "Pass"]
    done = passes[passes["pass_recipient"].notna()]
    carries = ev[ev["type"] == "Carry"]
    loc = passes.groupby("player").agg(x=("x", "mean"), y=("y", "mean"), position=("position", "first"))
    keep = [p for p in loc.index if p in starters]
    stats = done.groupby("player").agg(passes=("xt", "size"), pass_xt=("xt_pos", "sum"))
    carry_xt = carries.groupby("player")["xt_pos"].sum()
    nodes = [{
        "id": p, "name": nick.get(p, p), "jersey": jerseys.get(p),
        "position": loc.at[p, "position"], "starter": starters[p],
        "x": round(float(loc.at[p, "x"]), 2), "y": round(float(loc.at[p, "y"]), 2),
        "passes": int(stats["passes"].get(p, 0)),
        "pass_xt": round(float(stats["pass_xt"].get(p, 0.0)), 4),
        "carry_xt": round(float(carry_xt.get(p, 0.0)), 4),
    } for p in keep]
    ids = set(keep)
    pairs = done[done["player"].isin(ids) & done["pass_recipient"].isin(ids)]
    edges = (pairs.groupby(["player", "pass_recipient"])
             .agg(count=("xt", "size"), xt=("xt_pos", "sum")).reset_index())
    edges = edges[edges["xt"] > 0]  # VPN: an edge needs at least one positive-xT pass
    return {"nodes": nodes,
            "edges": [{"from": r.player, "to": r.pass_recipient, "count": int(r.count), "xt": round(float(r.xt), 4)}
                      for r in edges.itertuples()]}


matches, networks = [], {}
for match_id, ev_match in events.groupby("match_id"):
    row = info.loc[match_id]
    matches.append({"id": int(match_id), "home": row.home_team, "away": row.away_team,
                    "score": f"{row.home_score}–{row.away_score}"})
    for team, ev in ev_match.groupby("team"):
        lu = lineups[str(match_id)][team]
        starters = {p: v["starter"] for p, v in lu.items()}
        jerseys = {p: v["jersey"] for p, v in lu.items()}
        networks[f"{int(match_id)}|{team}"] = network(ev, starters, jerseys)

# whole tournament: pool every match; "starter" = one of the 11 players with the most starts
for team, ev in events.groupby("team"):
    apps = {}
    for mid in ev["match_id"].unique():
        for p, v in lineups[str(mid)][team].items():
            if p in set(ev.loc[ev["match_id"] == mid, "player"]):
                a = apps.setdefault(p, [0, 0, v["jersey"]])
                a[0] += 1
                a[1] += v["starter"]
    core = sorted(apps, key=lambda p: (-apps[p][1], -apps[p][0]))[:11]  # 11 most frequent starters
    starters = {p: p in core for p in apps}
    jerseys = {p: a[2] for p, a in apps.items()}
    networks[f"all|{team}"] = network(ev, starters, jerseys)
    networks[f"all|{team}"]["matches"] = int(ev["match_id"].nunique())

magma = matplotlib.colormaps["magma_r"]
ramp = ["#%02x%02x%02x" % tuple(int(255 * c) for c in magma(t)[:3]) for t in np.linspace(0.05, 0.90, 9)]

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w") as f:
    f.write("window.VPN_DATA = ")
    json.dump({"source": "StatsBomb Open Data, FIFA World Cup 2022", "ramp": ramp,
               "matches": matches, "networks": networks}, f, ensure_ascii=False, separators=(",", ":"))
    f.write(";\n")
print(f"{len(matches)} matches, {len(networks)} networks -> {OUT} ({os.path.getsize(OUT) / 1e6:.2f} MB)")
