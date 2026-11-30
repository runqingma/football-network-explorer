"""Export the defensive layers (Ch2) to docs/data/.

  def.js               co-defending networks per team-match + whole tournament, overall and per zone
                       (defensive-network/scripts/2026-04-28_defensive_network_edge(min).csv, 2026-06-18_zone_* files)
  player/<sb_id>.js    player-level networks, Method 1 (2026-05-05_player_net_m1_*.csv), loaded on demand

Encoding follows the paper figures: valued involvement, edge method "min", node size = self-involvement (team level)
or B/D count (player level). Every network is drawn with the defending team's own goal on the left. PFF coordinates are
turned into StatsBomb ones, and the axis signs are chosen per team-match by correlating with the same players'
StatsBomb positions (the PFF files do not share one orientation).

    ../ch3-env/bin/python scripts/export_def.py   (after export_vpn.py)
"""
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd

from common import DN, SITE_DATA, load_vpn, match_map, orientation, player_map, ramp, to_sb, write_js, HERE

METRIC = "valued_involvement"
ZONES = ["high_press", "mid", "own"]
vpn = load_vpn()
pff2sb, team_name = match_map(vpn)
lineups = json.load(open(os.path.join(HERE, "lineups_worldcup2022.json")))

node = pd.read_csv(os.path.join(DN, "2026-05-06_node_level_metrics_with_mins.csv"))
edge = pd.read_csv(os.path.join(DN, "2026-04-28_defensive_network_edge(min).csv"))
zedge = pd.read_csv(os.path.join(DN, "2026-06-18_zone_network_edge(min).csv"))
zpos = pd.read_csv(os.path.join(DN, "2026-06-18_zone_network_positions.csv"))
m1n = pd.read_csv(os.path.join(DN, "2026-05-05_player_net_m1_nodes.csv"))
m1e = pd.read_csv(os.path.join(DN, "2026-05-05_player_net_m1_edges.csv"))
for df in (node, edge, zedge, zpos):
    df["team"] = df["defending_team"].map(team_name)

# ---------- one id per person: the StatsBomb full name ----------
teams_in = node.groupby("match_id")["defending_team"].unique()
att_team = {(m, d): team_name[next(t for t in teams_in[m] if t != d)]
            for m, d in m1n[["match_id", "defending_team"]].drop_duplicates().itertuples(index=False)}
m1n["att_team"] = [att_team[(m, d)] for m, d in zip(m1n["match_id"], m1n["defending_team"])]
people = pd.concat([node[["team", "defender_name"]].rename(columns={"defender_name": "name"}),
                    m1n[["att_team", "player_name"]].rename(columns={"att_team": "team", "player_name": "name"})])
pid, weak = player_map(people, lineups)
print("unmatched player names (left out of the player layer):", weak)
sb_ids = {(team, full) for t in lineups.values() for team, players in t.items() for full in players}
nick = {}
for teams in lineups.values():
    for players in teams.values():
        for full, v in players.items():
            nick[full] = v["nickname"]
sb_id = lambda team, name: pid.get((team, name), name)
display = lambda i: nick.get(i, i)


def vpn_xy(sb_match, team):
    """StatsBomb average positions of the team's players in that match (attacking left to right)."""
    net = vpn["networks"].get(f"{sb_match}|{team}")
    return {n["id"]: (n["x"], n["y"]) for n in net["nodes"]} if net else {}


def signs(pff_xy, sb_xy, fallback_x):
    o = orientation(pff_xy, sb_xy)
    if o is None or min(abs(o[3]), abs(o[4])) < 0.3:
        return fallback_x, fallback_x, None
    return o[0], o[1], o


# ---------- team level: co-defending ----------
def pos_cols(df, prefix=""):
    x = df[f"{METRIC}_avg_x"].fillna(df["raw_involvement_avg_x"]).fillna(df["overall_avg_x"])
    y = df[f"{METRIC}_avg_y"].fillna(df["raw_involvement_avg_y"]).fillna(df["overall_avg_y"])
    return x, y


networks, orient_log, team_signs = {}, [], {}
for (mid, team), nd in node.groupby(["match_id", "team"]):
    sbm = pff2sb[mid]
    nd = nd.copy()
    nd["id"] = [sb_id(team, n) for n in nd["defender_name"]]
    nd["px"], nd["py"] = pos_cols(nd)
    nd = nd.dropna(subset=["px", "py"])
    sx, sy, o = signs({r.id: (r.px, r.py) for r in nd.itertuples()}, vpn_xy(sbm, team),
                      fallback_x=-1 if nd["px"].mean() > 0 else 1)
    team_signs[(mid, team)] = (sx, sy)
    orient_log.append((team, sbm, sx, sy, None if o is None else round(min(o[3] * sx, o[4] * sy), 2)))
    x, y = to_sb(nd["px"], nd["py"], sx, sy)
    nodes = [{"id": i, "name": display(i), "starter": bool(st == 1), "x": round(float(xx), 2), "y": round(float(yy), 2),
              "self": round(float(0 if pd.isna(si) else si), 4)}
             for i, st, si, xx, yy in zip(nd["id"], nd["starter"], nd[f"{METRIC}_self_inv"], x, y)]
    ids = {n["id"] for n in nodes}
    ed = edge[(edge["match_id"] == mid) & (edge["team"] == team) & (edge[f"{METRIC}_edge_count"].fillna(0) >= 1)]
    edges = [{"a": sb_id(team, a), "b": sb_id(team, b), "count": int(c), "val": round(float(v), 4)}
             for a, b, c, v in zip(ed["player_1"], ed["player_2"], ed[f"{METRIC}_edge_count"], ed[METRIC])]
    edges = [e for e in edges if e["a"] in ids and e["b"] in ids]

    zones = {}
    for z in ZONES:
        zp = zpos[(zpos["match_id"] == mid) & (zpos["team"] == team) & (zpos["zone"] == z)].copy()
        zp["px"], zp["py"] = pos_cols(zp)
        zp = zp.dropna(subset=["px", "py"])
        zx, zy = to_sb(zp["px"], zp["py"], sx, sy)
        zpos_map = {sb_id(team, n): [round(float(a), 2), round(float(b), 2)] for n, a, b in zip(zp["defender_name"], zx, zy)}
        ze = zedge[(zedge["match_id"] == mid) & (zedge["team"] == team) & (zedge["zone"] == z) &
                   (zedge[f"{METRIC}_edge_count"].fillna(0) >= 1)]
        zones[z] = {"pos": zpos_map,
                    "edges": [{"a": sb_id(team, a), "b": sb_id(team, b), "count": int(c), "val": round(float(v), 4)}
                              for a, b, c, v in zip(ze["player_1"], ze["player_2"], ze[f"{METRIC}_edge_count"], ze[METRIC])
                              if sb_id(team, a) in ids and sb_id(team, b) in ids]}
    networks[f"{sbm}|{team}"] = {"nodes": nodes, "edges": edges, "zones": zones}


def pool(team):
    """Whole tournament: sum edge counts and values, average positions, starters = 11 most frequent starters."""
    nets = [v for k, v in networks.items() if k.endswith(f"|{team}") and not k.startswith("all")]
    acc = defaultdict(lambda: {"x": [], "y": [], "self": [], "starts": 0})
    for net in nets:
        for n in net["nodes"]:
            a = acc[n["id"]]
            a["x"].append(n["x"]); a["y"].append(n["y"]); a["self"].append(n["self"]); a["starts"] += n["starter"]
    core = set(sorted(acc, key=lambda i: (-acc[i]["starts"], -len(acc[i]["x"])))[:11])
    nodes = [{"id": i, "name": display(i), "starter": i in core, "x": round(np.mean(a["x"]), 2), "y": round(np.mean(a["y"]), 2),
              "self": round(float(np.sum(a["self"])), 4)} for i, a in acc.items()]

    def sum_edges(lists):
        s = defaultdict(lambda: [0, 0.0])
        for es in lists:
            for e in es:
                k = tuple(sorted((e["a"], e["b"])))
                s[k][0] += e["count"]; s[k][1] += e["val"]
        return [{"a": a, "b": b, "count": c, "val": round(v, 4)} for (a, b), (c, v) in s.items()]

    zones = {}
    for z in ZONES:
        zp = defaultdict(list)
        for net in nets:
            for i, xy in net["zones"][z]["pos"].items():
                zp[i].append(xy)
        zones[z] = {"pos": {i: [round(float(np.mean([p[0] for p in v])), 2), round(float(np.mean([p[1] for p in v])), 2)]
                            for i, v in zp.items()},
                    "edges": sum_edges([net["zones"][z]["edges"] for net in nets])}
    return {"nodes": nodes, "edges": sum_edges([net["edges"] for net in nets]), "zones": zones, "matches": len(nets)}


for team in sorted(set(node["team"])):
    networks[f"all|{team}"] = pool(team)

size = write_js(os.path.join(SITE_DATA, "def.js"), "window.DEF_DATA", {
    "ramps": {"all": ramp("magma_r", 0.05, 0.90), "high_press": ramp("Reds", 0.32, 0.95),
              "mid": ramp("Greens", 0.32, 0.95), "own": ramp("Blues", 0.32, 0.95)},
    "networks": networks})
bad = [o for o in orient_log if o[4] is None or o[4] < 0.5]
print(f"def.js: {len(networks)} networks, {size / 1e6:.2f} MB; weak orientation checks: {bad}")

# ---------- player level: Method 1 ----------
m1e["att_team"] = [att_team[(m, d)] for m, d in zip(m1e["match_id"], m1e["defending_team"])]
m1n["def_team"] = m1n["defending_team"].map(team_name)
m1e["def_team"] = m1e["defending_team"].map(team_name)
total = 0
for mid, nd in m1n.groupby("match_id"):
    sbm = pff2sb[mid]
    out = {}
    for (dteam, ateam), g in nd.groupby(["def_team", "att_team"]):
        g = g.copy()
        g["aid"] = [sb_id(ateam, n) for n in g["player_name"]]
        mean_xy = g.groupby("aid")[["player_x", "player_y"]].mean()
        # Method 1 coordinates have the attacking team going left to right; check that against StatsBomb.
        sx, sy, o = signs({i: (r.player_x, r.player_y) for i, r in mean_xy.iterrows()}, vpn_xy(sbm, ateam), fallback_x=1)
        team_out = {}
        ge = m1e[(m1e["match_id"] == mid) & (m1e["def_team"] == dteam)]
        g = g[g["aid"].map(lambda i: (ateam, i) in sb_ids)]  # drop the rare own-team player in an opponent pass row
        for dname, gd in g.groupby("defender_name"):
            x, y = to_sb(gd["player_x"], gd["player_y"], sx, sy)
            x, y = 120 - x, 80 - y  # turn round: the defender's own goal on the left, attackers heading left
            nodes = [{"id": i, "name": display(i), "x": round(float(a), 2), "y": round(float(b), 2),
                      "bd": 0 if pd.isna(bd) else int(bd), "starter": bool(st == 1)}
                     for i, a, b, bd, st in zip(gd["aid"], x, y, gd["node_size"], gd["starter"])]
            ed = ge[ge["defender_name"] == dname]
            keep = {n["id"] for n in nodes}
            edges = [{"from": sb_id(ateam, p), "to": sb_id(ateam, r), "n": int(n), "val": round(float(v), 4)}
                     for p, r, n, v in zip(ed["passer_name"], ed["receiver_name"], ed["n_passes"], ed[f"{METRIC}_avg"])
                     if not pd.isna(v) and sb_id(ateam, p) in keep and sb_id(ateam, r) in keep]
            team_out[sb_id(dteam, dname)] = {"nodes": nodes, "edges": edges, "opponent": ateam}
        out[dteam] = team_out
    path = os.path.join(SITE_DATA, "player", f"{sbm}.js")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(f"(window.PLAYER_DATA = window.PLAYER_DATA || {{}})[{sbm}] = ")
        json.dump(out, f, ensure_ascii=False, separators=(",", ":"))
        f.write(";\n")
    total += os.path.getsize(path)
print(f"player/: {m1n['match_id'].nunique()} files, {total / 1e6:.2f} MB")
