"""Export the Ch3 attack-defence graphs (release frame of a pass) to docs/data/moment/<sb_id>.js.

Source: GNN/ch3/cache/<pff_id>/graph_*.parquet (the GNN input graphs). For each team in each match we keep the
N_PASSES passes whose chosen receiver had the highest DAS at the release frame, so the page shows dangerous moments.
Per pass: every player's position, the passer's options (xC, DAS at k, reward R = xC x DAS at k) and the
suppression edges S(defender -> attacker) of at least S_SHARE of the frame's largest S. The team in possession attacks
left to right, as in the Ch3 dashboard. Partners: pairs of defenders both involved on the lane to the chosen
receiver (graph_partners, weight co_inv), the purple edges of the dashboard.

    ../ch3-env/bin/python scripts/export_moment.py   (after export_vpn.py)
"""
import json
import os

import numpy as np
import pandas as pd

from common import CH3, DN, HERE, SITE_DATA, load_vpn, match_map, orientation, player_map, to_sb

N_PASSES = 10
S_SHARE = 0.1
OUTCOME = {"C": "complete", "D": "defended", "B": "blocked", "O": "out", "S": "stoppage"}

vpn = load_vpn()
pff2sb, team_name = match_map(vpn)
lineups = json.load(open(os.path.join(HERE, "lineups_worldcup2022.json")))
node = pd.read_csv(os.path.join(DN, "2026-05-06_node_level_metrics_with_mins.csv"))
node["team"] = node["defending_team"].map(team_name)
pid, _ = player_map(node.rename(columns={"team": "team", "defender_name": "name"}), lineups)
nick = {full: v["nickname"] for t in lineups.values() for players in t.values() for full, v in players.items()}
pff_name = dict(zip(node["defender_id"].astype(str), zip(node["team"], node["defender_name"])))


def who(player_id):
    team, name = pff_name.get(str(player_id), (None, str(player_id)))
    full = pid.get((team, name), name)
    return full, nick.get(full, full)


total, n_files = 0, 0
for pff_id, sb_id in sorted(pff2sb.items()):
    d = os.path.join(CH3, str(pff_id))
    if not os.path.exists(os.path.join(d, "graph_labels.parquet")):
        continue
    t = {k: pd.read_parquet(os.path.join(d, f"graph_{k}.parquet"))
         for k in ["labels", "passes", "attackers", "defenders", "marking", "partners", "global"]}
    lab = t["labels"].merge(t["global"][["frame", "period", "clock", "ball_x", "ball_y", "team_das"]], on="frame")
    chosen = t["passes"].rename(columns={"receiver_id": "target_id"})[["frame", "target_id", "das_at_k", "xC_dir"]]
    lab = lab.merge(chosen, on=["frame", "target_id"], how="inner")
    out = {}
    for team_id, lt in lab.groupby("team_id"):
        team = team_name[int(team_id)]
        frames = set(lt["frame"])
        att = t["attackers"][t["attackers"]["frame"].isin(frames)]
        # axis signs: the team's average positions in these frames against its StatsBomb positions
        sbnet = vpn["networks"].get(f"{sb_id}|{team}")
        sb_xy = {n["id"]: (n["x"], n["y"]) for n in sbnet["nodes"]} if sbnet else {}
        mean_xy = att.groupby("player_id")[["x", "y"]].mean()
        o = orientation({who(i)[0]: (r.x, r.y) for i, r in mean_xy.iterrows()}, sb_xy)
        sx, sy = (1, o[1]) if o else (1, 1)  # x is already "attacking left to right"

        passes = []
        for r in lt.sort_values("das_at_k", ascending=False).head(N_PASSES).sort_values(["period", "clock"]).itertuples():
            fa = t["attackers"][t["attackers"]["frame"] == r.frame]
            fd = t["defenders"][t["defenders"]["frame"] == r.frame]
            players = []
            for side, fr in (("att", fa), ("def", fd)):
                x, y = to_sb(fr["x"], fr["y"], sx, sy)
                for p, pos, xx, yy, das in zip(fr["player_id"], fr["position"], x, y,
                                               fr["das_k"] if side == "att" else [np.nan] * len(fr)):
                    full, name = who(p)
                    players.append({"id": str(p), "name": name, "pos": pos, "side": side,
                                    "x": round(float(xx), 2), "y": round(float(yy), 2),
                                    **({"das": round(float(das), 4)} if side == "att" else {})})
            opts = t["passes"][t["passes"]["frame"] == r.frame]
            options = [{"to": str(k), "xc": round(float(xc), 3), "das": round(float(da), 4), "dxt": round(float(dx), 4),
                        "chosen": str(k) == str(r.target_id)}
                       for k, xc, da, dx in zip(opts["receiver_id"], opts["xC_dir"], opts["das_at_k"], opts["dxT"])]
            mk = t["marking"][t["marking"]["frame"] == r.frame]
            mk = mk[mk["S"] >= S_SHARE * mk["S"].max()] if len(mk) else mk
            marking = [{"from": str(j), "to": str(k), "s": round(float(s), 4)}
                       for j, k, s in zip(mk["defender_id"], mk["attacker_id"], mk["S"])]
            pa = t["partners"][(t["partners"]["frame"] == r.frame) & (t["partners"]["receiver_id"].astype(str) == str(r.target_id))]
            partners = [{"a": str(a), "b": str(b), "w": round(float(w), 3)}
                        for a, b, w in zip(pa["defender_id_a"], pa["defender_id_b"], pa["co_inv"]) if w > 0]
            bx, by = to_sb([r.ball_x], [r.ball_y], sx, sy)
            clock = f"{int(r.clock) // 60}:{int(r.clock) % 60:02d}"  # clock = match seconds (2nd half starts at 45:00)
            passes.append({"frame": int(r.frame), "clock": clock, "period": int(r.period),
                           "passer": str(r.passer_id), "target": str(r.target_id),
                           "outcome": OUTCOME.get(r.outcome, r.outcome), "height": r.ball_height,
                           "team_das": round(float(r.team_das), 4), "ball": [round(float(bx[0]), 2), round(float(by[0]), 2)],
                           "players": players, "options": options, "marking": marking, "partners": partners})
        out[team] = passes
    path = os.path.join(SITE_DATA, "moment", f"{sb_id}.js")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(f"(window.MOMENT_DATA = window.MOMENT_DATA || {{}})[{sb_id}] = ")
        json.dump(out, f, ensure_ascii=False, separators=(",", ":"))
        f.write(";\n")
    total += os.path.getsize(path)
    n_files += 1
print(f"moment/: {n_files} files, {total / 1e6:.2f} MB")
