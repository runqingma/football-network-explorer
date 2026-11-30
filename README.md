# Football Network Explorer

Interactive networks for every team at the 2022 FIFA World Cup, from the whole team down to a single pass.

**Live site:** https://runqingma.github.io/football-network-explorer/

| Layer | What it shows | Data |
|---|---|---|
| 1 · Team | Valued passing network (attack) next to the co-defending network (defence), by pitch third | StatsBomb Open Data · PFF FC |
| 2 · Player | A player's passing links and his player-level defensive network | StatsBomb Open Data · PFF FC |
| 3 · Moment | The attack–defence graph at the release frame of a pass: options, co-defending partners and pressure | PFF FC |

The site is static (plain HTML, SVG and JavaScript, no build step). `docs/` is what GitHub Pages serves;
`scripts/` turns the research outputs into the files in `docs/data/`:

```
python scripts/export_vpn.py      # valued passing networks (needs mplsoccer, statsbombpy)
python scripts/export_def.py      # co-defending and player-level networks
python scripts/export_moment.py   # attack–defence graphs
```

The scripts read local research outputs that are not part of this repository.
