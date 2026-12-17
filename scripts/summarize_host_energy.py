#!/usr/bin/env python3
"""Host (RAPL) power during the generation phase of U280 runs, from scripts/run_host_energy.sh.

usage: python3 scripts/summarize_host_energy.py <logdir> [out.csv]
Generation window of a run = [end - decode_wall, end] (decode_wall from its RESULT line; the run ends right after
it prints). Host power = RAPL energy in that window (linear interpolation of the 0.5 s samples) / decode_wall.
"""
import bisect, csv, os, re, statistics as st, sys

D = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(D, "host_energy_summary.csv")
R = [(float(r["time"]), float(r["uj"])) for r in csv.DictReader(open(os.path.join(D, "rapl.csv"))) if r["uj"]]
# undo counter wrap-around (sum of 4 counters; a drop means one wrapped): keep a running offset
fixed, off, prev = [], 0.0, None
for t, u in R:
    if prev is not None and u + off < prev:
        off += prev - (u + off)          # conservative: continue from the previous value
    fixed.append((t, u + off)); prev = u + off
T = [t for t, _ in fixed]


def energy_at(t):
    i = bisect.bisect_left(T, t)
    i = min(max(i, 1), len(T) - 1)
    (t0, e0), (t1, e1) = fixed[i - 1], fixed[i]
    return e0 + (e1 - e0) * (t - t0) / (t1 - t0)


groups = {}
for r in csv.DictReader(open(os.path.join(D, "runs.csv"))):
    s = [l for l in open(os.path.join(D, r["name"] + ".log")).read().splitlines() if l.startswith("RESULT")]
    if not s:
        continue
    s = s[-1]
    dw = float(re.search(r"decode_wall=([0-9.]+)s", s).group(1))
    dec = float(re.search(r"decode_tok_per_s=([0-9.]+)", s).group(1))
    new = int(re.search(r"new_tokens=(\d+)", s).group(1))
    end = float(r["end"])
    J = (energy_at(end) - energy_at(end - dw)) * 1e-6
    groups.setdefault(re.sub(r"_r\d+$", "", r["name"]), []).append(dict(W=J / dw, J_tok=J / new, dec=dec))

with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["config", "runs", "decode_tok_per_s", "host_W", "host_J_per_token"])
    for k, g in groups.items():
        row = [k, len(g), st.mean(x["dec"] for x in g), st.mean(x["W"] for x in g), st.mean(x["J_tok"] for x in g)]
        w.writerow([row[0], row[1]] + [f"{x:.3f}" for x in row[2:]])
        print(f"{k:14s} n={row[1]} decode {row[2]:.2f} tok/s  host {row[3]:.1f} W  {row[4]:.3f} J/token (host only)")
print("wrote", out)
