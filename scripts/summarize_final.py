#!/usr/bin/env python3
"""Summarize scripts/run_final_board.sh: speed spread over repeats and board energy per token / per GEMV.

usage: python3 scripts/summarize_final.py <logdir> [out.csv]
Board power of a run = mean of the 1 Hz xbutil samples inside its [start, end] window.
J/token (generation phase, as in Table 7) = run power x decode_wall / new_tokens.
Batched kernel: mJ/GEMV = run power x ms_per_vector.
"""
import csv, os, re, statistics as st, sys

D = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(D, "final_summary.csv")
P = [(float(r["time"]), float(r["watts"])) for r in csv.DictReader(open(os.path.join(D, "power.csv"))) if r["watts"]]
runs = list(csv.DictReader(open(os.path.join(D, "runs.csv"))))


def watts(t0, t1):
    w = [x for t, x in P if t0 <= t <= t1]
    return sum(w) / len(w) if w else float("nan")


def field(s, k):
    m = re.search(rf"{k}=([0-9.]+)", s)
    return float(m.group(1)) if m else None


groups, rows = {}, []
for r in runs:
    n, t0, t1 = r["name"], float(r["start"]), float(r["end"])
    W = watts(t0, t1)
    if n == "idle":
        print(f"idle board power: {W:.2f} W")
        continue
    txt = open(os.path.join(D, n + ".log")).read()
    res = [l for l in txt.splitlines() if l.startswith("RESULT")]
    if not res:
        print(f"{n}: no RESULT line")
        continue
    s = res[-1]
    key = re.sub(r"_r\d+$", "", n)
    if n.startswith("bw_"):
        rows.append(dict(config=key, W=W, ms_per_vector=field(s, "ms_per_vector"), ms_per_call=field(s, "ms_per_call"),
                         duty=field(s, "duty"), mJ_per_gemv=W * field(s, "ms_per_vector"), bit_exact="PASS" in s))
        continue
    g = dict(steps_s=float(re.search(r"\(([0-9.]+) steps/s", s).group(1)),
             dec=field(s, "decode_tok_per_s"), dwall=field(s, "decode_wall"), new=field(s, "new_tokens"),
             kms=float(re.search(r"decode_kernel=[0-9.]+s \(([0-9.]+) ms/token", s).group(1)), W=W)
    g["J_tok"] = W * g["dwall"] / g["new"]
    groups.setdefault(key, []).append(g)

with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["config", "runs", "steps_per_s_mean", "steps_per_s_std", "steps_per_s_min", "steps_per_s_max",
                "decode_tok_per_s_mean", "decode_tok_per_s_std", "kernel_ms_per_token", "board_W", "J_per_token"])
    for k, gs in groups.items():
        sp = [g["steps_s"] for g in gs]; dc = [g["dec"] for g in gs]
        row = [k, len(gs), st.mean(sp), st.stdev(sp) if len(sp) > 1 else 0, min(sp), max(sp), st.mean(dc),
               st.stdev(dc) if len(dc) > 1 else 0, st.mean(g["kms"] for g in gs), st.mean(g["W"] for g in gs),
               st.mean(g["J_tok"] for g in gs)]
        w.writerow([row[0], row[1]] + [f"{x:.3f}" for x in row[2:]])
        print(f"{k:10s} n={len(gs)} steps/s {row[2]:.2f} +- {row[3]:.2f} [{row[4]:.2f}, {row[5]:.2f}]  "
              f"decode {row[6]:.2f} +- {row[7]:.2f} tok/s  kernel {row[8]:.2f} ms/tok  {row[9]:.2f} W  {row[10]:.3f} J/token")
    for r in rows:
        w.writerow([r["config"], 1, "", "", "", "", "", "", r["ms_per_vector"], f"{r['W']:.3f}", f"{r['mJ_per_gemv']/1000:.6f}"])
        print(f"{r['config']:10s} {r['ms_per_call']:.4f} ms/call, {r['ms_per_vector']:.4f} ms/vector, duty {r['duty']:.2f}, "
              f"{r['W']:.2f} W -> {r['mJ_per_gemv']:.2f} mJ per 4096x4096 GEMV, bit_exact={r['bit_exact']}")
print("wrote", out)
