#!/usr/bin/env python3
"""Steady-state run of the batched kernel for board-power measurement.

usage: python3 host/bw_steady.py <xclbin> <kernel> <nb> <seconds>
Repeats one 4096 x 4096 call with nb vectors for about <seconds> s and prints the mean kernel time,
so energy per GEMV = mean board power x (time per call / nb), the same rule as the other designs.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llm_fpga import FPGABatch, Linear, gen_data  # noqa: E402

xclbin, kname, nb, secs = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
f = FPGABatch(xclbin, kname)
rng = np.random.default_rng(1)
M = K = 4096
lin = Linear("sq4096", rng.standard_normal((M, K)).astype(np.float32) * 0.05, np.zeros(M, np.float32))
f.upload(lin)
xs = [gen_data.quantize_activation(rng.standard_normal(K).astype(np.float32)) for _ in range(nb)]
xq = [a for a, _ in xs]
sx = [b for _, b in xs]
Y = f.gemv_batch(lin, xq, sx)
ok = all(np.array_equal(Y[b].view(np.uint32), gen_data.golden_int8_ps(lin.Wq, lin.s, xq[b], sx[b]).view(np.uint32))
         for b in range(nb))
k0, n, t0 = f.kernel_s, 0, time.time()
while time.time() - t0 < secs:
    f.gemv_batch(lin, xq, sx)
    n += 1
wall = time.time() - t0
ms = (f.kernel_s - k0) / n * 1e3
print(f"RESULT bw_steady kernel={kname} nb={nb} calls={n} wall={wall:.1f}s ms_per_call={ms:.4f} "
      f"ms_per_vector={ms/nb:.4f} duty={(f.kernel_s-k0)/wall:.2f} bit_exact={'PASS' if ok else 'FAIL'}", flush=True)
