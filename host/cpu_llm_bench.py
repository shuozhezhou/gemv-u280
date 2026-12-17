#!/usr/bin/env python3
"""End-to-end CPU baseline: GPT-2 / Qwen3 greedy decoding with PyTorch on the host Xeons, with RAPL energy.

usage (needs root for RAPL; torch + transformers in a venv):
  sudo /mydata/venv/bin/python host/cpu_llm_bench.py --model /mydata/models/gpt2 --threads 1,8,32,64 \
       [--tokens 64] [--repeats 3] [--ppl results/gpt2/ppl_text.txt] [--int8]

Same prompt, tokenizer (llm_fpga.Tokenizer) and decoding loop as host/llm_fpga.py: one token per forward
pass with a KV cache, prompt included, so steps/s is comparable with the U280 runs (Table 6).
RAPL: package + DRAM of both sockets (/sys/class/powercap/intel-rapl:{0,1}[:0]), as in cpu_bench.cpp.
--int8: torch dynamic INT8 quantization of nn.Linear layers (applies to Qwen3; GPT-2 uses Conv1D).
"""
import argparse, json, os, sys, time

import numpy as np
import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llm_fpga import Tokenizer  # noqa: E402  (pure Python BPE, no pyxrt needed)

ZONES = ["intel-rapl:0", "intel-rapl:1", "intel-rapl:0/intel-rapl:0:0", "intel-rapl:1/intel-rapl:1:0"]


def rapl():
    out = []
    for z in ZONES:
        b = "/sys/class/powercap/" + z
        try:
            out.append((int(open(b + "/energy_uj").read()), int(open(b + "/max_energy_range_uj").read())))
        except OSError:
            pass
    return out


def joules(a, b):
    return sum(((e1 - e0) % m) * 1e-6 for (e0, m), (e1, _) in zip(a, b))


def decode(model, ids, n_new):
    """Token-by-token greedy decoding with a KV cache; returns (out ids, wall, decode wall, J, decode J)."""
    out, past = list(ids), None
    e0, t0 = rapl(), time.time()
    tm = em = None
    with torch.inference_mode():
        for pos in range(len(ids) + n_new - 1):
            if pos == len(ids) - 1:
                tm, em = time.time(), rapl()
            r = model(input_ids=torch.tensor([[out[pos]]]), past_key_values=past, use_cache=True)
            past = r.past_key_values
            if pos >= len(ids) - 1:
                out.append(int(r.logits[0, -1].argmax()))
    t1, e1 = time.time(), rapl()
    return out, t1 - t0, t1 - tm, joules(e0, e1), joules(em, e1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--threads", default="1,8,32,64")
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--prompt", default="Field-programmable gate arrays are")
    ap.add_argument("--ppl", help="text file: also report FP32 perplexity (sanity check vs llm_fpga --backend fp32)")
    ap.add_argument("--max-ppl-tokens", type=int, default=256)
    ap.add_argument("--int8", action="store_true")
    a = ap.parse_args()

    arch = json.load(open(os.path.join(a.model, "config.json"))).get("model_type", "gpt2")
    tok = Tokenizer(a.model, qwen=arch.startswith("qwen"))
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, local_files_only=True).eval()
    prec = "fp32"
    if a.int8:
        model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        prec = "int8dyn"
    torch.set_num_interop_threads(1)
    name = os.path.basename(os.path.normpath(a.model))
    print(f"[cpu] {name} ({arch}), torch {torch.__version__}, {prec}, rapl zones={len(rapl())}", flush=True)

    if a.ppl:
        torch.set_num_threads(32)
        ids = tok.encode(open(a.ppl, encoding="utf-8").read())[: a.max_ppl_tokens]
        with torch.inference_mode():
            lg = model(input_ids=torch.tensor([ids])).logits[0].double()
        nll = torch.nn.functional.cross_entropy(lg[:-1], torch.tensor(ids[1:]), reduction="mean")
        print(f"RESULT cpu_ppl model={name} prec={prec} tokens={len(ids)} ppl={float(torch.exp(nll)):.3f}", flush=True)

    ids = tok.encode(a.prompt)
    steps = len(ids) + a.tokens - 1
    for th in [int(t) for t in a.threads.split(",")]:
        torch.set_num_threads(th)
        decode(model, ids, 8)  # warm-up (thread pool, allocator)
        for r in range(a.repeats):
            out, wall, dwall, J, dJ = decode(model, ids, a.tokens)
            if r == 0 and th == int(a.threads.split(",")[0]):
                print("TEXT >>> " + tok.decode(out).replace("\n", "\\n"), flush=True)
            print(f"RESULT cpu_gen model={name} prec={prec} threads={th} run={r+1} steps={steps} wall={wall:.3f}s "
                  f"steps_per_s={steps/wall:.2f} decode_tok_per_s={a.tokens/dwall:.2f} rapl_W={J/wall:.1f} "
                  f"J_per_step={J/steps:.4f} decode_J_per_token={dJ/a.tokens:.4f}", flush=True)


if __name__ == "__main__":
    main()
