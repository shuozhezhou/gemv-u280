#!/bin/bash
# Final-report board runs (Dec 16): repeated whole-model generation (speed spread) and board power for
# energy per token, plus a steady run of the batched kernel for its energy per GEMV.
# usage (repository root, U280 node): bash scripts/run_final_board.sh [repeats] [outdir]
N=${1:-5}; D=${2:-logs_final}; mkdir -p $D
source /opt/xilinx/xrt/setup.sh > /dev/null; unset XCL_EMULATION_MODE
G2=${G2:-/mydata/models/gpt2}; QW=${QW:-/mydata/models/qwen3-0.6b}; CAL=results/gpt2/calib_text.txt; X=build
BDF=$(xbutil examine 2>/dev/null | grep -oE '\[[0-9a-f:.]+\]' | head -1 | tr -d '[]')
P=$D/power.csv; echo "time,watts" > $P
( while true; do w=$(xbutil examine -d "$BDF" -r electrical 2>/dev/null | grep -m1 -iE '^\s*Power\s*:' | grep -oE '[0-9]+(\.[0-9]+)?'); echo "$(date +%s.%N),$w" >> $P; sleep 1; done ) &
S=$!; trap 'kill $S 2>/dev/null' EXIT
R=$D/runs.csv; echo "name,start,end" > $R
go() { n=$1; shift; t0=$(date +%s.%N); "$@" < /dev/null > $D/$n.log 2>&1; echo "$n,$t0,$(date +%s.%N)" >> $R; grep -h "RESULT\|Traceback\|Error" $D/$n.log; }
sleep 10; echo "idle,$(date +%s.%N -d '-10 sec'),$(date +%s.%N)" >> $R    # 10 s of idle power first
L="python3 host/llm_fpga.py --backend fpga --smooth 0.5 --calib $CAL --tokens 64"
for i in $(seq $N); do
  go gpt2_x1_r$i $L --model $G2 --xclbin $X/gemv_int8_ps.hw/gemv_int8_ps.xclbin --kernel gemv_int8_ps
  go gpt2_x4_r$i $L --model $G2 --xclbin $X/gemv_int8_ps_x4_aligned.hw/gemv_int8_ps_x4_aligned.xclbin --kernel gemv_int8_ps --cus 4
  go gpt2_x8_r$i $L --model $G2 --xclbin $X/gemv_int8_ps_x8_aligned.hw/gemv_int8_ps_x8_aligned.xclbin --kernel gemv_int8_ps --cus 8
  go qwen_x4_r$i $L --model $QW --xclbin $X/gemv_int8_ps_x4_aligned.hw/gemv_int8_ps_x4_aligned.xclbin --kernel gemv_int8_ps --cus 4
  go qwen_x8_r$i $L --model $QW --xclbin $X/gemv_int8_ps_x8_aligned.hw/gemv_int8_ps_x8_aligned.xclbin --kernel gemv_int8_ps --cus 8
done
for nb in 1 8; do
  go bw_nb$nb python3 host/bw_steady.py $X/gemv_int8_ps_bw.hw/gemv_int8_ps_bw.xclbin gemv_int8_ps_bw $nb 40
done
echo FINAL DONE
