#!/bin/bash
# Host-side energy while the U280 generates text: Intel RAPL (package + DRAM, both sockets) over each run,
# so that system energy per token = board power + host power (the host runs attention, norms, Python).
# usage (repository root, U280 node, needs sudo for RAPL): bash scripts/run_host_energy.sh [outdir] [repeats]
D=${1:-logs_host_energy}; N=${2:-3}; mkdir -p $D
source /opt/xilinx/xrt/setup.sh > /dev/null; unset XCL_EMULATION_MODE
G2=${G2:-/mydata/models/gpt2}; QW=${QW:-/mydata/models/qwen3-0.6b}; CAL=results/gpt2/calib_text.txt; X=build
Z="/sys/class/powercap/intel-rapl:0/energy_uj /sys/class/powercap/intel-rapl:1/energy_uj /sys/class/powercap/intel-rapl:0/intel-rapl:0:0/energy_uj /sys/class/powercap/intel-rapl:1/intel-rapl:1:0/energy_uj"
# RAPL sampler: cumulative microjoules every 0.5 s (wrap-around handled in summarize_host_energy.py)
echo "time,uj" > $D/rapl.csv
sudo bash -c "while true; do echo \$(date +%s.%N),\$(cat $Z | paste -sd+ | bc) >> $D/rapl.csv; sleep 0.5; done" &
S=$!; trap 'sudo pkill -P $S; sudo kill $S 2>/dev/null' EXIT
echo "name,start,end" > $D/runs.csv
go() { n=$1; shift; t0=$(date +%s.%N); "$@" < /dev/null > $D/$n.log 2>&1; echo "$n,$t0,$(date +%s.%N)" >> $D/runs.csv
       grep -h "RESULT" $D/$n.log | cut -c1-160; }
L="python3 host/llm_fpga.py --backend fpga --smooth 0.5 --calib $CAL"
PQA=$(sed -n 3p scripts/prompts_spec.txt)
for i in $(seq $N); do
  go gpt2_x1_r$i $L --model $G2 --xclbin $X/gemv_int8_ps.hw/gemv_int8_ps.xclbin --kernel gemv_int8_ps --tokens 64
  go gpt2_x4_r$i $L --model $G2 --xclbin $X/gemv_int8_ps_x4_aligned.hw/gemv_int8_ps_x4_aligned.xclbin --kernel gemv_int8_ps --cus 4 --tokens 64
  go qwen_x4_r$i $L --model $QW --xclbin $X/gemv_int8_ps_x4_aligned.hw/gemv_int8_ps_x4_aligned.xclbin --kernel gemv_int8_ps --cus 4 --tokens 64
  go gpt2_specqa_r$i $L --model $G2 --xclbin $X/gemv_int8_ps_bw.hw/gemv_int8_ps_bw.xclbin --kernel gemv_int8_ps_bw --tokens 128 --spec 7 --min-ngram 2 --prompt "$PQA"
done
echo HOST DONE
