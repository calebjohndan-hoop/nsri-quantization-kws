#!/bin/bash
# Fixed synthesis script. Do not edit between widths. Usage: ./run_yosys.sh
set -e
cd "$(dirname "$0")"
mkdir -p ../results/yosys
for W in 8 4 2; do
  ACC=$((2*W+6))
  # headline: generic gate-level cell count (protocol rule)
  yowasp-yosys -q -l ../results/yosys/gate_W${W}.log -p "
    read_verilog mac.v
    chparam -set W $W -set ACC $ACC mac
    hierarchy -top mac
    synth -flatten -top mac
    stat
  " > /dev/null
  # secondary check: LUT4 mapping
  yowasp-yosys -q -l ../results/yosys/lut4_W${W}.log -p "
    read_verilog mac.v
    chparam -set W $W -set ACC $ACC mac
    hierarchy -top mac
    synth -flatten -top mac -lut 4
    stat
  " > /dev/null
done
echo done
