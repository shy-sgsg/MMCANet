#!/usr/bin/env bash
set -euo pipefail

for model_name in cascade_dn_sr cascade_sr_dn; do
  for seed in 202612201 202612202 202612203; do
    for replicate in 01 02 03; do
      protocol="protocols/mmcanet_phase_i/phase_i_i5_${model_name}_seed${seed}_rep${replicate}_v1.json"
      conda run --no-capture-output -n AISAR python -m experiments.phase_i_structure_speckle_20261202_code.phase_i_protocol_evaluator --protocol "$protocol"
    done
  done
done
