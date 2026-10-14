#!/usr/bin/env bash
# Torch 2.14 ATen requires C++20; mamba-ssm 2.3.2.post1 hardcodes C++17.
# Adapt the compiler flag without modifying any upstream kernel source.
set -euo pipefail
POULTRY_CXX_ARGUMENTS=()
for POULTRY_CXX_ARGUMENT in "$@"; do
  if [[ "$POULTRY_CXX_ARGUMENT" == -std=c++17 ]]; then
    POULTRY_CXX_ARGUMENT=-std=c++20
  fi
  POULTRY_CXX_ARGUMENTS+=("$POULTRY_CXX_ARGUMENT")
done
exec "${POULTRY_KERNEL_CXX:-c++}" "${POULTRY_CXX_ARGUMENTS[@]}"
