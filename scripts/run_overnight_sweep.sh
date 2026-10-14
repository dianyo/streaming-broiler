#!/usr/bin/env bash
set -euo pipefail

POULTRY_PROJECT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$POULTRY_PROJECT"

exec "$POULTRY_PROJECT/.venv/bin/python" -u scripts/run_overnight_sweep.py "$@"
