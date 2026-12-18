#!/usr/bin/env bash
set -euo pipefail
# Use the policy environment here. The simulator runs under --sim-python.
exec python -m paidexing.evaluate run "$@"
