#!/usr/bin/env bash
# Run the unittest suite (38 tests, stdlib only).
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 -m unittest discover -s tests -v "$@"
