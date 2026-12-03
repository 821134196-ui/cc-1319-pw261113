#!/usr/bin/env bash
# (Re)train the v1/v2 tiny models and regenerate chain_service/artifacts/.
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 -m chain_service.train "$@"
