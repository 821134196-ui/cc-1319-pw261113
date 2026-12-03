#!/usr/bin/env bash
# Run the full end-to-end demonstration (35 assertions).
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 -m chain_service.demo "$@"
