#!/usr/bin/env python3
"""Convenience entrypoint: ``python3 /workspace/serve.py --port 8080``."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from chain_service.server import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
