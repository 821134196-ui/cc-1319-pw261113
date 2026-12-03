#!/usr/bin/env python3
"""Convenience entrypoint: ``python3 /workspace/demo.py``.

Equivalent to ``python3 -m chain_service.demo`` when run from the repo root.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from chain_service.demo import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
