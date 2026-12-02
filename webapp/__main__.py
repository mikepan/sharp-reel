"""``python -m webapp`` -> same as ``python -m webapp.server``."""

from __future__ import annotations

from .server import main

if __name__ == "__main__":
    raise SystemExit(main())
