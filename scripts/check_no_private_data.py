"""Reject staged files that must stay local: private data, weights, and renders."""

from __future__ import annotations

import sys
from pathlib import PurePosixPath

# Only the repository-root copies are private; a fixture under tests/ is fine.
PRIVATE_DIRS = (
    "input",
    "out",
    "cache",
    ".venv",
    "web/node_modules",
    "web/dist",
)

# Large generated or model artefacts that never belong in git.
PRIVATE_SUFFIXES = {
    ".pt",
    ".ckpt",
    ".safetensors",
    ".ply",
    ".mp4",
    ".mov",
    ".splat",
}


def is_private(path: str) -> bool:
    """Return True when *path* points at private data or a generated artefact."""
    posix = PurePosixPath(path.replace("\\", "/"))
    if any(PurePosixPath(part) in posix.parents for part in PRIVATE_DIRS):
        return True
    return posix.suffix.lower() in PRIVATE_SUFFIXES


def main(argv: list[str]) -> int:
    """Exit non-zero when any argument names a private path."""
    blocked = [path for path in argv if is_private(path)]
    if not blocked:
        return 0

    for path in blocked:
        print(f"error: refusing to commit private or generated file: {path}", file=sys.stderr)
    print(
        "Keep these in the ignored working folders or outside the repository.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
