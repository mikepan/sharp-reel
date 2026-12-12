"""Make gsplat's CUDA JIT build work on Windows / MSVC, reproducibly.

Background
----------
`pip install gsplat` gives you a pure-Python wheel: the CUDA kernels are JIT
compiled on first use.  That path was only ever exercised on Linux, and on
Windows it fails four different ways:

1. `-Wno-attributes` is a GCC flag; cl.exe rejects it ("D8021 invalid numeric
   argument").  -> `extra_cflags` must drop it on Windows.
2. CUDA 13.x ships CCCL headers that refuse MSVC's traditional preprocessor.
   -> nvcc needs `-Xcompiler /Zc:preprocessor` (passed via NVCC_APPEND_FLAGS).
3. gsplat's hand-written explicit template instantiations (`__INS__` macros)
   add `const` to some by-value output parameters that the declarations in
   `Rasterization.h` don't have.  Itanium ABI ignores top-level cv-qualifiers on
   by-value params, MSVC does not -> LNK2019 unresolved externals.
4. Every `import gsplat` re-runs PyTorch's JIT machinery (which insists on
   finding cl.exe), even when the .pyd already exists.

This script fixes 1, 3 and 4 in site-packages and then performs the one-time
toolchain build (needs nvcc + MSVC + Windows SDK, see below).  At runtime no
compiler is needed afterwards.

Prerequisites (one-time, admin):
    winget install --id Nvidia.CUDA -e
    winget install --id Microsoft.WindowsSDK.10.0.26100 -e
plus the MSVC C++ build tools (Visual Studio Build Tools, "Desktop development
with C++").

Usage:
    uv run python scripts/setup_windows_cuda.py            # patch + build
    uv run python scripts/setup_windows_cuda.py --dry-run  # report only
    uv run python scripts/setup_windows_cuda.py --no-build # patch only
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import gsplat

GS = Path(gsplat.__file__).parent
CSRC = GS / "cuda" / "csrc"
BACKEND = GS / "cuda" / "_backend.py"
HEADER = CSRC / "Rasterization.h"

COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)

PREBUILT_LOADER = '''def _load_prebuilt(name, build_dir):
    """Load an already-built extension straight from the JIT build directory.

    PyTorch's loader insists on a full compiler toolchain check even when the
    binary is already there, which makes every `import gsplat` require cl.exe and
    nvcc on PATH.  Loading the module directly keeps the *build* a one-time cost
    and the *runtime* toolchain-free.
    """
    import importlib.util

    for suffix in (".pyd", ".so"):
        path = os.path.join(build_dir, name + suffix)
        if not os.path.exists(path):
            continue
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            continue
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except ImportError:
            continue
        return module
    return None


_C = None

try:
    # Try to import the compiled module (via setup.py or pre-built .so)
    from gsplat import csrc as _C
except ImportError:
    _C = _load_prebuilt("gsplat_cuda", _get_build_directory("gsplat_cuda", verbose=False))

    # if that fails, try with JIT compilation
    if _C is not None:
        pass
    elif cuda_toolkit_available():'''


# --------------------------------------------------------------------------- #
# patch 1 + 4: _backend.py
# --------------------------------------------------------------------------- #
def patch_backend(dry: bool) -> bool:
    source = BACKEND.read_text(encoding="utf-8")
    original = source

    if 'os.name == "nt"' not in source:
        source = source.replace(
            'extra_cflags = [opt_level, "-Wno-attributes"]',
            "# MSVC (cl.exe) rejects the GCC-style \"-Wno-attributes\" flag (D8021).\n"
            '        extra_cflags = [opt_level] if os.name == "nt" else [opt_level, "-Wno-attributes"]',
        )

    if "_load_prebuilt" not in source:
        head = "_C = None\n\ntry:\n    # Try to import the compiled module (via setup.py or pre-built .so)\n"
        head += "    from gsplat import csrc as _C\nexcept ImportError:\n"
        tail = "    # if that fails, try with JIT compilation\n    if cuda_toolkit_available():"
        if head not in source or tail not in source:
            print("  ! _backend.py: unexpected layout, skipping loader patch")
        else:
            source = source.replace(head + tail, PREBUILT_LOADER)

    if source == original:
        print("  = _backend.py already patched")
        return False
    print("  * _backend.py: applying MSVC flag / prebuilt-loader patches")
    if not dry:
        BACKEND.write_text(source, encoding="utf-8")
    return True


# --------------------------------------------------------------------------- #
# patch 3: explicit instantiations vs Rasterization.h
# --------------------------------------------------------------------------- #
def split_params(text: str) -> list[str]:
    parts, depth, cur = [], 0, []
    for ch in text:
        if ch in "(<[{":
            depth += 1
        elif ch in ")>]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    if "".join(cur).strip():
        parts.append("".join(cur))
    return parts


def normalize(param: str) -> str:
    return re.sub(r"\s+", " ", COMMENT_RE.sub("", param).replace("\\", " ")).strip()


def scan_to_close(text: str, start: int) -> int:
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return i + 1
    raise ValueError("unbalanced parentheses")


def parse_declarations(header: str) -> dict[str, list[str]]:
    decls = {}
    for m in re.finditer(r"void\s+(launch_\w+)\s*\(", header):
        open_paren = m.end() - 1
        close = scan_to_close(header, open_paren)
        decls[m.group(1)] = [normalize(p) for p in split_params(header[open_paren + 1 : close - 1])]
    return decls


def find_macro_blocks(source: str) -> list[tuple[int, int, str]]:
    blocks = []
    for m in re.finditer(r"#define\s+__INS__\s*\([^)]*\)", source):
        end = m.end()
        while end < len(source):
            nl = source.find("\n", end)
            if nl == -1:
                end = len(source)
                break
            if source[end:nl].rstrip().endswith("\\"):
                end = nl + 1
            else:
                end = nl
                break
        blocks.append((m.start(), end, source[m.start() : end]))
    return blocks


def render_macro(name: str, params: list[str]) -> str:
    lines = ["#define __INS__(CDIM) \\", f"    template void {name}<CDIM>( \\"]
    for i, p in enumerate(params):
        lines.append(f"        {p}" + ("" if i == len(params) - 1 else ",") + " \\")
    lines.append("    );")
    return "\n".join(lines)


def patch_instantiations(dry: bool) -> int:
    decls = parse_declarations(HEADER.read_text(encoding="utf-8"))
    fixed = 0
    for cu in sorted(CSRC.glob("*.cu")):
        source = cu.read_text(encoding="utf-8")
        new_source = source
        count = 0
        for start, end, body in reversed(find_macro_blocks(source)):
            m = re.search(r"template\s+void\s+(launch_\w+)\s*<[^>]*>\s*\(", body)
            if not m:
                continue
            name = m.group(1)
            open_paren = m.end() - 1
            close = scan_to_close(body, open_paren)
            params = [normalize(p) for p in split_params(body[open_paren + 1 : close - 1])]
            declared = decls.get(name)
            if declared is None or params == declared:
                continue
            print(f"  * {cu.name}: {name} ({sum(a != b for a, b in zip(params, declared))} param)")
            new_source = new_source[:start] + render_macro(name, declared) + new_source[end:]
            count += 1
        if count:
            fixed += count
            if not dry:
                cu.write_text(new_source, encoding="utf-8")
    if not fixed:
        print("  = explicit instantiations already match the declarations")
    return fixed


# --------------------------------------------------------------------------- #
# patch 2 + one-time build
# --------------------------------------------------------------------------- #
def find_cuda_home() -> Path | None:
    for var in ("CUDA_HOME", "CUDA_PATH"):
        if os.environ.get(var):
            candidate = Path(os.environ[var])
            if (candidate / "bin" / "nvcc.exe").exists():
                return candidate
    base = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
    if base.exists():
        versions = sorted(base.glob("v*"), key=lambda p: p.name, reverse=True)
        for v in versions:
            if (v / "bin" / "nvcc.exe").exists():
                return v
    return None


def find_vcvars() -> Path | None:
    vswhere = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe")
    if not vswhere.exists():
        return None
    try:
        out = subprocess.check_output(
            [str(vswhere), "-latest", "-products", "*", "-property", "installationPath"],
            text=True,
        ).strip()
    except subprocess.CalledProcessError:
        return None
    if not out:
        return None
    bat = Path(out) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
    return bat if bat.exists() else None


def build(cuda_home: Path, vcvars: Path) -> int:
    print(f"  * building gsplat CUDA extension (CUDA {cuda_home.name}, {vcvars.parent})")
    inner = " && ".join(
        [
            f'call "{vcvars}" >nul',
            'set NVCC_APPEND_FLAGS=-Xcompiler /Zc:preprocessor',
            'set TORCH_CUDA_ARCH_LIST=8.9',
            'uv run python -c "import gsplat.cuda._backend as b; print(\'gsplat _C:\', type(b._C).__name__)"',
        ]
    )
    env = os.environ.copy()
    env["CUDA_HOME"] = str(cuda_home)
    env["PATH"] = f"{cuda_home / 'bin'};{env['PATH']}"
    # shell=True so cmd.exe parses the quoted vcvars path itself
    return subprocess.call(inner, shell=True, env=env)


def main() -> int:
    dry = "--dry-run" in sys.argv
    do_build = "--no-build" not in sys.argv

    print(f"gsplat {gsplat.__version__} at {GS}")
    print("1. patching _backend.py")
    patch_backend(dry)
    print("2. aligning explicit template instantiations with Rasterization.h")
    patch_instantiations(dry)

    if dry:
        print("\ndry run: nothing written")
        return 0

    if not do_build:
        return 0

    print("3. building CUDA extension")
    cuda_home = find_cuda_home()
    vcvars = find_vcvars()
    if cuda_home is None:
        print("  ! no CUDA toolkit found - install with: winget install --id Nvidia.CUDA -e")
        return 1
    if vcvars is None:
        print("  ! no MSVC build tools found - install VS Build Tools with the C++ workload")
        return 1
    code = build(cuda_home, vcvars)
    if code != 0:
        print(f"  ! build failed (exit {code})")
        return code
    print(
        "\ndone. `uv run python scripts/render_reference.py` now runs on GPU with no "
        "compiler on PATH."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
