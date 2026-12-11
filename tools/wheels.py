"""Which torch and which prebuilt ExLlamaV3 wheel fit this venv (AMD / ROCm, Linux).

The engine's GitHub release publishes one wheel per (ROCm line x torch x Python).
The ROCm line and torch version live in the wheel's *local version*
("1.7.1+rocm10.0.torch2.13.0"), which pip does not match against anything - so
the wheel is resolved here and pip is handed one exact URL. A mismatch would
only show up later as an undefined-symbol ImportError.

    python tools/wheels.py --torch-req          # "torch==2.13.0+rocm10.0.0"
    python tools/wheels.py --url --python .venv/bin/python
    python tools/wheels.py                      # JSON summary

No wheel for this Python -> --url prints nothing and the launcher compiles the
engine with the ROCm SDK instead (see linux/start.sh).
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ENGINE_PACKAGE = "exllamav3"
ENGINE_VERSION = "1.7.1"
ENGINE_RELEASE = ("https://github.com/turboderp-org/exllamav3/releases/download/"
                  f"v{ENGINE_VERSION}/")
ENGINE_PLATFORM = "linux_x86_64"

# AMD's own package indexes: the ROCm build of torch, and the ROCm runtime
# wheels it depends on. Nothing of the system's /opt/rocm is used.
ROCM_VERSION = "10.0.0"
TORCH_INDEXES = ("https://stable.repo.amd.com/rocm/pytorch/whl-next/",
                 "https://stable.repo.amd.com/rocm/core/whl-next/")

# rocm line -> torch version -> cp tags, from the v1.7.1 release's asset list.
ENGINE_WHEELS: dict[str, dict[str, tuple[str, ...]]] = {
    "rocm10.0": {
        "2.13.0": ("cp312", "cp313", "cp314"),
    },
}


def _ver_key(v: str) -> tuple:
    return tuple(int(x) if x.isdigit() else 0 for x in v.split("."))


def rocm_line(local: str) -> str:
    """'rocm10.0.0' (torch's local version) -> 'rocm10.0' (the wheel's tag)."""
    m = re.match(r"(rocm\d+\.\d+)", local or "")
    return m.group(1) if m else ""


def interpreter_tags(python: Path | str) -> dict:
    code = ("import sys, sysconfig, json\n"
            "print(json.dumps({'py': 'cp%d%d' % sys.version_info[:2],\n"
            "  'plat': sysconfig.get_platform().replace('-', '_').replace('.', '_')}))\n")
    try:
        r = subprocess.run([str(python), "-c", code], capture_output=True, text=True, timeout=60)
        return json.loads(r.stdout.strip())
    except Exception:                       # noqa: BLE001
        return {"py": "", "plat": ""}


def preferred_torch(tags: dict, line: str = "rocm10.0") -> str:
    """The newest torch the engine release has a wheel for on this Python, or ""."""
    if (tags.get("plat") or "").lower() != ENGINE_PLATFORM:
        return ""
    builds = ENGINE_WHEELS.get(line) or {}
    usable = [v for v, cps in builds.items() if tags.get("py") in cps]
    return max(usable, key=_ver_key) if usable else ""


def torch_requirement(tags: dict, line: str = "rocm10.0") -> str:
    """Always pinned to the ROCm build: a bare 'torch' would resolve to PyPI's
    CUDA build, which installs fine and then finds no GPU."""
    want = preferred_torch(tags, line) or max(ENGINE_WHEELS[line], key=_ver_key)
    return f"torch=={want}+rocm{ROCM_VERSION}"


def torch_build(python: Path | str) -> tuple[str, str]:
    """('2.13.0', 'rocm10.0') for the torch installed in that venv."""
    code = ("import torch, sys\n"
            "base, _, local = torch.__version__.partition('+')\n"
            "sys.stdout.write(base + ' ' + local)\n")
    try:
        r = subprocess.run([str(python), "-c", code], capture_output=True, text=True, timeout=120)
        if r.returncode == 0 and r.stdout.strip():
            base, _, local = r.stdout.strip().partition(" ")
            return base, rocm_line(local)
    except Exception:                       # noqa: BLE001 - no torch yet, or no venv
        pass
    return "", ""


def engine_wheel_url(tags: dict, torch_version: str, line: str) -> str | None:
    """The one wheel that fits this venv, or None (-> source build)."""
    if (tags.get("plat") or "").lower() != ENGINE_PLATFORM:
        return None
    cps = (ENGINE_WHEELS.get(line) or {}).get(torch_version)
    if not cps or tags.get("py") not in cps:
        return None
    py = tags["py"]
    return (f"{ENGINE_RELEASE}exllamav3-{ENGINE_VERSION}+{line}.torch{torch_version}"
            f"-{py}-{py}-{ENGINE_PLATFORM}.whl")


def main(argv: list[str]) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--torch-req", action="store_true",
                    help="print the pinned torch requirement for --python")
    ap.add_argument("--url", action="store_true",
                    help="print the engine wheel URL for --python (empty if none)")
    a = ap.parse_args(argv)
    tags = interpreter_tags(a.python)
    if a.torch_req:
        print(torch_requirement(tags))
        return 0
    torch_version, line = torch_build(a.python)
    url = engine_wheel_url(tags, torch_version, line)
    if a.url:
        print(url or "")
        return 0
    print(json.dumps({"tags": tags, "torch": torch_version, "rocm": line,
                      "torch_requirement": torch_requirement(tags),
                      "engine_wheel": url}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
