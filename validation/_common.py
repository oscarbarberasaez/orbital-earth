"""What every validation script shares: where it keeps downloads, and the record it writes.

Each script checks one claim of the docs and writes `validation/results/<name>.json`: the
numbers, the tolerance they are held to, pass or fail, and the environment that produced them
(commit, Python, packages, GPU and driver)."""

import contextlib
import json
import platform
import subprocess
import sys
import time
import urllib.request
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CACHE = HERE / "cache"  # downloads (ignored by git)


def _git(*args):
    try:
        out = subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _gpu():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version",
                              "--format=csv,noheader"], capture_output=True, text=True,
                             check=True, timeout=20)  # fmt: skip
        return out.stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        return None


def environment():
    versions = {}
    for name in ("orbital-earth", "numpy", "torch", "warp-lang", "miepython", "PythonicDISORT",
                 "scipy", "opencv-python-headless"):
        with contextlib.suppress(metadata.PackageNotFoundError):
            versions[name] = metadata.version(name)
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {
        "commit": _git("rev-parse", "HEAD"),
        "dirty": bool(status) if status is not None else None,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": versions,
        "gpu": _gpu(),
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def fetch(url, name):
    """A file from `url`, downloaded once into validation/cache/."""
    CACHE.mkdir(exist_ok=True)
    path = CACHE / name
    if not path.exists():
        tmp = path.with_suffix(path.suffix + ".part")
        with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
            f.write(r.read())
        tmp.replace(path)
    return path


def report(name, claim, checks, numbers, seconds):
    """Write the record and print it; `checks` is {label: (value, op, bound)} with op "<=" or
    ">=". Returns the process exit code (0 when every check holds)."""
    rows, ok = [], True
    for label, (value, op, bound) in checks.items():
        holds = value <= bound if op == "<=" else value >= bound
        ok &= bool(holds)
        rows.append({"check": label, "value": float(value), "op": op, "bound": float(bound),
                     "holds": bool(holds)})  # fmt: skip
    record = {"name": name, "claim": claim, "passed": ok, "checks": rows, "numbers": numbers,
              "seconds": round(seconds, 1), "environment": environment()}  # fmt: skip
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{name}.json"
    out.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{name}: {claim}")
    for r in rows:
        mark = "ok  " if r["holds"] else "FAIL"
        print(f"  {mark} {r['check']}: {r['value']:.6g} {r['op']} {r['bound']:.6g}")
    print(f"{'PASSED' if ok else 'FAILED'} ({seconds:.0f} s) -> {out}")
    return 0 if ok else 1
