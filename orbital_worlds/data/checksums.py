"""SHA-256 manifests of a data folder, to freeze the inputs and the products of a date.

NASA GIBS serves its imagery live and CelesTrak only the current elements, so the same command
on another day may download other bytes. A manifest records what a build used: one line per
file, `<sha256>  <path relative to the folder>`, sorted by path, the format of `sha256sum`
(`sha256sum -c SHA256SUMS` checks it too). `orbital-worlds checksums write <folder>` writes it,
`orbital-worlds checksums verify <folder>` says which files are missing, changed or extra.
"""

import contextlib
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

NAME = "SHA256SUMS"
_CHUNK = 1 << 20


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(_CHUNK):
            h.update(block)
    return h.hexdigest()


def _files(root, skip):
    root = Path(root)
    out = []
    for folder, dirs, names in os.walk(root, followlinks=True):
        dirs.sort()
        for name in names:
            rel = (Path(folder) / name).relative_to(root).as_posix()
            if rel not in skip:
                out.append(rel)
    return sorted(out)


def compute(root, workers=8):
    """{relative path: sha256} of every file under `root` (links followed), the manifest's own
    file left out."""
    root = Path(root)
    files = _files(root, {NAME})
    with ThreadPoolExecutor(workers) as pool:
        digests = pool.map(lambda rel: file_sha256(root / rel), files)
        return dict(zip(files, digests, strict=True))


def write(root, out=None, workers=8):
    """Write the manifest of `root` (default `<root>/SHA256SUMS`); returns its path and the
    number of files."""
    sums = compute(root, workers)
    out = Path(out) if out else Path(root) / NAME
    out.write_text("".join(f"{h}  {rel}\n" for rel, h in sums.items()), encoding="utf-8",
                   newline="\n")  # fmt: skip
    return out, len(sums)


def read(path):
    sums = {}
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        digest, sep, rel = line.partition("  ")
        if not sep or len(digest) != 64:
            raise ValueError(f"{path}:{n}: not '<sha256>  <path>'")
        sums[rel.lstrip("*")] = digest.lower()
    return sums


def verify(root, manifest=None, workers=8):
    """Compare `root` with its manifest: {"missing": [...], "changed": [...], "extra": [...]}
    (all empty when the folder holds exactly the recorded bytes)."""
    root = Path(root)
    expected = read(manifest or root / NAME)
    skip = {NAME}
    if manifest:
        with contextlib.suppress(ValueError):  # a manifest outside the folder
            skip.add(Path(manifest).resolve().relative_to(root.resolve()).as_posix())
    present = set(_files(root, skip))
    missing = sorted(set(expected) - present)
    common = sorted(set(expected) & present)
    with ThreadPoolExecutor(workers) as pool:
        actual = dict(zip(common, pool.map(lambda rel: file_sha256(root / rel), common),
                          strict=True))  # fmt: skip
    changed = [rel for rel in common if actual[rel] != expected[rel]]
    return {"missing": missing, "changed": changed, "extra": sorted(present - set(expected))}
