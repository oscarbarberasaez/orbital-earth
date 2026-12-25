"""The warp backend's realtime tier (`EarthRenderer(backend="warp", quality="realtime")`)
against the PyTorch renderer on 26 items: 12 stills (1920 x 1080) with the global product, the
10 low-orbit ones also with the tiled product, and 4 clips of 60 frames with the tiled product
(the orbit of examples/render_orbit.py at the real speed over the day, the terminator and the
night, and at 1 s of orbit per frame across a change of the tiled patch). The views, the clips
and what each stresses: validation/realtime/scenes.py.

Every candidate frame is encoded with the reference's white and white balance
(validation/realtime/refs.py), so exposure can neither hide nor make a difference. The metrics
(validation/realtime/metrics.py): on the 8-bit sRGB, PSNR, the absolute error in codes (95th
percentile), CIEDE2000 (mean, 99th percentile); on the linear radiance, the luminance bias
relative to the white; on the clips, flicker (the change of the error from frame to frame, per
pixel and over 4 x 4 blocks), the excess of temporal second differences (boiling), and one-frame
jumps over 64 x 64 tiles and over the whole frame.

The limits (validation/realtime/thresholds.json, tier "indistinguishable"): PSNR >= 42 dB,
mean ΔE00 <= 0.3, ΔE00 p99 <= 1.5, 95 % of the pixels within 2 codes, |bias| <= 0.2 % of the
white, flicker <= 0.5 codes (0.15 over 4 x 4 blocks), HF excess <= 0.25, tile pop <= 1 code,
global pop <= 0.1 code. Each relaxed where the PyTorch renderer's own sampling noise is larger:
the seed floor, the PyTorch renderer with another sample-jitter seed against the reference
(item["seed_floor"]); a "max" limit becomes max(a, 1.5 x floor), a PSNR limit min(a, floor -
3.5 dB). The "realtime" tier, looser, is reported beside it.

Claim (README, "Backends and quality tiers"): the realtime tier passes the strictest tier of
that comparison on the 26 items, mean ΔE00 <= 0.3, PSNR >= 42 dB, 95 % of the pixels within 2
levels of 8 bits, and limits on flicker and on one-frame jumps (each relaxed where two runs of
the PyTorch renderer differ more). Needs a CUDA GPU, warp-lang and opencv; ~1 min on an RTX
5080 against an existing set (reading its 4 GB, all 26 items).

Compare with an existing reference set:

    python validation/realtime_quality.py --refs <set>/manifest.json [--globe G] [--tiles T]
                                          [--items 'still/*,seq/day'] [--renderer-kwargs J]

The candidate must have the model the set was made with: a set made by --generate records its
cloud shading, and a different one is refused. The set of 2026-12-01 (refs_v2, made before the
DISORT table became the default on 2026-12-18) records none and needs
--renderer-kwargs '{"atmosphere": {"cloud_shading": "two_stream"}}'.

Make a reference set with the PyTorch renderer (hours for all 26 items and ~4 GB; `--items` for
a part), then compare with it. `--seeds N`: the reference with the product's jitter seed s, and
the same items with seeds s + 1 ... s + N - 1; s + 1 is the seed floor, the others are held out
and judged like a candidate (the thresholds must pass them):

    python validation/realtime_quality.py --generate <set> [--seeds 2] [--items ...]

(--globe and --tiles default to $ORBITAL_WORLDS_GLOBE and $ORBITAL_WORLDS_TILES, else the
products named in the manifest.)
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from _common import report
from realtime import metrics, refs, scenes
from realtime.protocol import REFERENCE_CHUNK, REFERENCE_RENDERER, Candidates, render_item

from orbital_worlds import look

THRESHOLDS = Path(__file__).resolve().parent / "realtime" / "thresholds.json"
REALTIME = {"backend": "warp", "quality": "realtime"}
LOOKAHEAD = 6  # reference frames read ahead in threads while the GPU works


# --- judging ------------------------------------------------------------------------------------


def limits(thresholds, kind, floor=None):
    """{tier: {metric: ("min" | "max", limit)}} of an item: a rule {"max": a} is the limit a;
    with "floor_x": k it becomes max(a, k x floor), and {"min": a, "floor_db": d} min(a, floor -
    d), `floor` the item's seed floor."""
    floor = floor or {}
    out = {}
    for tier, spec in thresholds["tiers"].items():
        lim = {}
        for name, rule in spec[kind].items():
            f = floor.get(name)
            if "max" in rule:
                v = rule["max"]
                if f is not None and "floor_x" in rule and np.isfinite(f):
                    v = max(v, rule["floor_x"] * abs(f))
                lim[name] = ("max", float(v))
            if "min" in rule:
                v = rule["min"]
                if f is not None and "floor_db" in rule and np.isfinite(f):
                    v = min(v, f - rule["floor_db"])
                lim[name] = ("min", float(v))
        out[tier] = lim
    return out


def holds(op, limit, value):
    return value >= limit if op == "min" else abs(value) <= limit


def judge(result, thresholds, floor=None):
    """{tier: {"pass", "fails", "limits"}} of an item's metrics."""
    out = {}
    for tier, lim in limits(thresholds, result["kind"], floor).items():
        fails = [f"{name} {result['metrics'][name]:.4g} {'<' if op == 'min' else '>'} {v:.4g}"
                 for name, (op, v) in lim.items()
                 if name in result["metrics"] and not holds(op, v, result["metrics"][name])]
        out[tier] = {"pass": not fails, "fails": fails, "limits": lim}  # fmt: skip
    return out


# --- comparing ----------------------------------------------------------------------------------


def compare_item(m, item, cands, device, reader):
    """The metrics of one item: a candidate renders its frames with the protocol, each is
    encoded with the reference's white and compared with the reference's files."""
    frames = refs.item_frames(item)

    def load(i):
        f = frames[i][2]
        return m.srgb(f), m.radiance(f)

    pending = {i: reader.submit(load, i) for i in range(min(LOOKAHEAD, len(frames)))}
    temporal = metrics.Temporal() if item["kind"] == "sequence" else None
    per_frame, times = [], []
    for i, rad, seconds, _ in render_item(cands.get(item["products"]), item, frames):
        f = frames[i][2]
        if i + LOOKAHEAD < len(frames):
            pending[i + LOOKAHEAD] = reader.submit(load, i + LOOKAHEAD)
        srgb, radiance = pending.pop(i).result()
        ref_u8 = torch.from_numpy(srgb).to(device)
        ref_rad = torch.from_numpy(radiance).to(device)
        cand_rad = rad.to(device=device, dtype=torch.float32)
        cand_u8 = refs.to_srgb(cand_rad, f["white"], f["balance"])
        per_frame.append(metrics.frame_metrics(ref_u8, cand_u8, ref_rad, cand_rad, f["white"]))
        times.append(seconds)
        if temporal is not None:
            temporal.add(ref_u8, cand_u8)
    if item["kind"] == "still":
        mm = per_frame[0]
    else:
        mm = metrics.aggregate(per_frame)
        mm.update(temporal.result())
    t = np.array(times)
    timing = {"first_s": float(t[0]),
              "steady_s": float(np.median(t[1:])) if len(t) > 1 else None}  # fmt: skip
    return {"id": item["id"], "kind": item["kind"], "frames": len(per_frame), "metrics": mm,
            "candidate_timing": timing}  # fmt: skip


def compare_all(m, items, cands, thresholds, label):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    items = sorted(items, key=lambda it: it["products"] != "global")  # one renderer per product
    results = []
    with ThreadPoolExecutor(4) as reader:
        for item in items:
            t0 = time.perf_counter()
            r = compare_item(m, item, cands, device, reader)
            r["verdict"] = judge(r, thresholds, item.get("seed_floor"))
            results.append(r)
            mm = r["metrics"]
            v = " ".join(f"{k}:{'PASS' if x['pass'] else 'FAIL'}" for k, x in r["verdict"].items())
            print(f"{label} {item['id']}: psnr {mm.get('psnr', mm.get('psnr_mean')):.2f} dE "
                  f"{mm.get('de_mean', mm.get('de_mean_mean')):.3f} | {v} "
                  f"({time.perf_counter() - t0:.0f} s)", flush=True)  # fmt: skip
    return results


# --- making a reference set ---------------------------------------------------------------------


def item_specs():
    """The items in their canonical order, without the rendered results."""
    out = []
    for name, (desc, stresses, make, when, tiled) in scenes.STILLS.items():
        camera = make()
        for product in ("global", "tiled") if tiled else ("global",):
            out.append({"id": f"still/{name}/{product}", "kind": "still", "name": name,
                        "products": product, "description": desc, "stresses": stresses,
                        "frames": [{"camera": refs.camera_to_json(camera),
                                    "utc": refs.utc_to_json(when)}]})  # fmt: skip
    for name, (desc, stresses, offset, step, n) in scenes.SEQUENCES.items():
        frames = scenes.orbit_frames(offset, step, n)
        out.append({"id": f"seq/{name}", "kind": "sequence", "name": name, "products": "tiled",
                    "description": desc, "stresses": stresses, "offset_s": offset,
                    "step_s": step, "fps": 30, "prefetch": scenes.SEQUENCE_PREFETCH,
                    "frames": [{"camera": refs.camera_to_json(c), "utc": refs.utc_to_json(w)}
                               for c, w in frames]})  # fmt: skip
    return out


def make_item(cand, item, root, writer):
    """Render an item with the PyTorch renderer and write its files; its frames get their
    white (stills: the automatic exposure; clips: look.plan_exposure over the clip of
    look.sequence_meter on the ground pixels, as examples/render_orbit.py) and balance."""
    r = cand.renderer
    frames = refs.item_frames(item)
    if item["kind"] == "still":
        stems = [f"stills/{item['name']}-{item['products']}"]
    else:
        stems = [f"sequences/{item['name']}/{i:05d}" for i in range(len(frames))]
    (root / stems[0]).parent.mkdir(parents=True, exist_ok=True)
    rads, metered, futures = [], [], []
    for i, rad, seconds, box in render_item(cand, item, frames):
        camera, when, frame = frames[i]
        if item["kind"] == "still":
            metered.append(float(r.white(rad, camera, when)))
        else:
            hit = metrics.ground_hit(camera, when, rad.device)
            on_ground = rad[hit]
            metered.append(look.sequence_meter(on_ground, r.white(on_ground, camera, when))
                           if bool(hit.any()) else None)  # fmt: skip
        rads.append(rad)
        frame.update({"radiance": f"{stems[i]}.npz", "srgb": f"{stems[i]}.png",
                      "render_s": round(seconds, 4), "tiled_box": box})  # fmt: skip
    whites = metered if item["kind"] == "still" else look.plan_exposure(metered)
    for i, (_, _, frame) in enumerate(frames):
        balance = [float(x) for x in r.balance(rads[i])]
        srgb = refs.to_srgb(rads[i], whites[i], balance).cpu().numpy()
        rad_np = rads[i].cpu().numpy()
        frame.update({"white": float(whites[i]), "balance": balance})
        futures.append(writer.submit(refs.save_radiance, root / frame["radiance"], rad_np,
                                     whites[i]))  # fmt: skip
        futures.append(writer.submit(refs.write_png, root / frame["srgb"], srgb))
    for f in futures:
        f.result()


def generate(root, globe, tiles, patterns, seeds, thresholds, extra):
    """Make the reference set in `root` (see the module), every renderer made with the
    EarthRenderer keywords `extra`; returns the held-out seeds' results."""
    from fnmatch import fnmatch

    root.mkdir(parents=True, exist_ok=True)
    pats = [x for x in (patterns or "*").split(",") if x]
    items = [it for it in item_specs() if any(fnmatch(it["id"], q) for q in pats)]
    items.sort(key=lambda it: it["products"] != "global")
    cands = Candidates(globe, tiles, **extra)
    with ThreadPoolExecutor(4) as writer:
        for item in items:
            t0 = time.perf_counter()
            make_item(cands.get(item["products"]), item, root, writer)
            print(f"reference {item['id']} ({time.perf_counter() - t0:.0f} s)", flush=True)
    seed = cands.current.renderer.globe.jitter_seed
    shading = cands.current.renderer.atmosphere.cloud_shading
    cands = None
    head = {"format": "orbital-worlds quality references, version 1",
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "products": {"globe": str(globe), "tiles": str(tiles)},
            "renderer": {"EarthRenderer": {**REFERENCE_RENDERER, **extra},
                         "chunk": REFERENCE_CHUNK, "jitter_seed": seed,
                         "cloud_shading": shading},
            "items": items}  # fmt: skip
    refs.write_json(root / "manifest.json", head)
    m = refs.Manifest(root / "manifest.json")
    held_out = {}
    for k in range(1, seeds):
        others = Candidates(globe, tiles, jitter_seed=seed + k, **extra)
        results = compare_all(m, m.data["items"], others, thresholds, f"seed {seed + k}")
        if k == 1:  # the seed floor
            by_id = {r["id"]: r for r in results}
            for item in m.data["items"]:
                item["seed_floor"] = {key: v for key, v in by_id[item["id"]]["metrics"].items()
                                      if isinstance(v, (int, float))}  # fmt: skip
            head["items"] = m.data["items"]
            head["seed_floor"] = f"jitter seed {seed + k} against the reference"
            refs.write_json(root / "manifest.json", head)
        else:
            floors = {it["id"]: it.get("seed_floor") for it in m.data["items"]}
            for r in results:
                r["verdict"] = judge(r, thresholds, floors[r["id"]])
            held_out[seed + k] = results
    return held_out


# --- the record ---------------------------------------------------------------------------------


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--refs", type=Path, help="the manifest.json of a reference set")
    p.add_argument("--generate", type=Path, help="make a reference set in this folder first")
    p.add_argument("--seeds", type=int, default=2,
                   help="with --generate: the reference's seed and N - 1 more (default 2)")
    p.add_argument("--globe", default=os.environ.get("ORBITAL_WORLDS_GLOBE"))
    p.add_argument("--tiles", default=os.environ.get("ORBITAL_WORLDS_TILES"))
    p.add_argument("--items", help="comma-separated glob patterns of item ids (default all)")
    p.add_argument("--renderer-kwargs", default="{}",
                   help="JSON: more EarthRenderer keywords for every renderer, e.g. "
                        '\'{"atmosphere": {"cloud_shading": "two_stream"}}\'')
    p.add_argument("--name", default="realtime_quality", help="the record's name")
    a = p.parse_args()
    if (a.refs is None) == (a.generate is None):
        p.error("one of --refs or --generate")
    thresholds = refs.read_json(THRESHOLDS)
    extra = json.loads(a.renderer_kwargs)
    t0 = time.time()
    held_out = {}
    if a.generate is not None:
        if not a.globe or not a.tiles:
            p.error("--generate needs --globe and --tiles (or the environment variables)")
        held_out = generate(a.generate, a.globe, a.tiles, a.items, a.seeds, thresholds, extra)
        a.refs = a.generate / "manifest.json"
    m = refs.Manifest(a.refs)
    globe = a.globe or m.data["products"]["globe"]
    tiles = a.tiles or m.data["products"]["tiles"]
    items = m.select(a.items)
    cands = Candidates(globe, tiles, **REALTIME, **extra)
    made_with = m.data.get("renderer", {}).get("cloud_shading")
    first = min(items, key=lambda it: it["products"] != "global")["products"]
    shading = cands.get(first).renderer.atmosphere.cloud_shading
    if made_with is None:
        print(f"the set does not say which cloud shading made it: the candidate's is {shading!r}"
              " (sets made before the table, 2026-12-18, need two_stream)", flush=True)
    elif made_with != shading:
        p.error(f"the set was made with cloud_shading {made_with!r}, the candidate has "
                f"{shading!r}: --renderer-kwargs")
    results = compare_all(m, items, cands, thresholds, "realtime")
    tier = "indistinguishable"
    checks = {}
    for r in results:
        lim = r["verdict"][tier]["limits"]
        for name, (op, v) in lim.items():
            if name in r["metrics"]:
                value = r["metrics"][name]
                checks[f"{r['id']}: {name}"] = (value if op == "min" else abs(value),
                                                ">=" if op == "min" else "<=", v)  # fmt: skip
    for s, rs in held_out.items():
        for r in rs:
            checks[f"held-out seed {s}, {r['id']}: passes {tier}"] = (
                float(r["verdict"][tier]["pass"]), ">=", 1)
    if not a.items:
        checks["items compared"] = (len(results), ">=", 26)

    def psnr(r):
        return r["metrics"].get("psnr", r["metrics"].get("psnr_mean"))

    worst = min(results, key=psnr)
    numbers = {
        "refs": a.refs.resolve().parent.name, "candidate": {**REALTIME, **extra},
        "cloud_shading": {"candidate": shading, "references": made_with},
        "items": len(results),
        "passed": {t: sum(r["verdict"][t]["pass"] for r in results)
                   for t in thresholds["tiers"]},
        "worst_psnr": {"id": worst["id"], "psnr": psnr(worst)},
        "results": results,
        "held_out_seeds": {str(s): {"passed": sum(r["verdict"][tier]["pass"] for r in rs),
                                    "of": len(rs)} for s, rs in held_out.items()},
    }  # fmt: skip
    return report(a.name, "the realtime tier passes 'indistinguishable' against the PyTorch "
                  "renderer on 26 stills and clips: mean ΔE00 <= 0.3, PSNR >= 42 dB, 95 % of "
                  "pixels within 2 codes, flicker and pops, relaxed to the seed floor (README)",
                  checks, numbers, time.time() - t0)


if __name__ == "__main__":
    sys.exit(main())
