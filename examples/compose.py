"""Compose the Earth behind the objects a render engine drew: a run of
examples/blender_render_target.py, examples/mujoco_render_target.py or
examples/isaac_render_target.py (or your own, see orbital_worlds.stage).

For every frame of the run: the camera of the engine placed in ECEF with the run's (or the
frame's) stage-to-ECEF transform, the Earth rendered by orbital-worlds for that camera at the
frame's UTC in the units of the engine's light (its calibrated k_rgb), the object composed over
it with its alpha, and the camera look. With several frames the exposure is planned over the
sequence (look.plan_exposure: no flicker, no lag); with one, metered on the composition.

    python examples/compose.py --run runs/blender-demo --globe <globe> --tiles <tiles>
    python examples/compose.py --run runs/isaac-demo --globe <globe> --data <data root>

Writes <run>/composed/<frame>.png (and -earth.png, the Earth alone) and, with --video FPS,
<run>/composed/video.mp4 (ffmpeg).
"""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

from orbital_worlds import Camera, CameraModel, EarthRenderer, composite_hdr, look


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="a run folder of an engine")
    parser.add_argument("--globe", required=True, help="global product (orbital-worlds globe)")
    parser.add_argument("--tiles", help="a tiled product: full resolution wherever it looks")
    parser.add_argument("--patch", help="a patch covering the views")
    parser.add_argument("--data", help="data root to build the views' patch (without --tiles)")
    parser.add_argument("--date", default=None, help="VIIRS day of the patch (default: UTC's)")
    parser.add_argument("--supersample", type=int, default=1)
    parser.add_argument("--scale", type=float, default=1.0,
                        help="the Earth's rays at this fraction of the resolution (faster)")
    parser.add_argument("--white-balance", choices=("daylight", "auto"), default="daylight",
                        help="auto: per image, as a camera's automatic white balance")
    parser.add_argument("--vram", type=float, help="GPU memory budget (GB)")
    parser.add_argument("--video", type=int, metavar="FPS", help="also a video at FPS")
    a = parser.parse_args()
    run = json.loads((a.run / "run.json").read_text(encoding="utf-8"))
    width, height, K = run["width"], run["height"], np.array(run["K"])
    views = []
    for f in run["frames"]:
        to_ecef = np.array(f.get("world_to_ecef", run["world_to_ecef"]))  # a moving stage
        views.append((Camera.from_usd(f["world_from_camera"], K, width, height, to_ecef),
                      f["utc"]))  # fmt: skip
    patch = a.patch
    if patch is None and a.tiles is None and a.data:
        from orbital_worlds.data.layout import Inputs
        from orbital_worlds.data.scene import build_scene_patch

        day = a.date or views[0][1][:10]
        patch = a.run / "patch"
        if not (patch / "patch.json").exists():
            print("building the views' patch ...", flush=True)
            if build_scene_patch(views, Inputs(a.data, day), patch) is None:
                patch = None
    # the Earth in the units of the engine's light
    model = CameraModel(k_rgb=run["k_rgb"], white_balance=a.white_balance)
    renderer = EarthRenderer(a.globe, patch, camera_model=model, vram_gb=a.vram,
                             tiles=a.tiles)  # fmt: skip
    out = a.run / "composed"
    out.mkdir(exist_ok=True)
    # first pass: the compositions (linear) and their metering
    metered, alphas = [], []
    for i, ((camera, utc), frame) in enumerate(zip(views, run["frames"], strict=True)):
        if a.tiles and i + 1 < len(views):
            renderer.prefetch(*views[i + 1])  # the next frame's patch, meanwhile
        rgba = np.load(a.run / f"{frame['name']}.npy")
        alpha = np.clip(rgba[..., 3], 0, 1)
        # straight colour, premultiplied here; an engine's exposure gain on its lights undone
        target = rgba[..., :3] * alpha[..., None] / float(frame.get("gain", 1.0))
        earth = renderer.render(camera, utc, supersample=a.supersample, scale=a.scale)
        composed = composite_hdr(earth, target, alpha)
        np.save(out / f"{frame['name']}-linear.npy", np.stack([composed, earth]).astype(np.float32))
        metered.append(renderer.white(composed, camera, utc, alpha))
        alphas.append(alpha)
        print(f"{frame['name']}: composed", flush=True)
    whites = look.plan_exposure(metered) if len(metered) > 1 else metered
    # second pass: the camera look with the planned exposure
    for (camera, utc), frame, white, alpha in zip(views, run["frames"], whites, alphas,
                                                  strict=True):  # fmt: skip
        linear = out / f"{frame['name']}-linear.npy"
        composed, earth = np.load(linear)
        for name, image in (("", composed), ("-earth", earth)):
            srgb = renderer.to_srgb(image, camera, utc, alpha=alpha, white=white)
            cv2.imwrite(str(out / f"{frame['name']}{name}.png"),
                        cv2.cvtColor(srgb, cv2.COLOR_RGB2BGR))  # fmt: skip
        linear.unlink()
    if a.video and shutil.which("ffmpeg"):
        names = [f["name"] for f in run["frames"]]
        listing = out / "frames.txt"
        listing.write_text("".join(f"file '{n}.png'\nduration {1 / a.video}\n" for n in names))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                        "-i", str(listing), "-r", str(a.video), "-c:v", "libx264", "-pix_fmt",
                        "yuv420p", "-crf", "18", str(out / "video.mp4")], check=True)
        print("video", out / "video.mp4")
    print("composed", len(views), "frames in", out)


if __name__ == "__main__":
    main()
