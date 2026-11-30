"""Render one view of the Earth: a camera at 420 km over the ocean north-west of Hawaii,
looking south-east past the islands towards the horizon, in the early afternoon.

    python examples/render_view.py --globe <globe> [--patch <patch>] --output hawaii.png
"""

import argparse

import cv2
import numpy as np

from orbital_earth import Camera, EarthRenderer


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--globe", required=True)
    parser.add_argument("--patch")
    parser.add_argument("--utc", default="2026-09-22T22:30:00Z")
    parser.add_argument("--output", default="view.png")
    parser.add_argument("--hdr", help="also save the linear radiance (.npy)")
    a = parser.parse_args()
    renderer = EarthRenderer(a.globe, a.patch, memory_fraction=0.9)
    # above 23 N 160 W at 420 km, looking at 19.5 N 155.5 W, a 50 mm lens on full frame
    camera = Camera.over(23.0, -160.0, 420e3, 19.5, -155.5, 1920, 1080, 39.6)
    radiance = renderer.render(camera, a.utc)
    image = renderer.to_srgb(radiance, camera, a.utc)
    cv2.imwrite(a.output, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    if a.hdr:
        np.save(a.hdr, radiance)
    print(a.output)


if __name__ == "__main__":
    main()
