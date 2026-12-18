"""Reproducibility across machines: five small views of a synthetic Earth (day with clouds, the
terminator, night with city lights, the limb, a tiled patch) rendered on the CPU against the
reference images of tests/data/references.npz (the torch backend's on the CPU, float32 linear
radiance; tests/data/make_references.py makes them and records the code's commit and the
versions that made them)."""

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "make_references", Path(__file__).parent / "data" / "make_references.py")  # fmt: skip
references = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(references)

HAS_WARP = importlib.util.find_spec("warp") is not None
# |image - reference| over the reference's largest value, per view: (worst pixel, mean). Three
# times the largest difference measured in the CI's environments on 2026-12-18 (docs/model.md,
# Declared approximations): torch on Windows is the references to the bit; on Linux (torch 2.1,
# 2.9 and 2.16) TORCH_MEASURED; Warp's CPU backend with the reference's jitter differs from
# torch by float32 rounding (its sums in another order), WARP_MEASURED on Windows and Linux
# alike. The margin is for the CI's CPUs, other than the one measured (vector units round
# differently); a change of the jitter's draw alone moves a view by ~4e-2, the GPU's by ~2e-2
TORCH_MEASURED = (3.7e-5, 1.5e-6)
WARP_MEASURED = (2.1e-4, 2.7e-5)
TOLERANCE = {"torch": tuple(3 * x for x in TORCH_MEASURED),
             "warp": tuple(3 * x for x in WARP_MEASURED)}  # fmt: skip


@pytest.mark.parametrize("backend", ["torch", pytest.param(
    "warp", marks=pytest.mark.skipif(not HAS_WARP, reason="needs warp-lang"))])  # fmt: skip
def test_the_cpu_renders_match_the_reference_images(backend):
    reference, meta = references.load()
    images = references.render(backend, "cpu")
    worst, mean = TOLERANCE[backend]
    for name, (d_max, d_mean) in references.differences(images, reference).items():
        assert d_max < worst and d_mean < mean, (name, backend, d_max, d_mean, meta)
