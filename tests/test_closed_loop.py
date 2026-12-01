import importlib.util
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "closed_loop", Path(__file__).resolve().parents[1] / "examples" / "closed_loop.py")
closed_loop = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(closed_loop)


def test_the_target_centre_comes_from_the_frame_or_from_the_box(tmp_path):
    # the frame file's alpha centroid, or, without one (--drop-raw), the centre of the
    # timing's box: the same point for a target that fills its box
    rgba = np.zeros((40, 60, 4), np.float32)
    rgba[10:20, 30:44, 3] = 1.0
    np.save(tmp_path / "f.npy", rgba)
    from_frame = closed_loop.target_centre({"rgba": str(tmp_path / "f.npy")})
    from_box = closed_loop.target_centre({"rgba": None, "timing": {"bbox": [30, 10, 44, 20]}})
    assert from_frame == pytest.approx((36.5, 14.5))
    assert from_box == pytest.approx(from_frame)
    assert closed_loop.target_centre({"rgba": None, "timing": {"bbox": [0, 0, 0, 0]}}) is None
    np.save(tmp_path / "e.npy", np.zeros_like(rgba))
    assert closed_loop.target_centre({"rgba": str(tmp_path / "e.npy")}) is None
    with pytest.raises(SystemExit, match="--timing"):
        closed_loop.target_centre({"rgba": None})
