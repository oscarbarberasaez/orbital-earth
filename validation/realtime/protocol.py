"""The renderer as a candidate, and the protocol that renders an item's frames with it.

The reference renderer's settings are fixed so that the memory plan of a busy GPU cannot change
them: 16-bit textures, the global layer at full resolution, and every 1080p frame marched in one
call (the PyTorch renderer draws its sample jitter per call: the chunk is part of the image).

Stills: `reset()`, then the frame. Clips: `reset()`, then each frame in order, with the frame
`prefetch` frames ahead (the item's; 8, as examples/render_orbit.py) prefetched before it.
"""

import time

import torch

from orbital_worlds import EarthRenderer
from orbital_worlds._core import drop_cuda_graphs

# the tiled patch's side fixed: chosen from the free memory, it would follow the machine's load
REFERENCE_RENDERER = {"texture_bits": 16, "globe_reduce": 1, "tiled_px": 4096}
REFERENCE_CHUNK = 1920 * 1080


class Candidate:
    """`EarthRenderer` with the reference's settings; `jitter_seed`: the clouds' sample jitter
    (the reference: the product's); the other keywords go to EarthRenderer (the realtime tier:
    backend="warp", quality="realtime")."""

    def __init__(self, globe, tiles=None, jitter_seed=None, **kwargs):
        kw = dict(REFERENCE_RENDERER)
        kw.update(kwargs)
        self.renderer = EarthRenderer(globe, tiles=tiles, **kw)
        if jitter_seed is not None:
            self.renderer.globe.jitter_seed = int(jitter_seed)

    def reset(self):
        """Forget the tiled patch (each still and each clip starts from none)."""
        r = self.renderer
        if r.tiled is None:
            return
        if r.tiled_pending is not None:
            r.tiled_pending[1].result()
        r.tiled_pending = None
        r.patch, r.tiled_box = None, None
        drop_cuda_graphs()
        if r.device.type == "cuda":
            torch.cuda.empty_cache()

    def prefetch(self, camera, when):
        self.renderer.prefetch(camera, when)

    def render(self, camera, when):
        return self.renderer.render(camera, when, as_tensor=True, chunk=REFERENCE_CHUNK)

    @property
    def tiled_box(self):
        return getattr(self.renderer, "tiled_box", None)


class Candidates:
    """One candidate per product (global, tiled), made when first needed; the previous one is
    released when the product changes (GPU memory)."""

    def __init__(self, globe, tiles, **kwargs):
        self.globe, self.tiles, self.kwargs = globe, tiles, kwargs
        self.key, self.current = None, None

    def get(self, products):
        if products != self.key:
            self.current = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            tiles = self.tiles if products == "tiled" else None
            self.current = Candidate(self.globe, tiles, **self.kwargs)
            self.key = products
        return self.current


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def render_item(candidate, item, frames):
    """Yield (index, radiance tensor, seconds, tiled box) for each frame of an item (`frames`:
    refs.item_frames(item)), rendered with the protocol (see the module)."""
    candidate.reset()
    ahead_n = int(item.get("prefetch", 0)) if item["kind"] == "sequence" else 0
    n = len(frames)
    for i, (camera, when, _) in enumerate(frames):
        ahead = min(i + ahead_n, n - 1)
        sync()
        t0 = time.perf_counter()  # the prefetch's own cost counts in the frame's time
        if ahead > i:
            candidate.prefetch(frames[ahead][0], frames[ahead][1])
        rad = candidate.render(camera, when)
        sync()
        yield i, rad, time.perf_counter() - t0, candidate.tiled_box
