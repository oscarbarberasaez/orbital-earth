"""Several cameras of one scene drawn by one renderer (`EarthRenderer.for_camera`): each keeps what
belongs to its view (the reuse's history, the air tables, the last render's fill, the patch's
focus) and all share what belongs to the scene (the globe, the clouds, the tiled product), so that
drawing them in turn costs each what it costs alone.

The tiled patch is shared by the cameras whose ground one box holds: it is assembled for the needs
of all of them. A camera that looks elsewhere holds a patch of its own (`CameraRenderer.holder`),
no larger than its need, where the GPU's memory has room for it (`_room`); else the patch goes from
one to the other, assembled again at each change, as it does without `for_camera`.

A camera whose view lies in that of another already drawn in the step has its image turned, and no
rays (`fast.turn`). With the reuse, a camera also takes from the samples the others drew for the
same step the ground it sees too (`fast.reuse`): the rays traced grow with the ground seen, not with
the number of cameras. One whose ground the others see nearly whole keeps no samples: it is drawn
from theirs."""

import copy

import torch

from .render import EarthRenderer, hull

# what goes with a patch: of the camera that holds it (`holder`); the rest of the renderer's
# attributes are read from it, and what a camera sets is its own
HELD = {"tiled_box": None, "tiled_pending": None, "tiled_worker": None, "_tiled_stream": None,
        "assembly_s": 2.0}  # fmt: skip
ASSEMBLY = 1.3  # the memory an assembly takes beside the patch it makes, in patches


class CameraRenderer(EarthRenderer):
    """One of the cameras of `base` (EarthRenderer.for_camera)."""

    def __init__(self, base, name):
        self.base, self.name = base, name
        self.holder = base  # whose patch this camera draws: the renderer's, a camera's, its own
        self._held = None  # its own patch
        self._seen, self._auto_next, self._need = [], None, None
        self.focus_rad = None
        self._own = (None, None)  # (the patch, the same with this view's focus)
        self._focus = torch.zeros(4, dtype=torch.float64, device=base.device)
        self._fast = None if base._fast is None else base._fast.for_view(self)
        self.reuse = None
        if base.reuse is not None:
            self._set_reuse("world", base.reuse.reanchor)

    def __getattr__(self, name):  # (what this view has not of its own)
        d = self.__dict__
        if "base" not in d:
            raise AttributeError(name)
        return getattr(d["holder"] if name in HELD and d["holder"] is not self else d["base"], name)

    def __setattr__(self, name, value):
        if name in HELD and self.holder is not self:
            setattr(self.holder, name, value)
        else:
            object.__setattr__(self, name, value)

    @property
    def patch(self):
        """The holder's patch with this view's focus (its other maps the same tensors)."""
        h = self.holder
        patch = h._held if isinstance(h, CameraRenderer) else h.patch
        if patch is None or getattr(patch, "focus", None) is None:
            return patch
        if self._own[0] is not patch:
            self._own = (patch, patch._replace(focus=self._focus))
        return self._own[1]

    @patch.setter
    def patch(self, patch):
        self._own = (None, None)
        if isinstance(self.holder, CameraRenderer):
            self.holder._held = patch
        else:
            self.holder.patch = patch

    # --- whose patch -----------------------------------------------------------------------------

    def _hold(self, holder):
        """Draw the patch of `holder` from now on (this camera's own given up with it)."""
        if holder is self.holder:
            return
        if self.holder is self:
            if self.tiled_pending is not None:
                self._handed_over(self.tiled_pending[1].result())
                self.tiled_pending = None
            self._give_up_patch()
            for name in HELD:
                self.__dict__.pop(name, None)
        self.holder = holder
        self._own, self._seen, self._auto_next = (None, None), [], None
        if self._fast is not None:
            self._fast.release_patch()
        if holder is self:
            self.__dict__.update(HELD)

    def _choose_patch(self, need):
        """The patch this camera draws for its `need`: the one it draws while it holds the need or
        can be assembled for it and the others that draw it; else another's; else its own."""
        if need is None or self._covers(self.tiled_box, need):
            return
        root = self.base
        holders = {id(v.holder): v.holder for v in root.cameras.values()}
        if any(v.holder is self and v is not self for v in root.cameras.values()):
            return  # (others draw this camera's: it keeps it)
        holders = [self.holder, *(h for h in (root, *holders.values()) if h is not self.holder)]
        for h in holders:  # (one that holds it already, before any is assembled)
            if h._covers(h.tiled_box, need):
                return self._hold(h)
        for h in holders:
            others = [n for n in h._others(of=h) if n is not need] if h is not self else []
            if self._joint(h, need, others):
                return self._hold(h)
        if self.holder is not self and self._room(need):
            self._hold(self)

    @staticmethod
    def _joint(holder, need, others):
        """Whether one box of `holder` can hold `need` and the `others`."""
        for other in others:
            need = hull(need, other)
        return holder._covers(holder._box_about(need), need)

    def _prefetch_box(self, need, later=()):
        """The next patch ahead: that of all the cameras that draw this one's where it can hold
        them too; else one of its own, this one drawn meanwhile."""
        if self.holder is not self and not self._joint(self.holder, need, self._others()):
            if not self._room(need):
                return
            held, box = self.patch, self.tiled_box
            self.holder = self
            self.__dict__.update(HELD)
            self.patch, self.tiled_box = held, box
        super()._prefetch_box(need, later)

    def _box_about(self, need):
        """The box around `need` in whole blocks: a camera's own patch no larger than it takes."""
        if self.holder is not self:
            return self.holder._box_about(need)
        return super()._box_about(need, tight=True)

    def _room(self, need):
        """Whether the GPU has the memory for another patch, of `need`, and its assembly (never
        with a single one: `handover`)."""
        if self._single():
            return False
        if self.device.type != "cuda":
            return True
        some = [h for h in (self.base, *self.base.cameras.values())
                if (h.patch if h is self.base else h._held) is not None]  # fmt: skip
        if not some:
            return True
        patch = some[0].patch
        texel = sum(t.numel() * t.element_size() for t in _tensors(tuple(patch)) if t.dim() > 1)
        texel /= patch.cover.numel()  # bytes a texel
        box = super()._box_about(need, tight=True)
        side = [(b - a) / self.tiled.block_deg + 2 for a, b in (box[:2], box[2:])]
        wanted = texel * side[0] * side[1] * self.tiled.block_px**2 * (1.0 + ASSEMBLY)
        return self._fits(wanted)


def _tensors(x):
    if isinstance(x, torch.Tensor):
        yield x
    elif isinstance(x, (tuple, list)):
        for y in x:
            yield from _tensors(y)


def for_view(fast, renderer):
    """The warp backend `fast` for another view of its scene (`renderer`): the same globe's,
    air's and surface's arrays and the same kernels; its own tables, gates, patch and fill."""
    wp = fast.wp
    own = copy.copy(fast)
    own.renderer = renderer
    own._keep = list(fast._keep)
    own.clouds = fast.k.Clouds()  # (its shell follows the view's patch)
    for name in fast.clouds._cls.vars:
        setattr(own.clouds, name, getattr(fast.clouds, name))
    own._tables, own._air_cache, own._glow_cache = {}, {}, {}
    own._flags = {kind: torch.zeros_like(t) for kind, t in fast._flags.items()}
    own._moon = {kind: torch.zeros_like(t) for kind, t in fast._moon.items()}
    own._moon_wp = {kind: wp.from_torch(t) for kind, t in own._moon.items()}
    own._patch_of, own._patch_keep = None, []
    own.patch = own._no_patch()
    own._views, own._fill, own.lattice, own._sub_buf = 0, None, None, None
    return own
