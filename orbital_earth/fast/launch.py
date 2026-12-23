"""Warp launches at a quarter of their cost on the CPU: a frame of the reuse has twenty of them, and
the CPU's time to launch it is what sets its rate where the GPU's is short."""

import weakref

import warp as wp


class Launcher:
    """wp.launch for kernels launched again and again: the first launch of each one is recorded
    (Warp's record_cmd) and the next ones change in it only the arguments that are others. What
    wp.launch checks and packs for every argument in every call, it does for those alone. The
    arguments are not kept alive (a frame's buffers go back when it ends)."""

    def __init__(self):
        self.kept = {}

    def __call__(self, kernel, dim, inputs, device=None, stream=None):
        if not dim:
            return
        kept = self.kept.get(kernel)
        if kept is None:
            launch = wp.launch(kernel, dim=dim, inputs=inputs, device=device, stream=stream,
                               record_cmd=True)  # fmt: skip
            launch.fwd_args = None  # (only Warp's captures ask for them)
            self.kept[kernel] = [launch, dim, [_note(v) for v in inputs]]
        else:
            launch, before, notes = kept
            if len(inputs) != len(notes):
                raise ValueError(f"{kernel.key}: {len(inputs)} arguments, not {len(notes)}")
            if dim != before:
                launch.set_dim(dim)
                kept[1] = dim
            for i, v in enumerate(inputs):
                note = notes[i]
                if (v is not None and note() is v) if type(note) is weakref.ref else note == v:
                    continue
                launch.set_param_at_index(i, v)
                notes[i] = _note(v)
        launch.launch(stream)


def _note(value):
    """What tells an argument from the next call's: a number itself; an array or a struct by its
    identity (a struct changed in place is read as it is at each launch, as wp.launch does);
    anything else (a vector, a matrix) is packed every time."""
    if type(value) in (int, float) and value != 0:  # (0.0 == -0.0)
        return value
    if isinstance(value, wp.array) or hasattr(value, "_ctype"):
        return weakref.ref(value)
    return _OTHER


class _Never:
    __hash__ = None

    def __eq__(self, other):
        return False


_OTHER = _Never()
