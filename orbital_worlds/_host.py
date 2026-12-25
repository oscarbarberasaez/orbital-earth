"""What a process asks of its operating system."""

import sys


def ask_full_speed():
    """Ask Windows not to slow this process down: without a window in the foreground (a server,
    an engine started from a console) it takes the process for background work and may run it on
    a hybrid CPU's efficiency cores. The documented request ("HighQoS": SetProcessInformation
    with ProcessPowerThrottling's execution speed off), for this process alone; no priority nor
    affinity changes. Whether it was granted; elsewhere nothing, False."""
    if sys.platform != "win32":
        return False
    import ctypes

    class State(ctypes.Structure):  # PROCESS_POWER_THROTTLING_STATE
        _fields_ = [("version", ctypes.c_ulong), ("control", ctypes.c_ulong),
                    ("state", ctypes.c_ulong)]  # fmt: skip

    try:
        kernel32 = ctypes.WinDLL("kernel32")
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        state = State(1, 1, 0)  # execution speed: controlled, not throttled
        return bool(kernel32.SetProcessInformation(
            ctypes.c_void_p(kernel32.GetCurrentProcess()), 4, ctypes.byref(state),
            ctypes.sizeof(state)))  # fmt: skip
    except (OSError, AttributeError):  # (a Windows without it)
        return False
