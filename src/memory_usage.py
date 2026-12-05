"""
Memory usage of the current process and of the swap, with the standard library only.

Branches keeps every explored branch in memory, so a long search can exhaust the RAM. On macOS the system then
compresses memory and swaps to disk, which slows the search down considerably; on Linux the process is usually killed
by the out-of-memory killer. Printing these figures during the search makes both situations visible.

- macOS : the memory of the process is its physical footprint (the figure shown by Activity Monitor), which, unlike
          the resident set size, also counts the memory the system has compressed. The swap used is read from the
          vm.swapusage system control.
- Linux : the memory of the process is its resident set size, read from /proc/self/statm, and the swap used is read
          from /proc/meminfo.
Elsewhere, or if a figure cannot be read, it is reported as unavailable: reading memory never interrupts the search.

The swap used is a system-wide figure, and the system may keep swap in use well after a memory shortage is over: the
telling sign that a search has started swapping is the swap used growing while it runs.
"""

import os
import sys
import ctypes
import ctypes.util
from functools import lru_cache

GB = 1024 ** 3


@lru_cache(maxsize=None)
def _library(name):
    """Load a system library once."""
    return ctypes.CDLL(ctypes.util.find_library(name) or '/usr/lib/lib%s.dylib' % name)


def _darwin_footprint():
    """Physical footprint of the current process in bytes, via proc_pid_rusage (macOS)."""
    libproc = _library('proc')
    buffer = (ctypes.c_uint64 * 64)()     # Large enough for struct rusage_info_v2 (16 bytes of uuid + 18 uint64).
    RUSAGE_INFO_V2 = 2
    if libproc.proc_pid_rusage(os.getpid(), RUSAGE_INFO_V2, ctypes.byref(buffer)) != 0:
        return None

    # Layout of rusage_info_v2: ri_uuid (2 uint64), ri_user_time, ri_system_time, ri_pkg_idle_wkups,
    # ri_interrupt_wkups, ri_pageins, ri_wired_size, ri_resident_size, ri_phys_footprint, ...
    return int(buffer[2 + 7])


def _darwin_swap_used():
    """Swap used in bytes, via the vm.swapusage system control (macOS)."""
    libc = _library('c')
    xsw_usage = (ctypes.c_uint64 * 4)()   # struct xsw_usage: xsu_total, xsu_avail, xsu_used, then pagesize and flags.
    size = ctypes.c_size_t(ctypes.sizeof(xsw_usage))
    if libc.sysctlbyname(b'vm.swapusage', ctypes.byref(xsw_usage), ctypes.byref(size), None, ctypes.c_size_t(0)) != 0:
        return None

    return int(xsw_usage[2])


def _linux_rss():
    """Resident set size of the current process in bytes, via /proc/self/statm (Linux)."""
    with open('/proc/self/statm') as f:
        resident_pages = int(f.read().split()[1])

    return resident_pages * os.sysconf('SC_PAGE_SIZE')


def _linux_swap_used():
    """Swap used in bytes, via /proc/meminfo (Linux)."""
    values = {}
    with open('/proc/meminfo') as f:
        for line in f:
            key, value = line.split(':', 1)
            values[key] = int(value.split()[0]) * 1024   # Values are in kB.

    return values['SwapTotal'] - values['SwapFree']


def process_memory():
    """
    Description
    -----------------------
    Memory used by the current process.

    Returns
    -----------------------
    Int, the number of bytes, or None if it cannot be read on this platform.
    """

    try:
        if sys.platform == 'darwin':
            return _darwin_footprint()

        if sys.platform.startswith('linux'):
            return _linux_rss()

    except Exception:
        pass

    return None


def swap_used():
    """
    Description
    -----------------------
    Swap used by the whole system.

    Returns
    -----------------------
    Int, the number of bytes, or None if it cannot be read on this platform.
    """

    try:
        if sys.platform == 'darwin':
            return _darwin_swap_used()

        if sys.platform.startswith('linux'):
            return _linux_swap_used()

    except Exception:
        pass

    return None


def memory_report():
    """
    Description
    -----------------------
    One-line report of the memory used by the current process and of the swap used by the system.

    Returns
    -----------------------
    String, for example 'Memory: 1.23 GB | Swap used: 0.00 GB'.
    """

    return 'Memory: %s | Swap used: %s' % (format_bytes(process_memory()), format_bytes(swap_used()))


def memory_summary():
    """
    Description
    -----------------------
    Short report of the memory used by the current process and of the swap used by the system, for summaries.

    Returns
    -----------------------
    String, for example '1.23 GB (swap used: 0.00 GB)'.
    """

    return '%s (swap used: %s)' % (format_bytes(process_memory()), format_bytes(swap_used()))


def format_bytes(n_bytes):
    """
    Description
    -----------------------
    Format a number of bytes in GB.

    Parameters
    -----------------------
    n_bytes : Int or None.

    Returns
    -----------------------
    String, for example '1.23 GB', or 'n/a' if n_bytes is None.
    """

    return 'n/a' if n_bytes is None else '%.2f GB' % (n_bytes / GB)
