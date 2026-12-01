"""ONNX Runtime session settings shared by the embedder and the reranker."""
from __future__ import annotations

import os

_SYS_CPU = "/sys/devices/system/cpu"


def physical_cores(allowed, sys_cpu: str = _SYS_CPU) -> int:
    """Physical cores among the logical CPUs `allowed`: SMT siblings share a
    core, and a second thread on a sibling slows the matmuls down (measured
    on a 16-core / 32-thread desktop: 1.6 s per pool at 16 threads, 4.0 s at
    32). Falls back to the logical count when sysfs topology is unreadable."""
    cores = set()
    for cpu in allowed:
        for name in ("core_cpus_list", "thread_siblings_list"):
            try:
                with open(f"{sys_cpu}/cpu{cpu}/topology/{name}") as f:
                    cores.add(f.read().strip())
                break
            except OSError:
                continue
        else:
            return max(1, len(allowed))
    return max(1, len(cores))


def intra_op_threads() -> int | None:
    """Thread count for ONNX Runtime, or None to keep its default.

    The default (one thread per physical core, each pinned) is right where
    the process may use the whole machine, which is every Windows and macOS
    host. On Linux the process may be confined to some CPUs (an LXC
    container, a cpuset, taskset): there the default sizes for the host and
    its pinning fails (`pthread_setaffinity_np ... Invalid argument`, seen
    on CT128). So on Linux the count is set explicitly, to the physical
    cores among the CPUs this process may run on, which also turns the
    pinning off."""
    if not hasattr(os, "sched_getaffinity"):
        return None
    return physical_cores(sorted(os.sched_getaffinity(0)))


def session_options(ort):
    opts = ort.SessionOptions()
    threads = intra_op_threads()
    if threads is not None:
        opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return opts
