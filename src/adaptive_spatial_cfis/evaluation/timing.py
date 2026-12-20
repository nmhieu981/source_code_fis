from contextlib import contextmanager
from time import perf_counter
import tracemalloc


@contextmanager
def measure_stage(rows,stage,*,io_included):
    """Actual elapsed wall time and traced allocations; not system peak RAM."""
    if tracemalloc.is_tracing():
        raise RuntimeError("nested memory measurements are not supported")
    tracemalloc.start()
    start = perf_counter()
    try:
        yield
    finally:
        elapsed = perf_counter()-start
        _,peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rows.append({"stage":stage,"wall_seconds":elapsed,"peak_traced_bytes":peak,
                     "io_included":io_included,"memory_scope":"tracemalloc, not total process RAM"})
