import gc
import os
import timeit
import numpy as np

LABEL = os.path.basename(os.getcwd())

def measure_best(stmt, setup_globals, repeats=7, target_time=0.04):
    timer = timeit.Timer(stmt, globals=setup_globals)
    timer.timeit(number=50)

    single = timer.timeit(number=10) / 10
    number = max(10, int(target_time / max(single, 1e-9)))

    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        raw_times = timer.repeat(repeat=repeats, number=number)
    finally:
        if gc_was_enabled:
            gc.enable()

    return min(raw_times) / number

# Sanity & C-contiguity parity checks
for dt in (np.uint8, np.int16, np.int32, np.float32, np.float64, np.complex128):
    a = np.array([1, 2, 3], dtype=dt)
    b = np.array([4, 5, 6], dtype=dt)
    res = np.dstack((a, b))
    assert res.shape == (1, 3, 2) and res.dtype == dt and res.flags.c_contiguous
    assert np.array_equal(res, np.array([[[1, 4], [2, 5], [3, 6]]], dtype=dt))

# Check N=0, reversed [::-1], 0-D fallback, and 2-D fallback
assert np.dstack((np.empty(0), np.empty(0))).shape == (1, 0, 2)
assert np.dstack((np.array(1), np.array(2))).shape == (1, 1, 2)
assert np.dstack((np.ones((2, 3)), np.ones((2, 3)))).shape == (2, 3, 2)

print(f"\n=== Quick Benchmark: np.dstack [{LABEL}] (NumPy {np.__version__}) ===\n")
print(f"{'Case':<34} | {'Time (µs)':>10}")
print("-" * 49)

for n in [1, 10, 100, 1_000, 10_000, 50_000]:
    x = np.arange(n, dtype=np.float64)
    y = np.arange(n, dtype=np.float64)
    t = measure_best("np.dstack((x, y))", {"np": np, "x": x, "y": y})
    print(f"{f'2-arr float64 (N={n:,})':<34} | {t * 1e6:10.3f}")

N = 1_000
x64 = np.arange(N, dtype=np.float64)
y64 = np.arange(N, dtype=np.float64)
z64 = np.arange(N, dtype=np.float64)
wide_64 = tuple(np.arange(100, dtype=np.float64) for _ in range(64))

extras = [
    ("3-arr float64 (N=1,000)", (x64, y64, z64)),
    ("wide K=64 (N=100)", wide_64),
    ("2-arr float32 [4B] (N=1,000)", (x64.astype(np.float32), y64.astype(np.float32))),
    ("2-arr sliced [::2] (N=1,000)", (x64[::2], y64[::2])),
    ("mixed dtype fallback (N=1,000)", (x64, np.arange(N, dtype=np.int32))),
    ("2D input fallback (N=1,000)", (np.ones((2, N)), np.ones((2, N)))),
]

for name, tup in extras:
    t = measure_best("np.dstack(tup)", {"np": np, "tup": tup})
    print(f"{name:<34} | {t * 1e6:10.3f}")
