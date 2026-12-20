import gc
import math
import os
import timeit
import numpy as np

LABEL = os.path.basename(os.getcwd())

SIZES = [0] + [
    m * (10**exp)
    for exp in range(6)
    for m in (1, 2, 5)
    if m * (10**exp) <= 200_000
]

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

# Sanity & C-contiguity parity checks across dtypes and edge cases
for dt in (np.uint8, np.int16, np.int32, np.float32, np.float64, np.complex128):
    a = np.array([1, 2, 3], dtype=dt)
    b = np.array([4, 5, 6], dtype=dt)
    res = np.column_stack((a, b))
    assert res.shape == (3, 2) and res.dtype == dt and res.flags.c_contiguous

# Check N=0, reversed [::-1], list input, and byte-swapped endianness
assert np.column_stack((np.empty(0), np.empty(0))).shape == (0, 2)
assert np.array_equal(np.column_stack((np.arange(5)[::-1], np.arange(5))), np.vstack((np.arange(5)[::-1], np.arange(5))).T)
assert np.array_equal(np.column_stack([np.arange(4), np.arange(4)]), np.column_stack((np.arange(4), np.arange(4))))
be = np.array([1.0, 2.0], dtype=">f8")
assert np.array_equal(np.column_stack((be, be)), np.array([[1.0, 1.0], [2.0, 2.0]]))

print(f"\n=== Benchmark: [{LABEL}] (NumPy {np.__version__}) ===\n")

# 1. 2-Column float64 sweep
times_2col = []
for n in SIZES:
    x = np.arange(n, dtype=np.float64)
    y = np.arange(n, dtype=np.float64)
    t = measure_best("np.column_stack((x, y))", {"np": np, "x": x, "y": y})
    times_2col.append(t * 1e6)

print("2-Column float64: np.column_stack((x, y)) [Log-Scale ASCII Chart]")
print(f"{'Size':>8} | {'Time (µs)':>10} | Log10 Scale (0.05 µs to 500 µs)")
print("-" * 74)
min_log, max_log, width = math.log10(0.05), math.log10(500.0), 42
for n, t_us in zip(SIZES, times_2col):
    pos = int((math.log10(max(t_us, 0.05)) - min_log) / (max_log - min_log) * width)
    pos = max(1, min(width, pos))
    print(f"{n:8,d} | {t_us:10.3f} | {'█' * pos}")

# 2. Multi-Column, Dtypes, Strides & Fallbacks
print(f"\nDtypes, Multi-Column & Edge Cases [{LABEL}]")
print(f"{'Case':<34} | {'Time (µs)':>10}")
print("-" * 49)

for n in [10, 1_000, 50_000]:
    x = np.arange(n, dtype=np.float64)
    y = np.arange(n, dtype=np.float64)
    z = np.arange(n, dtype=np.float64)
    t = measure_best("np.column_stack((x, y, z))", {"np": np, "x": x, "y": y, "z": z})
    print(f"{f'3-col float64 (N={n:,})':<34} | {t * 1e6:10.3f}")

N = 1_000
cases = [
    ("2-col uint8  [1B] (N=1,000)", (np.arange(N, dtype=np.uint8), np.arange(N, dtype=np.uint8))),
    ("2-col int16  [2B] (N=1,000)", (np.arange(N, dtype=np.int16), np.arange(N, dtype=np.int16))),
    ("2-col int32  [4B] (N=1,000)", (np.arange(N, dtype=np.int32), np.arange(N, dtype=np.int32))),
    ("2-col float32[4B] (N=1,000)", (np.arange(N, dtype=np.float32), np.arange(N, dtype=np.float32))),
    ("2-col cplx128[16B](N=1,000)", (np.arange(N, dtype=np.complex128), np.arange(N, dtype=np.complex128))),
    ("2-col list [x, y] (N=1,000)", [np.arange(N, dtype=np.float64), np.arange(N, dtype=np.float64)]),
    ("2-col sliced [::2](N=1,000)", (np.arange(N * 2, dtype=np.float64)[::2], np.arange(N * 2, dtype=np.float64)[::2])),
    ("2-col reverse[::-1](N=1,000)", (np.arange(N, dtype=np.float64)[::-1], np.arange(N, dtype=np.float64)[::-1])),
    ("mixed dtype fallback (N=1,000)", (np.arange(N, dtype=np.float64), np.arange(N, dtype=np.int32))),
    ("2D block fallback (N=1,000)", (np.ones((N, 2)), np.ones((N, 2)))),
]

for name, tup in cases:
    t = measure_best("np.column_stack(tup)", {"np": np, "tup": tup})
    print(f"{name:<34} | {t * 1e6:10.3f}")
