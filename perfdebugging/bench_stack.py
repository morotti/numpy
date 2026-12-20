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

# Sanity & C-contiguity parity checks across axis=0, axis=1, and axis=-1
for dt in (np.uint8, np.int16, np.int32, np.float32, np.float64, np.complex128):
    a = np.array([1, 2, 3], dtype=dt)
    b = np.array([4, 5, 6], dtype=dt)

    r0 = np.stack((a, b), axis=0)
    assert r0.shape == (2, 3) and r0.dtype == dt and r0.flags.c_contiguous

    r1 = np.stack((a, b), axis=1)
    r_neg = np.stack((a, b), axis=-1)
    assert r1.shape == (3, 2) and r1.flags.c_contiguous
    assert np.array_equal(r1, r_neg)

print(f"\n=== Benchmark: [{LABEL}] (NumPy {np.__version__}) ===\n")

# 1. Sweep np.stack((x, y), axis=-1) across 1-2-5 log scale
times_axis_neg1 = []
for n in SIZES:
    x = np.arange(n, dtype=np.float64)
    y = np.arange(n, dtype=np.float64)
    t = measure_best("np.stack((x, y), axis=-1)", {"np": np, "x": x, "y": y})
    times_axis_neg1.append(t * 1e6)

print("2-Array float64: np.stack((x, y), axis=-1) [Log-Scale ASCII Chart]")
print(f"{'Size':>8} | {'Time (µs)':>10} | Log10 Scale (0.05 µs to 500 µs)")
print("-" * 74)
min_log, max_log, width = math.log10(0.05), math.log10(500.0), 42
for n, t_us in zip(SIZES, times_axis_neg1):
    pos = int((math.log10(max(t_us, 0.05)) - min_log) / (max_log - min_log) * width)
    pos = max(1, min(width, pos))
    print(f"{n:8,d} | {t_us:10.3f} | {'█' * pos}")

# 2. Axis=0, Wide Mini-Batches, Dtypes & Fallbacks
print(f"\nAxis=0, Wide Batches & Fallback Cases [{LABEL}]")
print(f"{'Case':<36} | {'Time (µs)':>10}")
print("-" * 51)

N = 1_000
x64 = np.arange(N, dtype=np.float64)
y64 = np.arange(N, dtype=np.float64)
z64 = np.arange(N, dtype=np.float64)
out_buf = np.empty((2, N), dtype=np.float64)

batch_64 = tuple(np.arange(100, dtype=np.float64) for _ in range(64))
batch_500 = tuple(np.arange(100, dtype=np.float64) for _ in range(500))

cases = [
    ("axis=0 (x, y) (N=10)", "np.stack((x, y), axis=0)", {"np": np, "x": x64[:10], "y": y64[:10]}),
    ("axis=0 (x, y) (N=1,000)", "np.stack((x, y), axis=0)", {"np": np, "x": x64, "y": y64}),
    ("axis=-1 (x, y, z) (N=10)", "np.stack((x, y, z), axis=-1)", {"np": np, "x": x64[:10], "y": y64[:10], "z": z64[:10]}),
    ("axis=-1 (x, y, z) (N=1,000)", "np.stack((x, y, z), axis=-1)", {"np": np, "x": x64, "y": y64, "z": z64}),
    ("wide batch K=64 (N=100, axis=0)", "np.stack(b, axis=0)", {"np": np, "b": batch_64}),
    ("wide batch K=500 (N=100, axis=0)", "np.stack(b, axis=0)", {"np": np, "b": batch_500}),
    ("wide batch K=500 (N=100, axis=-1)", "np.stack(b, axis=-1)", {"np": np, "b": batch_500}),
    ("2-arr float32 (N=1,000, axis=-1)", "np.stack((x, y), axis=-1)", {"np": np, "x": x64.astype(np.float32), "y": y64.astype(np.float32)}),
    ("2-arr sliced [::2] (N=1,000, axis=0)", "np.stack((x, y), axis=0)", {"np": np, "x": x64[::2], "y": y64[::2]}),
    ("out= kwarg fallback (N=1,000)", "np.stack((x, y), axis=0, out=out)", {"np": np, "x": x64, "y": y64, "out": out_buf}),
    ("dtype= kwarg fallback (N=1,000)", "np.stack((x, y), dtype=np.float32)", {"np": np, "x": x64, "y": y64}),
    ("2D input fallback (N=1,000)", "np.stack((x, y), axis=0)", {"np": np, "x": np.ones((2, N)), "y": np.ones((2, N))}),
]

for name, stmt, env in cases:
    t = measure_best(stmt, env)
    print(f"{name:<36} | {t * 1e6:10.3f}")
