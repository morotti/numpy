import gc
import os
import timeit
import numpy as np

LABEL = os.path.basename(os.getcwd())

def measure_best(stmt, setup_globals, repeats=7, target_time=0.05):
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

print(f"\n=== Downstream Ecosystem Benchmark (np.stack): [{LABEL}] (NumPy {np.__version__}) ===\n")
print(f"{'Library & Workload':<52} | {'Time (µs)':>10}")
print("-" * 67)

rng = np.random.default_rng(42)

# 1. SciPy workloads
try:
    from scipy.spatial import cKDTree
    from scipy.interpolate import RegularGridInterpolator
    from scipy.signal import sosfilt, butter

    # 1a. 3D cKDTree query using modern np.stack((x, y, z), axis=-1)
    tree3d = cKDTree(rng.uniform(0, 1, (5_000, 3)))
    for n in (10, 100):
        qx, qy, qz = rng.uniform(0, 1, n), rng.uniform(0, 1, n), rng.uniform(0, 1, n)
        t = measure_best(
            "tree.query(np.stack((qx, qy, qz), axis=-1), k=1)",
            {"np": np, "tree": tree3d, "qx": qx, "qy": qy, "qz": qz},
        )
        print(f"{f'scipy.spatial.cKDTree 3D query (N={n})':<52} | {t * 1e6:10.3f}")

    # 1b. 2D RegularGridInterpolator using np.stack((x, y), axis=-1)
    gx = np.linspace(0, 1, 100)
    gy = np.linspace(0, 1, 100)
    interp = RegularGridInterpolator((gx, gy), np.sin(gx[:, None]) * np.cos(gy[None, :]))
    qx, qy = rng.uniform(0, 1, 50), rng.uniform(0, 1, 50)
    t = measure_best(
        "interp(np.stack((qx, qy), axis=-1))",
        {"np": np, "interp": interp, "qx": qx, "qy": qy},
    )
    print(f"{'scipy.interpolate.RegularGridInterp (N=50)':<52} | {t * 1e6:10.3f}")

    # 1c. Multi-channel signal filtering: stacking 64 1-D sensor channels
    sos = butter(4, 0.2, output="sos")
    channels = [rng.normal(size=256) for _ in range(64)]
    t = measure_best(
        "sosfilt(sos, np.stack(channels, axis=0), axis=-1)",
        {"np": np, "sosfilt": sosfilt, "sos": sos, "channels": channels},
    )
    print(f"{'scipy.signal.sosfilt (64 channels x 256)':<52} | {t * 1e6:10.3f}")

except ImportError:
    print("SciPy not installed (skipping SciPy cases)")

# 2. scikit-learn workloads
try:
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics.pairwise import cosine_similarity

    # 2a. Batching 64 1-D feature vectors (D=32) for StandardScaler.transform
    scaler = StandardScaler().fit(rng.normal(size=(200, 32)))
    batch64 = [rng.normal(size=32) for _ in range(64)]
    t = measure_best(
        "scaler.transform(np.stack(batch, axis=0))",
        {"np": np, "scaler": scaler, "batch": batch64},
    )
    print(f"{'sklearn.StandardScaler.transform (64x32 batch)':<52} | {t * 1e6:10.3f}")

    # 2b. Batching 64 1-D embeddings (D=128) for cosine_similarity
    emb64 = [rng.normal(size=128) for _ in range(64)]
    t = measure_best(
        "cosine_similarity(np.stack(emb, axis=0))",
        {"np": np, "cosine_similarity": cosine_similarity, "emb": emb64},
    )
    print(f"{'sklearn.metrics.cosine_similarity (64x128 batch)':<52} | {t * 1e6:10.3f}")

except ImportError:
    print("scikit-learn not installed (skipping sklearn cases)")

# 3. Pandas workloads
try:
    import pandas as pd

    # 3a. Mixed-dtype DataFrame: 3 float64 columns via .to_numpy() -> np.stack(..., axis=-1)
    df = pd.DataFrame({
        "id": [f"row_{i}" for i in range(200)],
        "x": rng.normal(size=200),
        "y": rng.normal(size=200),
        "z": rng.normal(size=200),
    })
    t = measure_best(
        "np.stack((df['x'].to_numpy(), df['y'].to_numpy(), df['z'].to_numpy()), axis=-1)",
        {"np": np, "df": df},
    )
    print(f"{'pandas 3-col .to_numpy() -> stack(..., axis=-1)':<52} | {t * 1e6:10.3f}")

    # 3b. Wide feature extraction: 64 numeric columns -> np.stack(..., axis=1)
    cols_64 = [f"f{i}" for i in range(64)]
    df_wide = pd.DataFrame(rng.normal(size=(200, 64)), columns=cols_64)
    t = measure_best(
        "np.stack([df[c].to_numpy() for c in cols], axis=1)",
        {"np": np, "df": df_wide, "cols": cols_64},
    )
    print(f"{'pandas 64-col .to_numpy() -> stack(..., axis=1)':<52} | {t * 1e6:10.3f}")

    # 3c. Sliding time-series windows from Series -> np.stack(windows, axis=0)
    ts = pd.Series(rng.normal(size=5_000)).to_numpy()
    windows = [ts[i : i + 64] for i in range(0, 128 * 10, 10)]
    t = measure_best(
        "np.stack(windows, axis=0)",
        {"np": np, "windows": windows},
    )
    print(f"{'pandas Series 128 windows -> stack(..., axis=0)':<52} | {t * 1e6:10.3f}")

    # 3d. GroupBy fixed-length trajectories (64 groups x 50 steps) -> np.stack(..., axis=0)
    df_grp = pd.DataFrame({
        "group": np.repeat(np.arange(64), 50),
        "val": rng.normal(size=64 * 50),
    })
    groups = [g["val"].to_numpy() for _, g in df_grp.groupby("group", sort=False)]
    t = measure_best(
        "np.stack(groups, axis=0)",
        {"np": np, "groups": groups},
    )
    print(f"{'pandas 64 GroupBy trajectories -> stack(..., axis=0)':<52} | {t * 1e6:10.3f}")

except ImportError:
    print("Pandas not installed (skipping Pandas cases)")
