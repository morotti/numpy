python ..\benchmark\bench_stack.py          

```
=== Benchmark: [numpy-orig] (NumPy 2.7.0.dev0) ===

2-Array float64: np.stack((x, y), axis=-1) [Log-Scale ASCII Chart]
    Size |  Time (µs) | Log10 Scale (0.05 µs to 500 µs)
--------------------------------------------------------------------------
       0 |      1.546 | ███████████████
       1 |      1.559 | ███████████████
       2 |      1.564 | ███████████████
       5 |      1.570 | ███████████████
      10 |      1.575 | ███████████████
      20 |      1.588 | ███████████████
      50 |      1.605 | ███████████████
     100 |      1.688 | ████████████████
     200 |      1.735 | ████████████████
     500 |      1.881 | ████████████████
   1,000 |      2.180 | █████████████████
   2,000 |      2.659 | ██████████████████
   5,000 |      3.797 | ███████████████████
  10,000 |      5.699 | █████████████████████
  20,000 |      9.755 | ████████████████████████
  50,000 |     34.815 | █████████████████████████████
 100,000 |    238.995 | ██████████████████████████████████████
 200,000 |    435.706 | █████████████████████████████████████████

Axis=0, Wide Batches & Fallback Cases [numpy-orig]
Case                                 |  Time (µs)
---------------------------------------------------
axis=0 (x, y) (N=10)                 |      1.543
axis=0 (x, y) (N=1,000)              |      1.917
axis=-1 (x, y, z) (N=10)             |      1.813
axis=-1 (x, y, z) (N=1,000)          |      2.735
wide batch K=64 (N=100, axis=0)      |     15.663
wide batch K=500 (N=100, axis=0)     |    114.990
wide batch K=500 (N=100, axis=-1)    |    125.992
2-arr float32 (N=1,000, axis=-1)     |      2.135
2-arr sliced [::2] (N=1,000, axis=0) |      1.860
out= kwarg fallback (N=1,000)        |      2.030
dtype= kwarg fallback (N=1,000)      |      2.215
2D input fallback (N=1,000)          |      2.266

```

python ..\benchmark\bench_stack.py

```
=== Benchmark: [numpy] (NumPy 2.7.0.dev0) ===

2-Array float64: np.stack((x, y), axis=-1) [Log-Scale ASCII Chart]
    Size |  Time (µs) | Log10 Scale (0.05 µs to 500 µs)
--------------------------------------------------------------------------
       0 |      0.319 | ████████
       1 |      0.312 | ████████
       2 |      0.316 | ████████
       5 |      0.322 | ████████
      10 |      0.327 | ████████
      20 |      0.329 | ████████
      50 |      0.345 | ████████
     100 |      0.418 | █████████
     200 |      0.460 | ██████████
     500 |      0.589 | ███████████
   1,000 |      0.810 | ████████████
   2,000 |      1.304 | ██████████████
   5,000 |      2.420 | █████████████████
  10,000 |      4.329 | ████████████████████
  20,000 |      8.244 | ███████████████████████
  50,000 |     20.106 | ███████████████████████████
 100,000 |    211.173 | ██████████████████████████████████████
 200,000 |    390.221 | ████████████████████████████████████████

Axis=0, Wide Batches & Fallback Cases [numpy]
Case                                 |  Time (µs)
---------------------------------------------------
axis=0 (x, y) (N=10)                 |      0.307
axis=0 (x, y) (N=1,000)              |      0.599
axis=-1 (x, y, z) (N=10)             |      0.342
axis=-1 (x, y, z) (N=1,000)          |      1.657
wide batch K=64 (N=100, axis=0)      |      1.225
wide batch K=500 (N=100, axis=0)     |      7.478
wide batch K=500 (N=100, axis=-1)    |     21.007
2-arr float32 (N=1,000, axis=-1)     |      0.687
2-arr sliced [::2] (N=1,000, axis=0) |      0.643
out= kwarg fallback (N=1,000)        |      1.940
dtype= kwarg fallback (N=1,000)      |      2.191
2D input fallback (N=1,000)          |      2.294

```


```text
python ..\numpy\perfdebugging\test_ecosystem_stack.py

=== Downstream Ecosystem Benchmark (np.stack): [numpy-orig] (NumPy 2.7.0.dev0) ===

Library & Workload                                   |  Time (µs)
-------------------------------------------------------------------
scipy.spatial.cKDTree 3D query (N=10)                |     10.263
scipy.spatial.cKDTree 3D query (N=100)               |     35.755
scipy.interpolate.RegularGridInterp (N=50)           |     17.292
scipy.signal.sosfilt (64 channels x 256)             |     96.402
sklearn.StandardScaler.transform (64x32 batch)       |     59.154
sklearn.metrics.cosine_similarity (64x128 batch)     |    353.223
pandas 3-col .to_numpy() -> stack(..., axis=-1)      |     18.456
pandas 64-col .to_numpy() -> stack(..., axis=1)      |    368.692
pandas Series 128 windows -> stack(..., axis=0)      |     29.101
pandas 64 GroupBy trajectories -> stack(..., axis=0) |     15.309
```



```text
python ..\numpy\perfdebugging\test_ecosystem_stack.py

=== Downstream Ecosystem Benchmark (np.stack): [numpy] (NumPy 2.7.0.dev0) ===

Library & Workload                                   |  Time (µs)
-------------------------------------------------------------------
scipy.spatial.cKDTree 3D query (N=10)                |      8.568
scipy.spatial.cKDTree 3D query (N=100)               |     33.844
scipy.interpolate.RegularGridInterp (N=50)           |     16.128
scipy.signal.sosfilt (64 channels x 256)             |     79.377
sklearn.StandardScaler.transform (64x32 batch)       |     43.105
sklearn.metrics.cosine_similarity (64x128 batch)     |    334.324
pandas 3-col .to_numpy() -> stack(..., axis=-1)      |     16.805
pandas 64-col .to_numpy() -> stack(..., axis=1)      |    356.977
pandas Series 128 windows -> stack(..., axis=0)      |      1.562
pandas 64 GroupBy trajectories -> stack(..., axis=0) |      1.020
```
