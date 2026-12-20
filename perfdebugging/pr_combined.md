ENH: Add C fast-paths for np.column_stack, np.vstack, and np.stack on 1-D arrays

## Issue
`np.column_stack`, `np.vstack`, and `np.stack` incur a ~1.3–2.2 us Python overhead floor on small-to-medium 1-D arrays (and 15–155 us on wide sequences of 1-D arrays), slowing down coordinate packing, mini-batch collation, and feature stacking in tight loops.
Closes #10321.

## Explanation
Currently, these helpers promote each 1-D input in Python (`array(..., ndmin=2).T`, `atleast_2d(*tup)`, or dynamic slice tuples `(slice(None),) * axis + (newaxis,)`) to allocate intermediate 2-D views before delegating to `np.concatenate`. For homogeneous sequences of exact 1-D `ndarray`s, intermediate view allocation and `concatenate` dispatch dominate runtime across small-to-medium arrays and wide tuples. Using `np.vstack(...).T` as a column-stacking workaround is also non-viable because it produces an F-contiguous layout, forcing downstream C consumers to re-copy the buffer.

## Fix
Added `_fast_column_stack` and `_fast_vstack` in `numpy/_core/src/multiarray/multiarraymodule.c`, invoked inside `np.column_stack`, `np.vstack` (when `dtype is None`), and `np.stack` (when `out is None and dtype is None` for `axis=0` or `axis in (1, -1)`):
* **Fast-path triggers:** Non-empty `tuple` or `list` of exact 1-D `ndarray`s (`PyArray_CheckExact`, `ndim == 1`) with identical length, identical `PyArray_Descr*` pointer, native byte order, no object references (`!PyDataType_REFCHK`), and scalar numeric, boolean, or datetime/timedelta dtypes.
* **Memory layout & copy:** Allocates a C-contiguous `(nrows, ncols)` array matching standard output layout 1:1. `_fast_vstack` copies contiguous rows via `memcpy`; `_fast_column_stack` uses single-pass 2-column interleaving for contiguous 4B/8B types; both use typed register-move loops for strided/reversed 1-D views.
* **Fallbacks & NEP 18:** Invoked after `@array_function_dispatch` (preserving subclass/duck-array overrides) and returns `NotImplemented` for empty sequences, >1-D inputs, subclasses, mixed dtypes, non-native byte order, or explicit `out=`/`dtype=` arguments.

## Benchmark

### 1. Isolated Microbenchmarks (`float64`, `t.best`)

| Function & Shape                 |  main (us) |    PR (us) | Speedup |
|:---------------------------------|-----------:|-----------:|--------:|
| `column_stack((x, y))` (N=1)     |      1.273 |      0.251 |   5.07x |
| `column_stack((x, y))` (N=100)   |      1.402 |      0.341 |   4.11x |
| `column_stack((x, y))` (N=1,000) |      1.891 |      0.739 |   2.56x |
| `column_stack((x, y))` (N=5M)    |  12,456.00 |  10,066.00 |   1.24x |
| `column_stack` 3-col (N=10)      |      1.575 |      0.269 |   5.86x |
| `column_stack` wide K=500 (N=100)|    155.010 |     20.964 |   7.39x |
| `vstack((x, y))` (N=1)           |      1.409 |      0.290 |   4.86x |
| `vstack((x, y))` (N=1,000)       |      1.771 |      0.600 |   2.95x |
| `vstack` wide K=500 (N=100)      |    128.455 |      7.567 |  16.98x |
| `stack((x, y), axis=-1)` (N=1)   |      1.559 |      0.312 |   5.00x |
| `stack((x, y), axis=0)` (N=1k)   |      1.917 |      0.599 |   3.20x |
| `stack` wide K=500 (N=100, ax=0) |    114.990 |      7.478 |  15.38x |

### 2. Dtypes, Strides & Fallback Checks (`N = 1,000`)

| Case                              |  main (us) |    PR (us) | Speedup |
|:----------------------------------|-----------:|-----------:|--------:|
| `column_stack` int32 [4B]         |      1.836 |      0.591 |   3.11x |
| `column_stack` sliced `[::2]`     |      1.947 |      1.100 |   1.77x |
| `column_stack` mixed dtype fallbk |      1.915 |      1.937 |   0.99x |
| `vstack` uint8 [1B]               |      1.524 |      0.341 |   4.47x |
| `vstack` sliced `[::2]`           |      1.965 |      1.137 |   1.73x |
| `vstack` `dtype=float32` fallbk   |      2.054 |      2.124 |   0.97x |
| `stack` `out=` kwarg fallbk       |      2.030 |      1.940 |   1.05x |

### 3. Downstream Ecosystem Impact (Pandas, SciPy & scikit-learn)

| Workload                                               |  main (us) |    PR (us) | Improvement |
|:-------------------------------------------------------|-----------:|-----------:|------------:|
| `pandas` Series 128 windows -> `stack(..., axis=0)`    |     29.101 |      1.562 |      -94.6% |
| `pandas` 64 GroupBy trajectories -> `stack(..., ax=0)` |     15.309 |      1.020 |      -93.3% |
| `pd.DataFrame(np.vstack(64 windows))`                  |     23.750 |      7.150 |      -69.9% |
| `sklearn.StandardScaler.transform` (64x32 `stack`)     |     59.154 |     43.105 |      -27.1% |
| `scipy.spatial.distance.pdist` (3x256 `vstack`)        |      9.786 |      7.962 |      -18.6% |
| `scipy.signal.sosfilt` (64x256 `stack`)                |     96.402 |     79.377 |      -17.7% |
| `scipy.linalg.svd` (3x100 `vstack`)                    |     10.435 |      8.707 |      -16.5% |
| `scipy.spatial.cKDTree` 3D query (N=10 `stack`)        |     10.263 |      8.568 |      -16.5% |
| `scipy.spatial.cKDTree` 2D query (N=10 `column_stack`) |      9.627 |      8.473 |      -12.0% |
| `scipy.linalg.solve` (3x3 `vstack`)                    |     14.811 |     13.333 |      -10.0% |
| `scipy.interpolate.RegularGridInterp` (N=50)           |     16.722 |     15.583 |       -6.8% |
| `sklearn.metrics.paired_distances` (N=50)              |     67.976 |     63.651 |       -6.4% |
