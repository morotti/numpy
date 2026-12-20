```commandline
python ..\numpy\perfdebugging\bench_dstack.py                                                                                                                                                       
=== Quick Benchmark: np.dstack [numpy-orig] (NumPy 2.7.0.dev0) ===                                                                                                                                                                                        
Case                               |  Time (µs)                                                                              
-------------------------------------------------                                                                            
2-arr float64 (N=1)                |      1.394
2-arr float64 (N=10)               |      1.403
2-arr float64 (N=100)              |      1.504
2-arr float64 (N=1,000)            |      1.976
2-arr float64 (N=10,000)           |      5.475
2-arr float64 (N=50,000)           |     33.175
3-arr float64 (N=1,000)            |      2.565
wide K=64 (N=100)                  |     21.315
2-arr float32 [4B] (N=1,000)       |      1.948
2-arr sliced [::2] (N=1,000)       |      1.708
mixed dtype fallback (N=1,000)     |      2.010
2D input fallback (N=1,000)        |      2.492
```


```commandline
 python ..\numpy\perfdebugging\bench_dstack.py                                                                                                                                                           
=== Quick Benchmark: np.dstack [numpy] (NumPy 2.7.0.dev0) ===                                                                                                                                                                                             
Case                               |  Time (µs)                                                                              
-------------------------------------------------                                                                            
2-arr float64 (N=1)                |      0.417
2-arr float64 (N=10)               |      0.423
2-arr float64 (N=100)              |      0.518
2-arr float64 (N=1,000)            |      0.925
2-arr float64 (N=10,000)           |      4.484
2-arr float64 (N=50,000)           |     31.810
3-arr float64 (N=1,000)            |      1.787
wide K=64 (N=100)                  |      3.777
2-arr float32 [4B] (N=1,000)       |      0.789
2-arr sliced [::2] (N=1,000)       |      0.897
mixed dtype fallback (N=1,000)     |      2.057
2D input fallback (N=1,000)        |      2.534
```
