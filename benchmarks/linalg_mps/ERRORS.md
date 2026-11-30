# Errors

Things that broke when running bench_solve.py (torch 2.15.0, M3 Pro + M2 Max + Ryzen 5 5500U on WSL2)

only cpu float32, cpu float64 and mps float32 actually run

cpu float16 / bfloat16:
```
NotImplementedError: "lu_cpu" not implemented for 'Half'
NotImplementedError: "lu_cpu" not implemented for 'BFloat16'
```

mps float16 / bfloat16:
```
RuntimeError: linalg.lu_factor(): MPS supports float32 and complex64 inputs, got Half
RuntimeError: linalg.lu_factor(): MPS supports float32 and complex64 inputs, got BFloat16
```

mps float64 (breaks on .to("mps"), before the solve even runs):
```
TypeError: Cannot convert a MPS Tensor to float64 dtype as the MPS framework doesn't support float64. Please use float32 instead.
```

other stuff we noticed:
- solve_triangular, qr, svd, inv, cholesky all fail in float16 on mps too, each with a different error msg
- svd on mps falls back to cpu for anything bigger than ~90x90 and only warns the first time
- matmul works in float16/bfloat16 on both, so our own solver has to use that
- mps float32 solve is slower than cpu until somewhere between n=1024 and n=2048 on the M3 Pro (~30x slower at n=64, 0.57ms vs 0.017ms), probably gpu launch overhead
- our bug: cpu float64 fwd_err is always 0 bc x_ref uses the same solve (fixed)
