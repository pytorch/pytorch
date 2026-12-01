# Summary of our findings here:

We tested how well pytorch solves Ax = b on Macs. We wanted to know two things: how much accurarcy you lose when you use less precise numbers, and whether the Mac's GPU is acutally faster than its CPU.

The result: 


## Propsal for Canvas

**Packages used:** We're mainly using PyTorch, especially torch.linalg on both the CPU and the Mac GPU (MPS). We're timing everything with torch.utils.benchmark.Timer, which syncs the GPU before reading the clock, so MPS times don't come out too fast. For comparison we're also using NumPy/SciPy, Julia's LinearAlgebra library, and our own hand-written QR, solve and SVD code. We're using Matplotlib for the plots and Jupyter for the notebook.

**Target audience:** Our audience is people who use PyTorch for linear algebra on Apple Silicon Macs and want to know if the GPU is actually worth it. That includes ML and scientific computing people, plus the PyTorch developers who work on the MPS backend. It could also help other students in numerical methods classes see how precision and conditioning matter in a real library.

**Dissemination and sharing:** We're putting everything in a public GitHub repo with our notebook, benchmark scripts, plots and a README that sums up what we found. We'll share it on the PyTorch Forums (their Discourse). If we find something odd, like an MPS op that's slower or less accurate than it should be, we'll file an issue on the PyTorch GitHub with a reproduction script and our plots.

**Contribution and value:** We're comparing speed and accuracy when solving Ax = b across precisions, condition numbers and matrix sizes, on CPU vs. GPU. torch.linalg only runs in float32 and float64 on the CPU and float32 only on MPS. So our bfloat16 and float16 results come from our own matmul-based solver. We're also comparing PyTorch to NumPy, Julia and our own code, and finding the matrix size where the GPU starts winning. If we have time, we'll try mixed-precision iterative refinement. Some MPS behavior isn't clearly documented: its linear algebra kernels only take float32, and large SVDs quietly fall back to the CPU with just a one-time warning. We think laying this out clearly will help Mac users pick the right precision and device, and it could turn up real issues to report upstream.

**Preferred presentation date:** Dec 4.

## Idea

**Precision.** computers round every number they store . The more bits a format uses the less it will round:

| Format | About how many digits it keeps |
|--------|--------|
| float64 | 16 |
| float32 | 7 |
| float16 | 3 |
| bfloat16 | 2 |

**Condition number** The change in input for some matrices, even if it is just a small change will result in a large change to the answer. The condition number measures how finicky this change is. The larger the condition number the larger the difference will be in the answer. This comes from the matrix itself not the computer.

**How to measure this error** There are two ways that this could be measured:
- Backward error: Plugs the answer into Ax - b, and asks "how close do you get to b?"
- Forward error: Asks "how close is your answer to the real answer?"

What we used was the rule that foward error roughly equals condition number times rounding error.

PyTorch's solver (LU with pivoting) always keeps the backward error tiny, so how far off your answer is depends on how touchy the matrix is and how precise the numbers are.

## What we did

**Test Matrices**: bench_solve.py builds each matrix as $A = U * diag(s) * V^T$. U and V are random rotations from a QR of a random matrix. s goes from 1 down to 1/κ on a log scale, such that the condition number is exactly κ. Then the true answer `x_true` is selected first and then b = A @ x_true is set, such that the real answer is always known and foward error can be measured.

**What varied between runs:**
- Matrix size: 64, 128, 256, 512, 1024, 2048, 4096
- Condition Number: 10, 1,000, 100,000, 10,000,000
- Precision: float16, bfloat16, float32, float64
- Device: CPU, and the Mac GPU (MPS) when there is one
- Solver: PyTorch's `torch.linalg.solve`, and our own hand written solver for float 16, bfloat16, and float 32 up to size 1024.
- Random seed: 5 random seeds were generator for each matrix size such that one matrix doesn't decide the result

**Tracking Time:** We used PyTorchs `torch.utils.benchmark.Timer`, which repeats the solve for at least .2 seconds, reports the median, and waits for the GPU to finish before stopping the clock. Only the first seed time is tracked as the time does not depend on which random matrix it is.

**Computers we ran on:** Two Apple M3 Pros, and an Apple M2 Max.

## How to run it

## Result

## Is the GPU faster?

## Accuracy of the GPU

## Speed vs. accuracy

## Still to come (Optional and more for fun as this does not add to the community)

- float 16 and bloat16 results from our own solver 
- PuTorch vs NumPy, Julia and our class code
- Mixed-precision iterative refinement

## What Pytorch can't do

## Limitations

## Files
