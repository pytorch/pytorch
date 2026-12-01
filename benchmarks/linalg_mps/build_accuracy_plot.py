from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt

import torch

matplotlib.use("Agg")

#Saves picture to the folder
IMAGE_DIR = Path(__file__).parent / "linalg_accuracy_images"
IMAGE_DIR.mkdir(exist_ok=True)

n = 128 # size of the matrix
tries = 5 
condition_numbers = [1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15]

def build_matrix(n, condition_number):
    # Build A = U * diag(s) * V^T
    # U and V repsent random rotations
    # s goes from 1 down to 1/condition_number, so that the condition number of A is condition_number
    U, _ = torch.linalg.qr(torch.randn(n, n, dtype=torch.float64))
    V, _ = torch.linalg.qr(torch.randn(n, n, dtype=torch.float64))
    s = torch.logspace(0, -torch.log10(torch.tensor(condition_number)), n, dtype=torch.float64)
    A = (U * s) @ V.T

    # Build a random solution x_true and compute b = A @ x_true
    x_true = torch.randn(n, 1, dtype=torch.float64)
    b = A @ x_true
    return A, b, x_true

def calculate_error(dtype, condition_number):
    # calculates the median error of how far off torch.linalg.solve is from the true answer
    errors = []
    for i in range(tries):
        A, b, x_true = build_matrix(n, condition_number)
        A = A.to(dtype)
        b = b.to(dtype)
        x_computed = torch.linalg.solve(A, b).double()
        errors.append(torch.linalg.norm(x_computed - x_true) / torch.linalg.norm(x_true))
    errors.sort()
    return errors[tries // 2]  # Return the median

def plot_accuracy():
    path = IMAGE_DIR / "accuracy_plot.png"
    if path.exists():
        print("Plot already exists, skipping:", path)
        return

    torch.manual_seed(0)
    plt.clf()
    for dtype, color in [(torch.float32, "tab:blue"), (torch.float64, "tab:orange")]:
        name = str(dtype).replace("torch.", "")
        eps = torch.finfo(dtype).eps

        errors = [min(calculate_error(dtype, condition_number), 1.0) for condition_number in condition_numbers]
        guess = [min(eps * condition_number, 1.0) for condition_number in condition_numbers]

        plt.loglog(condition_numbers, errors, color=color, marker="o", markersize=5, label=name)
        plt.loglog(condition_numbers, guess, color=color, linestyle="--", label= name + ": condition_number * eps")

    plt.title("Accuracy of torch.linalg.solve, 128x128 matrix")
    plt.xlabel("Condition number of A")
    plt.ylabel("Relative error")
    plt.legend(loc = "lower right")
    plt.savefig(path)
    print("Saved plot to", path)

plot_accuracy()
