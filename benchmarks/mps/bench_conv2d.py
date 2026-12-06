"""Benchmark MPS 2D convolution forward across 457 Hugging Face shapes (427 standard + 30 dilated; NCHW + channels-last, batch sizes 1, 4, 16).

Supports both single-build timing and interleaved A/B comparison against a baseline PyTorch environment.

Examples:
    # Single-build benchmark (BF16, NCHW + channels-last, batch sizes 1, 4, 16):
    python benchmarks/mps/bench_conv2d.py

    # Batch size 1 only (all 914 cases):
    python benchmarks/mps/bench_conv2d.py --batch-sizes 1

    # Quick smoke check with CPU correctness and zero-MPSGraph verification:
    python benchmarks/mps/bench_conv2d.py --limit 10 --verify --check-native

    # Paired A/B benchmark (baseline main vs candidate build):
    python benchmarks/mps/bench_conv2d.py \
        --base-python /path/to/main/.venv/bin/python \
        --test-python /path/to/candidate/.venv/bin/python \
        --output results.jsonl
"""

import argparse
import collections
import json
import math
import os
import platform
import selectors
import subprocess
import sys
import tempfile
import time
from pathlib import Path


# (c_in, height, width, c_out, kernel_size, stride, padding, groups, has_bias)
# Dilation is (1, 1); batch size is expanded via --batch-sizes.
SHAPES: tuple[tuple[int, int, int, int, int, int, int, int, bool], ...] = (
    (3, 224, 224, 16, 3, 2, 1, 1, False),
    (16, 112, 112, 16, 3, 2, 1, 16, False),
    (16, 1, 1, 8, 1, 1, 0, 1, True),
    (8, 1, 1, 16, 1, 1, 0, 1, True),
    (16, 56, 56, 16, 1, 1, 0, 1, False),
    (16, 56, 56, 72, 1, 1, 0, 1, False),
    (72, 56, 56, 72, 3, 2, 1, 72, False),
    (72, 28, 28, 24, 1, 1, 0, 1, False),
    (24, 28, 28, 88, 1, 1, 0, 1, False),
    (88, 28, 28, 88, 3, 1, 1, 88, False),
    (88, 28, 28, 24, 1, 1, 0, 1, False),
    (24, 28, 28, 96, 1, 1, 0, 1, False),
    (96, 28, 28, 96, 5, 2, 2, 96, False),
    (96, 1, 1, 24, 1, 1, 0, 1, True),
    (24, 1, 1, 96, 1, 1, 0, 1, True),
    (96, 14, 14, 40, 1, 1, 0, 1, False),
    (40, 14, 14, 240, 1, 1, 0, 1, False),
    (240, 14, 14, 240, 5, 1, 2, 240, False),
    (240, 1, 1, 64, 1, 1, 0, 1, True),
    (64, 1, 1, 240, 1, 1, 0, 1, True),
    (240, 14, 14, 40, 1, 1, 0, 1, False),
    (40, 14, 14, 120, 1, 1, 0, 1, False),
    (120, 14, 14, 120, 5, 1, 2, 120, False),
    (120, 1, 1, 32, 1, 1, 0, 1, True),
    (32, 1, 1, 120, 1, 1, 0, 1, True),
    (120, 14, 14, 48, 1, 1, 0, 1, False),
    (48, 14, 14, 144, 1, 1, 0, 1, False),
    (144, 14, 14, 144, 5, 1, 2, 144, False),
    (144, 1, 1, 40, 1, 1, 0, 1, True),
    (40, 1, 1, 144, 1, 1, 0, 1, True),
    (144, 14, 14, 48, 1, 1, 0, 1, False),
    (48, 14, 14, 288, 1, 1, 0, 1, False),
    (288, 14, 14, 288, 5, 2, 2, 288, False),
    (288, 1, 1, 72, 1, 1, 0, 1, True),
    (72, 1, 1, 288, 1, 1, 0, 1, True),
    (288, 7, 7, 96, 1, 1, 0, 1, False),
    (96, 7, 7, 576, 1, 1, 0, 1, False),
    (576, 7, 7, 576, 5, 1, 2, 576, False),
    (576, 1, 1, 144, 1, 1, 0, 1, True),
    (144, 1, 1, 576, 1, 1, 0, 1, True),
    (576, 7, 7, 96, 1, 1, 0, 1, False),
    (576, 1, 1, 1024, 1, 1, 0, 1, True),
    (3, 224, 224, 768, 32, 32, 0, 1, False),
    (3, 224, 224, 768, 16, 16, 0, 1, True),
    (3, 224, 224, 1024, 14, 14, 0, 1, False),
    (1, 224, 224, 128, 3, 2, 1, 1, False),
    (4, 128, 128, 320, 3, 1, 1, 1, True),
    (320, 128, 128, 320, 3, 1, 1, 1, True),
    (320, 128, 128, 320, 3, 2, 1, 1, True),
    (320, 64, 64, 640, 3, 1, 1, 1, True),
    (640, 64, 64, 640, 3, 1, 1, 1, True),
    (320, 64, 64, 640, 1, 1, 0, 1, True),
    (640, 64, 64, 640, 3, 2, 1, 1, True),
    (640, 32, 32, 1280, 3, 1, 1, 1, True),
    (1280, 32, 32, 1280, 3, 1, 1, 1, True),
    (640, 32, 32, 1280, 1, 1, 0, 1, True),
    (2560, 32, 32, 1280, 3, 1, 1, 1, True),
    (2560, 32, 32, 1280, 1, 1, 0, 1, True),
    (1920, 32, 32, 1280, 3, 1, 1, 1, True),
    (1920, 32, 32, 1280, 1, 1, 0, 1, True),
    (1280, 64, 64, 1280, 3, 1, 1, 1, True),
    (1920, 64, 64, 640, 3, 1, 1, 1, True),
    (1920, 64, 64, 640, 1, 1, 0, 1, True),
    (1280, 64, 64, 640, 3, 1, 1, 1, True),
    (1280, 64, 64, 640, 1, 1, 0, 1, True),
    (960, 64, 64, 640, 3, 1, 1, 1, True),
    (960, 64, 64, 640, 1, 1, 0, 1, True),
    (640, 128, 128, 640, 3, 1, 1, 1, True),
    (960, 128, 128, 320, 3, 1, 1, 1, True),
    (960, 128, 128, 320, 1, 1, 0, 1, True),
    (640, 128, 128, 320, 3, 1, 1, 1, True),
    (640, 128, 128, 320, 1, 1, 0, 1, True),
    (320, 128, 128, 4, 3, 1, 1, 1, True),
    (128, 512, 512, 256, 3, 1, 1, 1, True),
    (256, 512, 512, 256, 3, 1, 1, 1, True),
    (128, 512, 512, 256, 1, 1, 0, 1, True),
    (256, 513, 513, 256, 3, 2, 0, 1, True),
    (256, 256, 256, 512, 3, 1, 1, 1, True),
    (512, 256, 256, 512, 3, 1, 1, 1, True),
    (256, 256, 256, 512, 1, 1, 0, 1, True),
    (512, 257, 257, 512, 3, 2, 0, 1, True),
    (512, 128, 128, 512, 3, 1, 1, 1, True),
    (512, 128, 128, 8, 3, 1, 1, 1, True),
    (8, 128, 128, 8, 1, 1, 0, 1, True),
    (4, 128, 128, 4, 1, 1, 0, 1, True),
    (4, 128, 128, 512, 3, 1, 1, 1, True),
    (3, 768, 768, 128, 7, 4, 3, 1, True),
    (128, 192, 192, 128, 3, 1, 1, 128, True),
    (128, 192, 192, 256, 3, 2, 1, 1, True),
    (256, 96, 96, 256, 3, 1, 1, 256, True),
    (256, 96, 96, 512, 3, 2, 1, 1, True),
    (512, 48, 48, 512, 3, 1, 1, 512, True),
    (512, 48, 48, 1024, 3, 2, 1, 1, True),
    (1024, 24, 24, 1024, 3, 1, 1, 1024, True),
    (3, 518, 518, 768, 14, 14, 0, 1, True),
    (3, 518, 518, 384, 14, 14, 0, 1, True),
    (3, 336, 336, 1024, 14, 14, 0, 1, False),
    (3, 224, 224, 64, 7, 2, 3, 1, False),
    (64, 56, 56, 64, 3, 1, 1, 1, False),
    (64, 56, 56, 128, 3, 2, 1, 1, False),
    (128, 28, 28, 128, 3, 1, 1, 1, False),
    (64, 56, 56, 128, 1, 2, 0, 1, False),
    (128, 28, 28, 256, 3, 2, 1, 1, False),
    (256, 14, 14, 256, 3, 1, 1, 1, False),
    (128, 28, 28, 256, 1, 2, 0, 1, False),
    (256, 14, 14, 512, 3, 2, 1, 1, False),
    (512, 7, 7, 512, 3, 1, 1, 1, False),
    (256, 14, 14, 512, 1, 2, 0, 1, False),
    (3, 960, 960, 768, 16, 16, 0, 1, False),
    (3, 640, 640, 32, 3, 2, 1, 1, False),
    (32, 320, 320, 32, 3, 1, 1, 1, False),
    (32, 320, 320, 64, 3, 1, 1, 1, False),
    (64, 160, 160, 64, 1, 1, 0, 1, False),
    (64, 160, 160, 64, 3, 1, 1, 1, False),
    (64, 160, 160, 256, 1, 1, 0, 1, False),
    (256, 160, 160, 64, 1, 1, 0, 1, False),
    (256, 160, 160, 128, 1, 1, 0, 1, False),
    (128, 160, 160, 128, 3, 2, 1, 1, False),
    (128, 80, 80, 512, 1, 1, 0, 1, False),
    (256, 80, 80, 512, 1, 1, 0, 1, False),
    (512, 80, 80, 128, 1, 1, 0, 1, False),
    (128, 80, 80, 128, 3, 1, 1, 1, False),
    (512, 80, 80, 256, 1, 1, 0, 1, False),
    (256, 80, 80, 256, 3, 2, 1, 1, False),
    (256, 40, 40, 1024, 1, 1, 0, 1, False),
    (512, 40, 40, 1024, 1, 1, 0, 1, False),
    (1024, 40, 40, 256, 1, 1, 0, 1, False),
    (256, 40, 40, 256, 3, 1, 1, 1, False),
    (1024, 40, 40, 512, 1, 1, 0, 1, False),
    (512, 40, 40, 512, 3, 2, 1, 1, False),
    (512, 20, 20, 2048, 1, 1, 0, 1, False),
    (1024, 20, 20, 2048, 1, 1, 0, 1, False),
    (2048, 20, 20, 512, 1, 1, 0, 1, False),
    (512, 20, 20, 512, 3, 1, 1, 1, False),
    (3, 301, 301, 24, 3, 2, 0, 1, False),
    (24, 150, 150, 24, 3, 1, 1, 1, False),
    (24, 151, 151, 96, 3, 2, 0, 1, False),
    (96, 75, 75, 48, 1, 1, 0, 1, False),
    (48, 75, 75, 192, 3, 1, 1, 1, False),
    (192, 75, 75, 48, 1, 1, 0, 1, False),
    (48, 77, 77, 192, 3, 2, 0, 1, False),
    (192, 38, 38, 64, 1, 1, 0, 1, False),
    (64, 38, 38, 256, 3, 1, 1, 1, False),
    (256, 38, 38, 64, 1, 1, 0, 1, False),
    (64, 38, 38, 256, 1, 1, 0, 1, False),
    (256, 39, 39, 256, 3, 2, 0, 256, False),
    (256, 1, 1, 16, 1, 1, 0, 1, True),
    (16, 1, 1, 256, 1, 1, 0, 1, True),
    (256, 19, 19, 128, 1, 1, 0, 1, False),
    (128, 19, 19, 512, 1, 1, 0, 1, False),
    (512, 19, 19, 512, 3, 1, 1, 512, False),
    (512, 1, 1, 32, 1, 1, 0, 1, True),
    (32, 1, 1, 512, 1, 1, 0, 1, True),
    (512, 19, 19, 128, 1, 1, 0, 1, False),
    (128, 19, 19, 768, 1, 1, 0, 1, False),
    (768, 19, 19, 768, 3, 1, 1, 768, False),
    (768, 1, 1, 32, 1, 1, 0, 1, True),
    (32, 1, 1, 768, 1, 1, 0, 1, True),
    (768, 19, 19, 160, 1, 1, 0, 1, False),
    (160, 19, 19, 960, 1, 1, 0, 1, False),
    (960, 19, 19, 960, 3, 1, 1, 960, False),
    (960, 1, 1, 40, 1, 1, 0, 1, True),
    (40, 1, 1, 960, 1, 1, 0, 1, True),
    (960, 19, 19, 160, 1, 1, 0, 1, False),
    (960, 21, 21, 960, 3, 2, 0, 960, False),
    (960, 10, 10, 256, 1, 1, 0, 1, False),
    (256, 10, 10, 1536, 1, 1, 0, 1, False),
    (1536, 10, 10, 1536, 3, 1, 1, 1536, False),
    (1536, 1, 1, 64, 1, 1, 0, 1, True),
    (64, 1, 1, 1536, 1, 1, 0, 1, True),
    (1536, 10, 10, 256, 1, 1, 0, 1, False),
    (256, 10, 10, 1280, 1, 1, 0, 1, False),
    (4, 64, 64, 320, 3, 1, 1, 1, True),
    (320, 64, 64, 320, 3, 1, 1, 1, True),
    (320, 64, 64, 320, 1, 1, 0, 1, True),
    (320, 64, 64, 320, 3, 2, 1, 1, True),
    (320, 32, 32, 640, 3, 1, 1, 1, True),
    (640, 32, 32, 640, 3, 1, 1, 1, True),
    (320, 32, 32, 640, 1, 1, 0, 1, True),
    (640, 32, 32, 640, 1, 1, 0, 1, True),
    (640, 32, 32, 640, 3, 2, 1, 1, True),
    (640, 16, 16, 1280, 3, 1, 1, 1, True),
    (1280, 16, 16, 1280, 3, 1, 1, 1, True),
    (640, 16, 16, 1280, 1, 1, 0, 1, True),
    (1280, 16, 16, 1280, 1, 1, 0, 1, True),
    (1280, 16, 16, 1280, 3, 2, 1, 1, True),
    (1280, 8, 8, 1280, 3, 1, 1, 1, True),
    (1280, 8, 8, 1280, 1, 1, 0, 1, True),
    (2560, 8, 8, 1280, 3, 1, 1, 1, True),
    (2560, 8, 8, 1280, 1, 1, 0, 1, True),
    (2560, 16, 16, 1280, 3, 1, 1, 1, True),
    (2560, 16, 16, 1280, 1, 1, 0, 1, True),
    (1920, 16, 16, 1280, 3, 1, 1, 1, True),
    (1920, 16, 16, 1280, 1, 1, 0, 1, True),
    (1920, 32, 32, 640, 3, 1, 1, 1, True),
    (1920, 32, 32, 640, 1, 1, 0, 1, True),
    (1280, 32, 32, 640, 3, 1, 1, 1, True),
    (1280, 32, 32, 640, 1, 1, 0, 1, True),
    (960, 32, 32, 640, 3, 1, 1, 1, True),
    (960, 32, 32, 640, 1, 1, 0, 1, True),
    (960, 64, 64, 320, 3, 1, 1, 1, True),
    (960, 64, 64, 320, 1, 1, 0, 1, True),
    (640, 64, 64, 320, 3, 1, 1, 1, True),
    (640, 64, 64, 320, 1, 1, 0, 1, True),
    (320, 64, 64, 4, 3, 1, 1, 1, True),
    (3, 512, 512, 128, 3, 1, 1, 1, True),
    (128, 512, 512, 128, 3, 1, 1, 1, True),
    (128, 513, 513, 128, 3, 2, 0, 1, True),
    (128, 256, 256, 256, 3, 1, 1, 1, True),
    (256, 256, 256, 256, 3, 1, 1, 1, True),
    (128, 256, 256, 256, 1, 1, 0, 1, True),
    (256, 257, 257, 256, 3, 2, 0, 1, True),
    (256, 128, 128, 512, 3, 1, 1, 1, True),
    (256, 128, 128, 512, 1, 1, 0, 1, True),
    (512, 129, 129, 512, 3, 2, 0, 1, True),
    (512, 64, 64, 512, 3, 1, 1, 1, True),
    (512, 64, 64, 8, 3, 1, 1, 1, True),
    (8, 64, 64, 8, 1, 1, 0, 1, True),
    (4, 64, 64, 4, 1, 1, 0, 1, True),
    (4, 64, 64, 512, 3, 1, 1, 1, True),
    (512, 256, 256, 256, 3, 1, 1, 1, True),
    (512, 256, 256, 256, 1, 1, 0, 1, True),
    (256, 512, 512, 128, 3, 1, 1, 1, True),
    (256, 512, 512, 128, 1, 1, 0, 1, True),
    (128, 512, 512, 3, 3, 1, 1, 1, True),
    (64, 56, 56, 64, 1, 1, 0, 1, False),
    (64, 56, 56, 256, 1, 1, 0, 1, False),
    (256, 56, 56, 64, 1, 1, 0, 1, False),
    (256, 56, 56, 128, 1, 1, 0, 1, False),
    (128, 56, 56, 128, 3, 2, 1, 1, False),
    (128, 28, 28, 512, 1, 1, 0, 1, False),
    (256, 56, 56, 512, 1, 2, 0, 1, False),
    (512, 28, 28, 128, 1, 1, 0, 1, False),
    (512, 28, 28, 256, 1, 1, 0, 1, False),
    (256, 28, 28, 256, 3, 2, 1, 1, False),
    (256, 14, 14, 1024, 1, 1, 0, 1, False),
    (512, 28, 28, 1024, 1, 2, 0, 1, False),
    (1024, 14, 14, 256, 1, 1, 0, 1, False),
    (1024, 14, 14, 512, 1, 1, 0, 1, False),
    (512, 14, 14, 512, 3, 2, 1, 1, False),
    (512, 7, 7, 2048, 1, 1, 0, 1, False),
    (1024, 14, 14, 2048, 1, 2, 0, 1, False),
    (2048, 7, 7, 512, 1, 1, 0, 1, False),
    (3, 224, 224, 768, 16, 16, 0, 1, False),
    (3, 384, 384, 768, 16, 16, 0, 1, True),
    (3, 518, 518, 1024, 14, 14, 0, 1, True),
    (3, 224, 224, 32, 3, 2, 1, 1, False),
    (32, 112, 112, 32, 3, 1, 1, 32, False),
    (32, 1, 1, 8, 1, 1, 0, 1, True),
    (8, 1, 1, 32, 1, 1, 0, 1, True),
    (32, 112, 112, 16, 1, 1, 0, 1, False),
    (16, 112, 112, 96, 1, 1, 0, 1, False),
    (96, 112, 112, 96, 3, 2, 1, 96, False),
    (96, 1, 1, 4, 1, 1, 0, 1, True),
    (4, 1, 1, 96, 1, 1, 0, 1, True),
    (96, 56, 56, 24, 1, 1, 0, 1, False),
    (24, 56, 56, 144, 1, 1, 0, 1, False),
    (144, 56, 56, 144, 3, 1, 1, 144, False),
    (144, 1, 1, 6, 1, 1, 0, 1, True),
    (6, 1, 1, 144, 1, 1, 0, 1, True),
    (144, 56, 56, 24, 1, 1, 0, 1, False),
    (144, 56, 56, 144, 5, 2, 2, 144, False),
    (144, 28, 28, 40, 1, 1, 0, 1, False),
    (40, 28, 28, 240, 1, 1, 0, 1, False),
    (240, 28, 28, 240, 5, 1, 2, 240, False),
    (240, 1, 1, 10, 1, 1, 0, 1, True),
    (10, 1, 1, 240, 1, 1, 0, 1, True),
    (240, 28, 28, 40, 1, 1, 0, 1, False),
    (240, 28, 28, 240, 3, 2, 1, 240, False),
    (240, 14, 14, 80, 1, 1, 0, 1, False),
    (80, 14, 14, 480, 1, 1, 0, 1, False),
    (480, 14, 14, 480, 3, 1, 1, 480, False),
    (480, 1, 1, 20, 1, 1, 0, 1, True),
    (20, 1, 1, 480, 1, 1, 0, 1, True),
    (480, 14, 14, 80, 1, 1, 0, 1, False),
    (480, 14, 14, 480, 5, 1, 2, 480, False),
    (480, 14, 14, 112, 1, 1, 0, 1, False),
    (112, 14, 14, 672, 1, 1, 0, 1, False),
    (672, 14, 14, 672, 5, 1, 2, 672, False),
    (672, 1, 1, 28, 1, 1, 0, 1, True),
    (28, 1, 1, 672, 1, 1, 0, 1, True),
    (672, 14, 14, 112, 1, 1, 0, 1, False),
    (672, 14, 14, 672, 5, 2, 2, 672, False),
    (672, 7, 7, 192, 1, 1, 0, 1, False),
    (192, 7, 7, 1152, 1, 1, 0, 1, False),
    (1152, 7, 7, 1152, 5, 1, 2, 1152, False),
    (1152, 1, 1, 48, 1, 1, 0, 1, True),
    (48, 1, 1, 1152, 1, 1, 0, 1, True),
    (1152, 7, 7, 192, 1, 1, 0, 1, False),
    (1152, 7, 7, 1152, 3, 1, 1, 1152, False),
    (1152, 7, 7, 320, 1, 1, 0, 1, False),
    (320, 7, 7, 1280, 1, 1, 0, 1, False),
    (1, 1003, 131, 256, 3, 2, 0, 1, True),
    (256, 504, 68, 256, 3, 2, 0, 256, True),
    (256, 251, 33, 256, 1, 1, 0, 1, True),
    (256, 254, 36, 256, 3, 2, 0, 256, True),
    (256, 126, 17, 256, 1, 1, 0, 1, True),
    (1, 131, 1003, 256, 3, 2, 0, 1, True),
    (256, 68, 504, 256, 3, 2, 0, 256, True),
    (256, 33, 251, 256, 1, 1, 0, 1, True),
    (256, 36, 254, 256, 3, 2, 0, 256, True),
    (256, 17, 126, 256, 1, 1, 0, 1, True),
    (1, 128, 1024, 768, 16, 10, 0, 1, True),
    (3, 256, 192, 768, 16, 16, 2, 1, True),
    (3, 224, 224, 96, 4, 4, 0, 1, True),
    (1024, 32, 32, 4096, 2, 2, 0, 1, True),
    (1, 1000, 128, 128, 3, 2, 1, 1, False),
    (128, 500, 64, 32, 3, 2, 1, 1, False),
    (384, 37, 37, 48, 1, 1, 0, 1, True),
    (384, 37, 37, 96, 1, 1, 0, 1, True),
    (384, 37, 37, 192, 1, 1, 0, 1, True),
    (384, 37, 37, 384, 1, 1, 0, 1, True),
    (384, 37, 37, 384, 3, 2, 1, 1, True),
    (48, 148, 148, 64, 3, 1, 1, 1, False),
    (96, 74, 74, 64, 3, 1, 1, 1, False),
    (192, 37, 37, 64, 3, 1, 1, 1, False),
    (384, 19, 19, 64, 3, 1, 1, 1, False),
    (64, 19, 19, 64, 3, 1, 1, 1, True),
    (64, 37, 37, 64, 1, 1, 0, 1, True),
    (64, 37, 37, 64, 3, 1, 1, 1, True),
    (64, 74, 74, 64, 1, 1, 0, 1, True),
    (64, 74, 74, 64, 3, 1, 1, 1, True),
    (64, 148, 148, 64, 1, 1, 0, 1, True),
    (64, 148, 148, 64, 3, 1, 1, 1, True),
    (64, 296, 296, 64, 1, 1, 0, 1, True),
    (64, 296, 296, 32, 3, 1, 1, 1, True),
    (32, 518, 518, 32, 3, 1, 1, 1, True),
    (32, 518, 518, 1, 1, 1, 0, 1, True),
    (1024, 24, 24, 1536, 2, 2, 0, 1, True),
    (2048, 20, 20, 256, 1, 1, 0, 1, False),
    (256, 20, 20, 256, 1, 1, 0, 1, False),
    (512, 40, 40, 256, 1, 1, 0, 1, False),
    (256, 40, 40, 256, 1, 1, 0, 1, False),
    (256, 80, 80, 256, 3, 1, 1, 1, False),
    (256, 80, 80, 256, 1, 1, 0, 1, False),
    (256, 40, 40, 256, 3, 2, 1, 1, False),
    (512, 20, 20, 256, 1, 1, 0, 1, False),
    (256, 20, 20, 256, 3, 1, 1, 1, False),
    (3, 384, 384, 128, 4, 4, 0, 1, True),
    (256, 48, 48, 256, 1, 1, 0, 1, True),
    (512, 24, 24, 256, 1, 1, 0, 1, True),
    (1024, 12, 12, 256, 1, 1, 0, 1, True),
    (1024, 12, 12, 256, 3, 2, 1, 1, True),
    (1, 256, 256, 96, 4, 4, 0, 1, True),
    (3, 800, 1000, 64, 7, 2, 3, 1, False),
    (64, 200, 250, 64, 3, 1, 1, 1, False),
    (64, 200, 250, 128, 3, 2, 1, 1, False),
    (128, 100, 125, 128, 3, 1, 1, 1, False),
    (64, 200, 250, 128, 1, 2, 0, 1, False),
    (128, 100, 125, 256, 3, 2, 1, 1, False),
    (256, 50, 63, 256, 3, 1, 1, 1, False),
    (128, 100, 125, 256, 1, 2, 0, 1, False),
    (256, 50, 63, 512, 3, 2, 1, 1, False),
    (512, 25, 32, 512, 3, 1, 1, 1, False),
    (256, 50, 63, 512, 1, 2, 0, 1, False),
    (512, 25, 32, 256, 1, 1, 0, 1, True),
    (512, 80, 80, 384, 1, 1, 0, 1, False),
    (1024, 40, 40, 384, 1, 1, 0, 1, False),
    (2048, 20, 20, 384, 1, 1, 0, 1, False),
    (384, 20, 20, 384, 1, 1, 0, 1, False),
    (768, 40, 40, 384, 1, 1, 0, 1, False),
    (384, 40, 40, 384, 3, 1, 1, 1, False),
    (384, 40, 40, 384, 1, 1, 0, 1, False),
    (768, 80, 80, 384, 1, 1, 0, 1, False),
    (384, 80, 80, 384, 3, 1, 1, 1, False),
    (384, 80, 80, 384, 1, 1, 0, 1, False),
    (384, 80, 80, 384, 3, 2, 1, 1, False),
    (384, 40, 40, 384, 3, 2, 1, 1, False),
    (768, 20, 20, 384, 1, 1, 0, 1, False),
    (384, 20, 20, 384, 3, 1, 1, 1, False),
    (384, 80, 80, 256, 1, 1, 0, 1, False),
    (384, 40, 40, 256, 1, 1, 0, 1, False),
    (384, 20, 20, 256, 1, 1, 0, 1, False),
    (3, 800, 800, 32, 3, 2, 1, 1, False),
    (32, 401, 401, 16, 2, 1, 0, 1, False),
    (16, 401, 401, 32, 2, 1, 0, 1, False),
    (64, 400, 400, 32, 3, 2, 1, 1, False),
    (32, 200, 200, 48, 1, 1, 0, 1, False),
    (48, 200, 200, 48, 3, 1, 1, 1, False),
    (336, 200, 200, 64, 1, 1, 0, 1, False),
    (64, 200, 200, 128, 1, 1, 0, 1, False),
    (128, 200, 200, 128, 3, 2, 1, 128, False),
    (128, 100, 100, 96, 3, 1, 1, 1, False),
    (96, 100, 100, 96, 3, 1, 1, 1, False),
    (704, 100, 100, 256, 1, 1, 0, 1, False),
    (256, 100, 100, 512, 1, 1, 0, 1, False),
    (512, 100, 100, 512, 3, 2, 1, 512, False),
    (512, 50, 50, 192, 1, 1, 0, 1, False),
    (192, 50, 50, 192, 5, 1, 2, 192, False),
    (192, 50, 50, 192, 1, 1, 0, 1, False),
    (1664, 50, 50, 512, 1, 1, 0, 1, False),
    (512, 50, 50, 1024, 1, 1, 0, 1, False),
    (1024, 50, 50, 192, 1, 1, 0, 1, False),
    (2176, 50, 50, 512, 1, 1, 0, 1, False),
    (1024, 50, 50, 1024, 3, 2, 1, 1024, False),
    (1024, 25, 25, 384, 1, 1, 0, 1, False),
    (384, 25, 25, 384, 5, 1, 2, 384, False),
    (384, 25, 25, 384, 1, 1, 0, 1, False),
    (3328, 25, 25, 1024, 1, 1, 0, 1, False),
    (1024, 25, 25, 2048, 1, 1, 0, 1, False),
    (512, 100, 100, 256, 1, 1, 0, 1, False),
    (1024, 50, 50, 256, 1, 1, 0, 1, False),
    (2048, 25, 25, 256, 1, 1, 0, 1, False),
    (256, 25, 25, 256, 1, 1, 0, 1, False),
    (512, 50, 50, 256, 1, 1, 0, 1, False),
    (256, 50, 50, 256, 3, 1, 1, 1, False),
    (256, 50, 50, 256, 1, 1, 0, 1, False),
    (256, 100, 100, 256, 3, 1, 1, 1, False),
    (256, 100, 100, 256, 1, 1, 0, 1, False),
    (256, 100, 100, 256, 3, 2, 1, 1, False),
    (256, 50, 50, 256, 3, 2, 1, 1, False),
    (512, 25, 25, 256, 1, 1, 0, 1, False),
    (256, 25, 25, 256, 3, 1, 1, 1, False),
    (256, 100, 100, 64, 3, 1, 1, 1, False),
    (256, 50, 50, 64, 3, 1, 1, 1, False),
    (256, 25, 25, 64, 3, 1, 1, 1, False),
    (64, 50, 50, 64, 3, 1, 1, 1, False),
    (64, 100, 100, 64, 3, 1, 1, 1, False),
    (128, 200, 200, 64, 3, 1, 1, 1, False),
    (64, 200, 200, 64, 3, 1, 1, 1, False),
    (64, 200, 200, 32, 1, 1, 0, 1, True),
    (1, 128, 3000, 480, 3, 2, 1, 1, True),
    (480, 64, 1500, 480, 3, 2, 1, 1, True),
    (256, 100, 134, 256, 1, 1, 0, 1, True),
    (512, 50, 67, 256, 1, 1, 0, 1, True),
    (1024, 25, 34, 256, 1, 1, 0, 1, True),
    (1024, 25, 34, 256, 3, 2, 1, 1, True),
)

# (c_in, height, width, c_out, kernel_size, stride, padding, dilation, groups, has_bias)
# Mined from pretrained Hugging Face models at their default preprocessor resolutions:
# - PaddlePaddle/UVDoc_safetensors (712x488)
# - google/deeplabv3_mobilenet_v2_1.0_513 (513x513)
# - apple/deeplabv3-mobilevit-{xx-small,x-small,small} (512x512)
# - apple/mobilevitv2-{1.0,1.5}-voc-deeplabv3 (512x512)
DILATED_SHAPES: tuple[tuple[int, int, int, int, int, int, int, int, int, bool], ...] = (
    # PaddlePaddle/UVDoc_safetensors
    (32, 178, 122, 32, 5, 1, 6, 3, 1, True),
    (64, 89, 61, 64, 5, 1, 6, 3, 1, True),
    (128, 45, 31, 128, 5, 1, 6, 3, 1, True),
    (128, 45, 31, 128, 3, 1, 2, 2, 1, False),
    (128, 45, 31, 128, 3, 1, 3, 3, 1, False),
    (128, 45, 31, 128, 3, 1, 4, 4, 1, False),
    (128, 45, 31, 128, 3, 1, 5, 5, 1, False),
    (128, 45, 31, 128, 3, 1, 6, 6, 1, False),
    (128, 45, 31, 128, 3, 1, 7, 7, 1, False),
    (128, 45, 31, 128, 3, 1, 8, 8, 1, False),
    (128, 45, 31, 128, 3, 1, 12, 12, 1, False),
    (128, 45, 31, 128, 3, 1, 18, 18, 1, False),
    # google/deeplabv3_mobilenet_v2_1.0_513 (dilated depthwise)
    (384, 69, 69, 384, 3, 1, 0, 2, 384, False),
    (576, 69, 69, 576, 3, 1, 0, 2, 576, False),
    (960, 73, 73, 960, 3, 1, 0, 4, 960, False),
    # apple/deeplabv3-mobilevit-{xx-small,x-small,small} (ASPP)
    (80, 32, 32, 256, 3, 1, 6, 6, 1, False),
    (80, 32, 32, 256, 3, 1, 12, 12, 1, False),
    (80, 32, 32, 256, 3, 1, 18, 18, 1, False),
    (96, 32, 32, 256, 3, 1, 6, 6, 1, False),
    (96, 32, 32, 256, 3, 1, 12, 12, 1, False),
    (96, 32, 32, 256, 3, 1, 18, 18, 1, False),
    (160, 32, 32, 256, 3, 1, 6, 6, 1, False),
    (160, 32, 32, 256, 3, 1, 12, 12, 1, False),
    (160, 32, 32, 256, 3, 1, 18, 18, 1, False),
    # apple/mobilevitv2-{1.0,1.5}-voc-deeplabv3 (ASPP)
    (512, 32, 32, 512, 3, 1, 6, 6, 1, False),
    (512, 32, 32, 512, 3, 1, 12, 12, 1, False),
    (512, 32, 32, 512, 3, 1, 18, 18, 1, False),
    (768, 32, 32, 512, 3, 1, 6, 6, 1, False),
    (768, 32, 32, 512, 3, 1, 12, 12, 1, False),
    (768, 32, 32, 512, 3, 1, 18, 18, 1, False),
)

_DTYPES = ("bf16", "fp16", "fp32")
_DTYPE_BYTES = {"bf16": 2, "fp16": 2, "fp32": 4}
_LAYOUTS = ("nchw", "cl")

_TIMING_WORKER = r"""
import json
import math
import sys
import time
import torch
import torch.nn.functional as F

if not torch.backends.mps.is_available():
    raise RuntimeError("MPS device is not available")

meta = {
    "version": torch.__version__,
    "commit": torch.version.git_version,
    "device": torch.mps.get_device_name() if hasattr(torch.mps, "get_device_name") else "mps",
}
print("READY " + json.dumps(meta), flush=True)

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def measure(q):
    c = q["case"]
    dt = DTYPES[c["dtype"]]
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(c["x"], generator=gen).to(dt)
    taps = math.prod(c["w"][1:])
    w = (torch.randn(c["w"], generator=gen) / math.sqrt(taps)).to(dt)
    b = torch.randn(c["w"][0], generator=gen).to(dt) if c["bias"] else None
    x_cpu, w_cpu, b_cpu = (x, w, b) if q.get("verify_cpu") else (None, None, None)

    x, w = x.to("mps"), w.to("mps")
    if c["cl"]:
        x = x.contiguous(memory_format=torch.channels_last)
        w = w.contiguous(memory_format=torch.channels_last)
    b = None if b is None else b.to("mps")
    args = (c["s"], c["p"], c["d"], c["g"])

    for _ in range(q["warmup"]):
        y = F.conv2d(x, w, b, *args)
    torch.mps.synchronize()

    start = torch.mps.Event(enable_timing=True)
    stop = torch.mps.Event(enable_timing=True)
    wall0 = time.perf_counter()
    start.record()
    for _ in range(q["iters"]):
        y = F.conv2d(x, w, b, *args)
    stop.record()
    stop.synchronize()
    wall_us = (time.perf_counter() - wall0) * 1e6 / q["iters"]
    res = {"us": start.elapsed_time(stop) * 1000.0 / q["iters"], "wall_us": wall_us}

    if q.get("save") or q.get("load") or q.get("verify_cpu"):
        out_native = y.cpu()
        out = out_native.float()
        res["finite"] = bool(torch.isfinite(out).all())
        res["strides"] = list(y.stride())
        tol = 1e-4 if dt == torch.float32 else 2e-2
        atol = tol * math.sqrt(taps / 64.0)
        if q.get("save"):
            torch.save(
                {"output": out_native, "case": c, "strides": list(y.stride()), "contiguous": y.is_contiguous()},
                q["save"],
            )
        elif q.get("load"):
            ref = torch.load(q["load"], weights_only=True)
            if ref["case"] != c:
                raise RuntimeError("Reference case mismatch")
            expected = ref["output"].float()
            err = (out - expected).abs()
            res["layout_ok"] = (
                list(y.stride()) == ref["strides"] or y.is_contiguous() == ref["contiguous"]
            )
            res["correct"] = bool(
                res["finite"]
                and torch.isfinite(expected).all()
                and torch.all(err <= atol + tol * expected.abs())
            )
        else:
            expected = F.conv2d(
                x_cpu.float(), w_cpu.float(), None if b_cpu is None else b_cpu.float(), *args
            )
            err = (out - expected).abs()
            expect_cl = bool(c["cl"]) and c["x"][1] > 1 and c["w"][0] > 1 and y.size(2) * y.size(3) > 1
            actual_cl = y.is_contiguous(memory_format=torch.channels_last) and not y.is_contiguous()
            res["layout_ok"] = (actual_cl == expect_cl) if expect_cl else True
            res["correct"] = bool(
                res["finite"]
                and torch.isfinite(expected).all()
                and torch.all(err <= atol + tol * expected.abs())
            )
    return res


for line in sys.stdin:
    query = json.loads(line)
    if query.get("quit"):
        torch.mps.synchronize()
        break
    try:
        answer = measure(query)
    except Exception as exc:
        answer = {"us": None, "error": f"{type(exc).__name__}: {exc}"[:1000]}
    torch.mps.empty_cache()
    print("RES " + json.dumps(answer, allow_nan=False), flush=True)
"""

_NATIVE_WORKER = r"""
import ctypes
import json
import math
import os
import re
import sys
import tempfile

os.environ["PYTORCH_MPS_LOG_PROFILE_INFO"] = "7"
import torch
import torch.nn.functional as F

if not torch.backends.mps.is_available():
    raise RuntimeError("MPS device is not available")

OP_RE = re.compile(r"^aten::(.*?) \(id=([GK])\d+, run=\d+[^\n]*\)$", re.M)
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
dyld = ctypes.CDLL(None)

cases = json.loads(sys.stdin.read())
results = []
stderr_fd = os.dup(2)
try:
    with tempfile.TemporaryFile() as log:
        os.dup2(log.fileno(), 2)
        for idx, c in enumerate(cases):
            dt = DTYPES[c["dtype"]]
            gen = torch.Generator().manual_seed(0)
            x = torch.randn(c["x"], generator=gen).to(dt).to("mps")
            taps = math.prod(c["w"][1:])
            w = (torch.randn(c["w"], generator=gen) / math.sqrt(taps)).to(dt).to("mps")
            b = torch.randn(c["w"][0], generator=gen).to(dt).to("mps") if c["bias"] else None
            if c["cl"]:
                x = x.contiguous(memory_format=torch.channels_last)
                w = w.contiguous(memory_format=torch.channels_last)
            args = (c["s"], c["p"], c["d"], c["g"])
            F.conv2d(x, w, b, *args)
            torch.mps.synchronize()
            dyld.fflush(None)
            start = os.lseek(log.fileno(), 0, os.SEEK_CUR)
            F.conv2d(x, w, b, *args)
            torch.mps.synchronize()
            dyld.fflush(None)
            end = os.lseek(log.fileno(), 0, os.SEEK_CUR)
            trace = os.pread(log.fileno(), end - start, start).decode(errors="replace")
            events = [{"kind": k, "name": key.split(":", 1)[0]} for key, k in OP_RE.findall(trace)]
            graphs = sorted({e["name"] for e in events if e["kind"] == "G"})
            kernels = [e["name"] for e in events if e["kind"] == "K"]
            cpu_fallback = "CPU Fallback::" in trace
            results.append(
                {
                    "index": idx,
                    "graphs": graphs,
                    "kernels": kernels,
                    "cpu_fallback": cpu_fallback,
                    "native": bool(kernels) and not graphs and not cpu_fallback,
                }
            )
            del x, w, b
            torch.mps.empty_cache()
finally:
    os.dup2(stderr_fd, 2)
    os.close(stderr_fd)

print("NATIVE " + json.dumps(results), flush=True)
"""


def _resolve_python(python_exe: str) -> str:
    # Keep symlinks intact so virtual environments preserve sys.prefix.
    return os.path.abspath(python_exe) if os.sep in python_exe else python_exe


class TimingWorker:
    def __init__(self, python_exe: str, stderr_path: Path) -> None:
        self._stderr = stderr_path.open("w")
        self._proc = subprocess.Popen(
            [_resolve_python(python_exe), "-u", "-c", _TIMING_WORKER],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr,
            text=True,
            cwd="/tmp",
        )
        self._sel = selectors.DefaultSelector()
        if self._proc.stdout is None or self._proc.stdin is None:
            raise RuntimeError("Failed to open worker pipes")
        self._sel.register(self._proc.stdout, selectors.EVENT_READ)
        self.metadata = self._recv("READY ")

    def _recv(self, prefix: str) -> dict:
        deadline = time.monotonic() + 3600
        while time.monotonic() < deadline:
            if not self._sel.select(timeout=max(0.0, deadline - time.monotonic())):
                raise TimeoutError("Benchmark worker timed out")
            stdout = self._proc.stdout
            if stdout is None:
                raise RuntimeError("Worker stdout closed")
            line = stdout.readline()
            if not line:
                raise RuntimeError(
                    f"Benchmark worker exited with code {self._proc.poll()}"
                )
            if line.startswith(prefix):
                return json.loads(line[len(prefix) :])
            self._stderr.write(line)
            self._stderr.flush()
        raise TimeoutError("Benchmark worker timed out")

    def ask(self, query: dict) -> dict:
        if self._proc.stdin is None:
            raise RuntimeError("Worker stdin closed")
        self._proc.stdin.write(json.dumps(query) + "\n")
        self._proc.stdin.flush()
        return self._recv("RES ")

    def close(self) -> None:
        if self._proc.poll() is None and self._proc.stdin is not None:
            self._proc.stdin.write('{"quit": true}\n')
            self._proc.stdin.flush()
            self._proc.stdin.close()
            self._proc.wait(timeout=60)
        self._sel.close()
        self._stderr.close()


def _parse_csv(value: str, allowed: tuple[str, ...], flag: str) -> list[str]:
    items = [item.strip() for item in value.split(",") if item.strip()]
    if not items or any(item not in allowed for item in items):
        raise ValueError(
            f"invalid {flag} {value!r}; expected comma-separated subset of {allowed}"
        )
    return list(dict.fromkeys(items))


def _parse_batch_sizes(value: str) -> list[int]:
    items = [item.strip() for item in value.split(",") if item.strip()]
    batches = [int(item) for item in items]
    if not batches or any(n < 1 for n in batches):
        raise ValueError(f"invalid --batch-sizes {value!r}; expected positive integers")
    return list(dict.fromkeys(batches))


def _case_tensor_bytes(
    n: int, ci: int, h: int, w: int, co: int, k: int, s: int, p: int, d: int, dt: str
) -> int:
    oh = (h + 2 * p - d * (k - 1) - 1) // s + 1
    ow = (w + 2 * p - d * (k - 1) - 1) // s + 1
    return (n * ci * h * w + n * co * oh * ow) * _DTYPE_BYTES[dt]


def _all_builtin_shapes() -> list[
    tuple[int, int, int, int, int, int, int, int, int, bool]
]:
    return [
        (ci, h, w, co, k, s, p, 1, g, bias) for ci, h, w, co, k, s, p, g, bias in SHAPES
    ] + list(DILATED_SHAPES)


def _build_cases(
    dtypes: list[str],
    layouts: list[str],
    batch_sizes: list[int],
    max_tensor_mb: float,
    catalog: Path | None,
) -> tuple[list[dict], int]:
    if catalog is not None:
        raw = json.loads(catalog.read_text())
        return (
            [
                {
                    "shape_index": i,
                    "x": c["x"],
                    "w": c["w"],
                    "s": c.get("s", [1, 1]),
                    "p": c.get("p", [0, 0]),
                    "d": c.get("d", [1, 1]),
                    "g": c.get("g", 1),
                    "bias": bool(c.get("bias", True)),
                    "dtype": c.get("dtype", dtypes[0]),
                    "cl": bool(c.get("cl", False)),
                }
                for i, c in enumerate(raw)
            ],
            0,
        )

    builtin = _all_builtin_shapes()
    max_bytes = int(max_tensor_mb * 1e6)
    cases = []
    skipped = 0
    for dt in dtypes:
        for batch in batch_sizes:
            for layout in layouts:
                cl = layout == "cl"
                for idx, (ci, h, w, co, k, s, p, d, g, bias) in enumerate(builtin):
                    if (
                        batch > 1
                        and max_bytes > 0
                        and _case_tensor_bytes(batch, ci, h, w, co, k, s, p, d, dt)
                        > max_bytes
                    ):
                        skipped += 1
                        continue
                    cases.append(
                        {
                            "shape_index": idx,
                            "x": [batch, ci, h, w],
                            "w": [co, ci // g, k, k],
                            "s": [s, s],
                            "p": [p, p],
                            "d": [d, d],
                            "g": g,
                            "bias": bias,
                            "dtype": dt,
                            "cl": cl,
                        }
                    )
    return cases, skipped


def _conv_family(c: dict) -> str:
    _, ci, h, w = c["x"]
    _, cig, kh, kw = c["w"]
    g = c["g"]
    if c["d"] != [1, 1]:
        return "dilated depthwise" if g > 1 and g == ci else "dilated"
    if g > 1 and g == ci:
        return "depthwise"
    if kh == 1 and kw == 1:
        return "1x1 single position" if h == 1 and w == 1 else "1x1"
    if cig < 8:
        return "stem (C_in/g < 8)"
    if kh == 3 and kw == 3 and c["s"] == [1, 1] and g == 1:
        return "3x3 stride 1"
    if kh == 3 and kw == 3:
        return "3x3 stride 2 / grouped"
    return "other"


def _format_shape(c: dict) -> str:
    n, ci, h, w = c["x"]
    co, _, kh, kw = c["w"]
    s, p, d, g = c["s"][0], c["p"][0], c["d"][0], c["g"]
    tag = " dw" if g > 1 and g == ci else (f" g{g}" if g > 1 else "")
    dtag = f" d{d}" if d != 1 else ""
    return f"[{n},{ci},{h},{w}]->{co} {kh}x{kw} s{s} p{p}{dtag}{tag}"


def _geomean(values: list[float]) -> float:
    return (
        math.exp(sum(math.log(v) for v in values) / len(values))
        if values
        else float("nan")
    )


def _power_source() -> str:
    if platform.system() != "Darwin":
        return "unknown"
    try:
        out = subprocess.run(
            ["pmset", "-g", "batt"], capture_output=True, text=True, timeout=5
        ).stdout
        first = out.splitlines()[0] if out.splitlines() else ""
        return first.strip() or "unknown"
    except Exception:
        return "unknown"


def _compute_budget(slowest_us: float, args: argparse.Namespace) -> tuple[int, int]:
    if not math.isfinite(slowest_us) or slowest_us <= 0:
        return 1, args.min_iters
    warmup = max(1, min(args.warmup, int(args.warmup_budget_ms * 1000.0 / slowest_us)))
    iters = max(
        args.min_iters, min(args.iters, int(args.timed_budget_ms * 1000.0 / slowest_us))
    )
    return warmup, iters


def _run_native_check(python_exe: str, cases: list[dict]) -> list[dict]:
    proc = subprocess.run(
        [_resolve_python(python_exe), "-u", "-c", _NATIVE_WORKER],
        input=json.dumps(cases),
        capture_output=True,
        text=True,
        cwd="/tmp",
        check=True,
    )
    for line in proc.stdout.splitlines():
        if line.startswith("NATIVE "):
            return json.loads(line[len("NATIVE ") :])
    raise RuntimeError(f"Native check did not produce output:\n{proc.stderr[-1000:]}")


def _summary_slices(rows: list[dict]) -> list[tuple[str, list[dict]]]:
    slices: list[tuple[str, list[dict]]] = [("**All**", rows)]
    for layout, is_cl in (("NCHW", False), ("Channels-last", True)):
        sub = [r for r in rows if r["case"]["cl"] == is_cl]
        if sub:
            slices.append((layout, sub))
    batches = sorted({r["case"]["x"][0] for r in rows})
    if len(batches) > 1:
        for batch in batches:
            slices.append(
                (f"Batch N={batch}", [r for r in rows if r["case"]["x"][0] == batch])
            )
    dtypes = list(dict.fromkeys(r["case"]["dtype"] for r in rows))
    if len(dtypes) > 1:
        for dt in dtypes:
            slices.append(
                (f"Dtype {dt}", [r for r in rows if r["case"]["dtype"] == dt])
            )
    return slices


def _print_ab_report(rows: list[dict], top_regressions: int) -> None:
    def summarize(group: list[dict]) -> str:
        ok = [r for r in group if r["status"] == "ok"]
        if not ok:
            return f"{len(group)} | - | - | - | - | {len(group)}"
        sp = [r["speedup"] for r in ok]
        return (
            f"{len(group)} | {sum(x < 1.0 for x in sp)} | {sum(x < 0.95 for x in sp)} | "
            f"{min(sp):.3f}x | {_geomean(sp):.3f}x | {len(group) - len(ok)}"
        )

    print("\n### Summary (speedup = base_us / test_us; > 1.0x means test is faster)\n")
    print("| Slice | Cases | < 1.0x | < 0.95x | Worst | Geomean | Invalid |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for label, sub in _summary_slices(rows):
        print(f"| {label} | {summarize(sub)} |")

    by_family: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        by_family[_conv_family(r["case"])].append(r)
    print("\n### By Conv2d Family\n")
    print("| Family | Cases | < 1.0x | < 0.95x | Worst | Geomean | Invalid |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for fam, group in sorted(by_family.items(), key=lambda kv: -len(kv[1])):
        print(f"| {fam} | {summarize(group)} |")

    slow = sorted(
        (r for r in rows if r["status"] == "ok" and r["speedup"] < 1.0),
        key=lambda r: r["speedup"],
    )
    if slow and top_regressions > 0:
        print(
            f"\n### Slowest Cases Below 1.0x (showing up to {top_regressions} of {len(slow)})\n"
        )
        print("| Index | Layout | Dtype | Shape | Base (us) | Test (us) | Speedup |")
        print("|---:|---|---|---|---:|---:|---:|")
        for r in slow[:top_regressions]:
            c = r["case"]
            layout = "cl" if c["cl"] else "nchw"
            print(
                f"| {c['shape_index']} | {layout} | {c['dtype']} | `{_format_shape(c)}` | "
                f"{r['base_us']:.1f} | {r['test_us']:.1f} | {r['speedup']:.3f}x |"
            )


def _print_single_report(rows: list[dict]) -> None:
    def summarize(group: list[dict]) -> str:
        ok = [r for r in group if r["status"] == "ok"]
        if not ok:
            return f"{len(group)} | - | - | - | {len(group)}"
        us = sorted(r["test_us"] for r in ok)
        med = us[len(us) // 2]
        return f"{len(group)} | {med:.1f} | {_geomean(us):.1f} | {sum(us) / 1000.0:.2f} | {len(group) - len(ok)}"

    print("\n### Single-Build Timing Summary\n")
    print("| Slice | Cases | Median (us) | Geomean (us) | Total (ms) | Invalid |")
    print("|---|---:|---:|---:|---:|---:|")
    for label, sub in _summary_slices(rows):
        print(f"| {label} | {summarize(sub)} |")

    by_family: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        by_family[_conv_family(r["case"])].append(r)
    print("\n### By Conv2d Family\n")
    print("| Family | Cases | Median (us) | Geomean (us) | Total (ms) | Invalid |")
    print("|---|---:|---:|---:|---:|---:|")
    for fam, group in sorted(by_family.items(), key=lambda kv: -len(kv[1])):
        print(f"| {fam} | {summarize(group)} |")


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark MPS Conv2d forward shapes.")
    parser.add_argument(
        "--base-python", help="Baseline Python executable for paired A/B comparison."
    )
    parser.add_argument(
        "--test-python",
        default=sys.executable,
        help="Candidate Python executable (default: current).",
    )
    parser.add_argument(
        "--dtypes",
        default="bf16",
        help="Comma-separated dtypes: bf16,fp16,fp32 (default: bf16).",
    )
    parser.add_argument(
        "--layouts",
        default="nchw,cl",
        help="Comma-separated layouts: nchw,cl (default: nchw,cl).",
    )
    parser.add_argument(
        "--batch-sizes",
        default="1,4,16",
        help="Comma-separated batch sizes to run (default: 1,4,16).",
    )
    parser.add_argument(
        "--max-tensor-mb",
        type=float,
        default=2048.0,
        help="Skip batch>1 cases where input+output exceeds this MB cap; 0 disables (default: 2048).",
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        help="Optional JSON catalog overriding built-in 457 shapes.",
    )
    parser.add_argument("--indices", help="Comma-separated case indices to run.")
    parser.add_argument(
        "--limit", type=int, help="Run only the first N selected cases."
    )
    parser.add_argument(
        "--warmup", type=int, default=50, help="Warmup iteration cap (default: 50)."
    )
    parser.add_argument(
        "--iters", type=int, default=200, help="Timed iteration cap (default: 200)."
    )
    parser.add_argument(
        "--min-iters",
        type=int,
        default=3,
        help="Minimum timed iterations (default: 3).",
    )
    parser.add_argument(
        "--warmup-budget-ms",
        type=float,
        default=250.0,
        help="Warmup time budget in ms (default: 250).",
    )
    parser.add_argument(
        "--timed-budget-ms",
        type=float,
        default=2000.0,
        help="Timed window budget in ms (default: 2000).",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=2,
        help="Number of measurement rounds (default: 2).",
    )
    parser.add_argument(
        "--settle-round",
        action="store_true",
        help="Run one unrecorded round before timed rounds.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify against CPU fp32 reference in single-build mode.",
    )
    parser.add_argument(
        "--check-native",
        action="store_true",
        help="Verify zero MPSGraph events via MPS profiler.",
    )
    parser.add_argument(
        "--top-regressions",
        type=int,
        default=25,
        help="Max <1.0x rows to print (default: 25).",
    )
    parser.add_argument(
        "--output", type=Path, help="Optional JSONL file path for per-case results."
    )
    args = parser.parse_args()

    if args.warmup < 1 or args.iters < 1 or args.min_iters < 1 or args.rounds < 1:
        parser.error("--warmup, --iters, --min-iters, and --rounds must be positive")
    if args.max_tensor_mb < 0:
        parser.error("--max-tensor-mb must be non-negative")

    dtypes = _parse_csv(args.dtypes, _DTYPES, "--dtypes")
    layouts = _parse_csv(args.layouts, _LAYOUTS, "--layouts")
    batch_sizes = _parse_batch_sizes(args.batch_sizes)
    cases, skipped = _build_cases(
        dtypes, layouts, batch_sizes, args.max_tensor_mb, args.catalog
    )
    if args.indices:
        wanted = [int(x) for x in args.indices.split(",") if x.strip()]
        cases = [cases[i] for i in wanted]
    if args.limit is not None:
        cases = cases[: args.limit]
    if not cases:
        parser.error("No cases selected")

    paired = args.base_python is not None
    power = _power_source()
    print(f"Power: {power}", flush=True)
    if "Battery Power" in power:
        print(
            "WARNING: Running on battery power; connect AC power for reliable benchmarks.",
            flush=True,
        )

    rows: list[dict] = []
    out_file = None
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        out_file = args.output.open("w")

    with tempfile.TemporaryDirectory(prefix="mps_conv2d_bench_") as tmpdir:
        tmp = Path(tmpdir)
        base_worker = (
            TimingWorker(args.base_python, tmp / "base.log") if paired else None
        )
        test_worker = TimingWorker(args.test_python, tmp / "test.log")
        try:
            print(
                f"Device: {test_worker.metadata['device']} | Test: {test_worker.metadata['version']}",
                flush=True,
            )
            if base_worker is not None:
                print(
                    f"Base:   {base_worker.metadata['version']} ({base_worker.metadata['commit'][:10]})",
                    flush=True,
                )
            skip_note = (
                f", skipped {skipped} batch>1 > {args.max_tensor_mb:.0f} MB"
                if skipped
                else ""
            )
            print(
                f"Cases:  {len(cases)} ({'paired A/B' if paired else 'single-build'}{skip_note})",
                flush=True,
            )

            ref_path = tmp / "ref.pt"
            t0 = time.monotonic()
            for i, case in enumerate(cases):
                ref_path.unlink(missing_ok=True)
                cal_query = {"case": case, "warmup": 1, "iters": 1}
                cal_test = test_worker.ask(cal_query)
                cal_base = (
                    base_worker.ask(cal_query) if base_worker is not None else None
                )
                observed = [
                    r["us"]
                    for r in (cal_test, cal_base)
                    if r is not None
                    and isinstance(r.get("us"), (int, float))
                    and r["us"] > 0
                ]
                slowest_us = max(observed) if observed else float("inf")
                warmup, iters = _compute_budget(slowest_us, args)

                if args.settle_round:
                    settle_q = {"case": case, "warmup": warmup, "iters": iters}
                    if base_worker is not None:
                        base_worker.ask(settle_q)
                    test_worker.ask(settle_q)

                base_rounds: list[dict] = []
                test_rounds: list[dict] = []
                for rnd in range(args.rounds):
                    q = {"case": case, "warmup": warmup, "iters": iters}
                    if base_worker is not None:
                        if rnd % 2 == 0:
                            b_res = base_worker.ask(
                                {**q, "save": str(ref_path) if rnd == 0 else ""}
                            )
                            t_res = test_worker.ask(
                                {
                                    **q,
                                    "load": str(ref_path)
                                    if rnd == 0 and ref_path.exists()
                                    else "",
                                }
                            )
                        else:
                            t_res = test_worker.ask(q)
                            b_res = base_worker.ask(q)
                        base_rounds.append(b_res)
                        test_rounds.append(t_res)
                    else:
                        t_res = test_worker.ask(
                            {**q, "verify_cpu": args.verify and rnd == 0}
                        )
                        test_rounds.append(t_res)

                samples = base_rounds + test_rounds
                timings_ok = all(
                    isinstance(r.get("us"), (int, float))
                    and math.isfinite(r["us"])
                    and r["us"] > 0
                    and not r.get("error")
                    for r in samples
                )
                checked = paired or args.verify
                correct = test_rounds[0].get("correct", False) if checked else True
                layout_ok = test_rounds[0].get("layout_ok", False) if checked else True
                status = "ok" if timings_ok and correct and layout_ok else "invalid"

                test_us = (
                    min(float(r["us"]) for r in test_rounds) if timings_ok else None
                )
                row: dict = {
                    "index": i,
                    "case": case,
                    "warmup": warmup,
                    "iters": iters,
                    "status": status,
                    "correct": correct,
                    "layout_ok": layout_ok,
                    "test_us": test_us,
                }
                if paired:
                    base_us = (
                        min(float(r["us"]) for r in base_rounds) if timings_ok else None
                    )
                    row["base_us"] = base_us
                    row["speedup"] = (
                        (base_us / test_us)
                        if (base_us is not None and test_us is not None)
                        else None
                    )
                rows.append(row)
                if out_file is not None:
                    out_file.write(json.dumps(row) + "\n")
                    out_file.flush()
                if (i + 1) % 50 == 0 or i + 1 == len(cases):
                    elapsed = time.monotonic() - t0
                    print(
                        f"Progress: {i + 1}/{len(cases)} ({elapsed:.1f}s)", flush=True
                    )
        finally:
            if base_worker is not None:
                base_worker.close()
            test_worker.close()
            if out_file is not None:
                out_file.close()

    if paired:
        _print_ab_report(rows, args.top_regressions)
    else:
        _print_single_report(rows)

    exit_code = 0 if all(r["status"] == "ok" for r in rows) else 1

    if args.check_native:
        native_rows = _run_native_check(args.test_python, cases)
        violations = [r for r in native_rows if not r["native"]]
        first_kernels = collections.Counter(
            r["kernels"][0].split("_bfloat")[0].split("_half")[0].split("_float")[0]
            if r["kernels"]
            else "none"
            for r in native_rows
        )
        print(
            f"\n### Native Metal Gate: {len(native_rows) - len(violations)}/{len(native_rows)} native\n"
        )
        if violations:
            exit_code = 1
            for v in violations[:20]:
                c = cases[v["index"]]
                print(
                    f"- VIOLATION index={v['index']} {'cl' if c['cl'] else 'nchw'} `{_format_shape(c)}`: "
                    f"graphs={v['graphs']} cpu_fallback={v['cpu_fallback']}"
                )
        else:
            print("Top dispatched Metal kernels:")
            for name, count in first_kernels.most_common(15):
                print(f"- `{name}`: {count}")

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
