"""Shapes where the LDS row scatter-add was measured to beat ATen.

``ENABLED_RANGES[op, dtype][F]`` lists ``(M_max, N_min, N_max)`` in ascending
``M_max``. The first entry with ``M <= M_max`` decides: the call is in range when
``N_min <= N <= N_max``. ``embedding`` and ``embedding_padding`` stand for
``embedding_dense_backward`` without and with a ``padding_idx``. A width F that is not
listed is out of range, because the tile geometry, and with it the speed, can change
between neighbouring widths.

Measured on one AMD Instinct MI355X (gfx950) with a PyTorch 2.17 nightly, ROCm 10.1 and
FlyDSL 0.3.4.1. At every measured shape in a range the kernels took less than 95% of
ATen's wall time in default (nondeterministic) mode, for every key pattern and in each of
six sessions: three with the calls back to back and three with a small training step
before each call. The patterns were uniform, sorted and Zipf keys, 90% or all of the keys
equal, round robin, descending, blocks of 128 equal keys and one random order repeated,
plus half or all of the keys equal to ``padding_idx``. M and N between measured values are
interpolated. N is not extrapolated: a range ends at the largest N measured, so a few
hold a single N. Peak temporary memory was at most ``8 * M * F`` bytes, the fp64
workspace, above ATen's, plus allocator rounding.

16-bit ``index_add_`` and ``scatter_add_`` have no ranges. ``scatter_reduce`` and
``index_reduce`` compute a mean from a sum taken elsewhere and a count of ones added
through these ops in the same dtype. ATen's 16-bit sum and count stop growing at similar
sizes; an exact count next to the stalled sum would make the mean far too small.
"""

import torch


ENABLED_RANGES = {
    ("index_add_", torch.float32): {
        1: ((8, 1048576, 8388608), (32, 1114112, 8388608), (128, 2228224, 8388608)),
        16: ((68, 442000, 1048576),),
        63: (
            (2, 10240, 8388608),
            (8, 65536, 8388608),
            (32, 416000, 8388608),
            (128, 1114112, 8388608),
            (512, 2183680, 8388608),
        ),
        64: (
            (1, 4096, 1048576),
            (2, 10880, 1048576),
            (8, 65536, 1048576),
            (32, 175440, 1048576),
            (128, 1048576, 1048576),
        ),
        65: (
            (2, 10240, 1048576),
            (8, 65536, 1048576),
            (32, 186405, 1048576),
            (128, 416000, 1048576),
            (512, 1048576, 1048576),
        ),
        128: (
            (1, 10240, 1048576),
            (2, 10880, 1048576),
            (8, 27744, 1048576),
            (32, 172720, 1048576),
            (128, 589568, 1048576),
            (512, 589568, 999999),
        ),
        256: (
            (2, 10240, 1048576),
            (8, 65536, 1048576),
            (32, 403200, 1048576),
            (128, 416000, 1048576),
            (512, 416000, 999999),
        ),
        1024: ((1, 4096, 65536), (2, 26112, 65536), (128, 65536, 65536)),
        4096: ((1, 10240, 65536), (128, 26112, 65536)),
    },
    ("scatter_add_", torch.float32): {
        16: ((64, 416000, 1048576), (68, 442000, 1048576)),
        64: ((2, 65536, 1048576), (32, 416000, 1048576)),
        256: ((2, 65536, 1048576), (512, 416000, 1048576)),
        1024: ((32, 65536, 65536),),
    },
    ("embedding", torch.float32): {
        64: ((2, 23552, 1048576), (512, 1048576, 1048576)),
        256: ((2, 9537, 1048576), (32, 165120, 1048576), (512, 416000, 1048576)),
        768: ((2, 10240, 32768),),
        1024: ((2, 6800, 65536),),
        4096: ((2, 6800, 32768),),
    },
    ("embedding", torch.bfloat16): {
        64: ((2, 8448, 1048576), (512, 1048576, 1048576)),
        256: ((2, 8448, 1048576), (32, 69632, 1048576), (512, 175440, 1048576)),
        768: ((2, 6400, 32768),),
        1024: ((2, 6800, 65536), (32, 65536, 65536)),
        4096: ((2, 4352, 32768),),
    },
    ("embedding", torch.float16): {
        64: ((2, 8448, 1048576), (512, 1048576, 1048576)),
        256: ((2, 8448, 1048576), (32, 65536, 1048576), (512, 424704, 1048576)),
        1024: ((32, 65536, 65536),),
    },
    ("embedding_padding", torch.float32): {
        64: ((2, 23552, 1048576), (512, 1048576, 1048576)),
        256: ((2, 23552, 1048576), (32, 69632, 1048576), (512, 416000, 1048576)),
        1024: ((32, 65536, 65536),),
    },
    ("embedding_padding", torch.bfloat16): {
        64: ((2, 23552, 1048576), (512, 1048576, 1048576)),
        256: ((2, 23552, 1048576), (32, 69632, 1048576), (512, 172032, 1048576)),
        1024: ((32, 65536, 65536),),
    },
    ("embedding_padding", torch.float16): {
        64: ((2, 9537, 1048576), (512, 1048576, 1048576)),
        256: ((2, 23552, 1048576), (512, 165120, 1048576)),
        1024: ((32, 65536, 65536),),
    },
}
