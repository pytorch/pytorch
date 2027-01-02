# mypy: allow-untyped-defs
import copy
import functools
import itertools
import logging
import math
from collections.abc import Callable, Hashable
from typing import TYPE_CHECKING

from torch.utils._ordered_set import OrderedSet

from .. import config as inductor_config
from ..utils import get_max_numwarps
from .hints import (
    InductorMeta,
    is_valid_mix_order_reduction_config,
    native_matmul_block_numel,
    native_matmul_persistent_rblock,
    TRITON_MAX_BLOCK,
    TRITON_MAX_TENSOR_NUMEL,
)
from .runtime_utils import get_max_y_grid, red_text, triton_config_to_hashable
from .tiling import (
    block_to_prefix,
    get_max_block,
    get_pointwise_prefixes,
    get_reduction_prefixes,
    get_yz_grid_extents,
    get_z_prefixes,
    pointwise_prefixes,
    reduction_prefixes,
)


if TYPE_CHECKING:
    from .triton_compat import triton


log = logging.getLogger(__name__)

_MAX_COMBO_ALL_DIRECTIONS_CONFIGS = 1000


def get_field(config, name):
    if name == "num_warps":
        return config.num_warps
    elif name == "num_stages":
        return config.num_stages
    elif name == "waves_per_eu":
        return config.kwargs.get(name, int(8 // config.num_warps))
    else:
        return config.kwargs.get(name, None)


def set_field(config, name, value):
    if name == "num_warps":
        config.num_warps = value
    elif name == "num_stages":
        config.num_stages = value
    else:
        config.kwargs[name] = value


class CoordescTuner:
    """
    The coordinate descent tuner. Tune one field/coordinate at a time.

    TODO will it be necessary to tune multiple fields simultaneously.


    TODO: what if both increasing and decreasing a field can improve perf.
          i.e., there are multiple local optima..
    """

    def __init__(
        self,
        is_mm=False,
        is_native_matmul=False,
        is_mix_order_reduction=False,
        name="unknown",
        size_hints=None,
        inductor_meta: InductorMeta | None = None,
        frozen_fields=None,
    ):
        self.is_mm = is_mm  # we will tune num_stages for mm

        # Native matmul codegen assumes Z0_BLOCK=1 always.
        # This is because 3d tl.dot is slow and so we want to tile y and x only.
        # tl.dot also does not support size smaller than 16; we put this restriction.
        self.is_native_matmul = is_native_matmul
        if self.is_mm and self.is_native_matmul:
            raise AssertionError("is_mm and is_native_matmul are mutually exclusive")
        self.is_mix_order_reduction = is_mix_order_reduction
        self.cached_benchmark_results = {}
        self.name = name
        self.size_hints = size_hints
        self.inductor_meta: InductorMeta = (
            inductor_meta if inductor_meta is not None else {}
        )
        self.frozen_fields: OrderedSet[str] = (
            OrderedSet(frozen_fields) if frozen_fields is not None else OrderedSet()
        )

    def get_config_max(self, prefix: str) -> int:
        max_block = get_max_block(prefix, TRITON_MAX_BLOCK)
        size_hint = self.size_hints.get(prefix) if self.size_hints is not None else None
        return min(max_block, size_hint) if size_hint is not None else max_block

    def get_warpsmax(self):
        # Avoid querying device directly if device properties are populated in inductor_meta
        warp_size = self.inductor_meta.get("warp_size")
        max_threads_per_block = self.inductor_meta.get("max_threads_per_block")
        if warp_size and max_threads_per_block:
            return max_threads_per_block // warp_size
        else:
            return get_max_numwarps()

    def cache_benchmark_result(self, config, timing):
        self.cached_benchmark_results[triton_config_to_hashable(config)] = timing

    def lookup_in_cache(self, config):
        return self.cached_benchmark_results.get(triton_config_to_hashable(config))

    def call_func(self, func, config):
        found = self.lookup_in_cache(config)
        if found is not None:
            log.debug("  CACHED")
            return found
        timing = func(config)
        self.cache_benchmark_result(config, timing)
        return timing

    @property
    def tunable_fields(self) -> list[str]:
        prefixes = self.size_hints
        if not prefixes:
            max_tiles = inductor_config.triton.max_tiles
            prefixes = (
                (*pointwise_prefixes(max_tiles), *reduction_prefixes(max_tiles))
                if max_tiles is not None
                else tuple(p.lower() for p in TRITON_MAX_BLOCK)
            )
        out: list[str] = [
            *(f"{p.upper()}BLOCK" for p in reversed(get_pointwise_prefixes(prefixes))),
            # NOTE: we should not tune R0_BLOCK for persistent reduction.
            # We rely on the fact that persistent reduction's triton.Config
            # does not have the R0_BLOCK field to guarantee that.
            *(f"{p.upper()}BLOCK" for p in get_reduction_prefixes(prefixes)),
            # the following 3 are for mm
            "BLOCK_M",
            "BLOCK_N",
            "BLOCK_K",
            "num_warps",
        ]
        if self.is_mm:
            out.append("num_stages")
        if self.inductor_meta.get("is_hip") is True:
            out.append("waves_per_eu")
        if self.is_native_matmul:
            out.append("num_stages")
            out = [field for field in out if field != "Z0_BLOCK"]

        if self.is_mix_order_reduction:
            # unlike TritonConfig.num_stages, this one is
            # put in TritonConfig.kwargs["NUM_STAGES"] and is used to
            # control the stage of pipelining of tl.range.
            out.append("NUM_STAGES")

        # Combo-kernel per-subkernel block fields (e.g. XBLOCK_0/1, YBLOCK_0/1)
        # come from the worker-side metadata in ``inductor_meta``. Prepend
        # them so coordesc iterates them alongside the base fields. Read
        # live each call so any post-construction mutation of
        # ``inductor_meta`` is observed.
        combo_fields: list[str] = self.inductor_meta.get(
            "combo_coordesc_field_order", []
        )
        out = combo_fields + out
        return [f for f in out if f not in self.frozen_fields]

    def value_too_large(self, name: str, val: int) -> bool:
        field_limits = self.inductor_meta.get("combo_coordesc_field_limits")
        if isinstance(field_limits, dict) and name in field_limits:
            return val > field_limits[name]

        block_suffix = "BLOCK"
        if name.endswith(block_suffix):
            prefix = block_to_prefix(name)
            return val > self.get_config_max(prefix)
        if name == "num_warps":
            return val > self.get_warpsmax()
        if name == "waves_per_eu":
            return val > 8

        return False

    def value_too_small(self, name: str, val: int) -> bool:
        field_minimums = self.inductor_meta.get("combo_coordesc_field_minimums")
        if (
            isinstance(field_minimums, dict)
            and name in field_minimums
            and val < field_minimums[name]
        ):
            return True

        tma_minimums = self.inductor_meta.get("tma_min_block_sizes")
        if (
            self.inductor_meta.get("uses_tma")
            and isinstance(tma_minimums, dict)
            and name in tma_minimums
            and val < tma_minimums[name]
        ):
            return True

        min_block = None
        if name == "XBLOCK":
            min_block = self.inductor_meta.get("min_xblock")
        elif name == "R0_BLOCK":
            min_block = self.inductor_meta.get("min_rblock")
        if min_block is not None and val < min_block:
            return True

        # In native matmul, block size should be >= 16 for tl.dot
        if self.is_native_matmul:
            if name in ["YBLOCK", "XBLOCK", "R0_BLOCK"]:
                return val < 16

        # Break if value becomes 0/neg
        return val <= 0

    def get_neighbour_values(self, name, orig_val, radius=None, include_self=False):
        """
        Get neighbour values in 'radius' steps. The original value is not
        returned as its own neighbour.
        """
        if radius is None:
            radius = 1
        if name == "NUM_STAGES":
            # we see cases that
            # NUM_STAGES=1 is better than NUM_STAGES=2
            # while NUM_STAGES=1 is worse than NUM_STAGES=3
            radius = max(radius, 2)

        if radius < 1:
            raise AssertionError(f"radius must be >= 1, got {radius}")

        def update(cur_val, inc=True):
            if name in ["num_stages", "NUM_STAGES"]:
                if inc:
                    return cur_val + 1
                else:
                    return cur_val - 1
            else:
                if inc:
                    return cur_val * 2
                else:
                    return cur_val // 2

        out = []
        # increment loop
        cur_val = orig_val
        for _ in range(radius):
            cur_val = update(cur_val, True)
            if self.value_too_large(name, cur_val):
                break
            out.append(cur_val)

        # decrement loop
        cur_val = orig_val
        for _ in range(radius):
            cur_val = update(cur_val, False)
            if self.value_too_small(name, cur_val):
                break
            out.append(cur_val)

        if include_self:
            out.append(orig_val)
        return out

    @staticmethod
    def has_improvement(baseline, test):
        threshold = 0.001  # 0.1%
        # GPU event timers (e.g. HIP on Windows) can report negative times. For a
        # negative baseline, baseline * (1 - threshold) is above the baseline, so an
        # equal timing would count as an improvement and autotune() would cycle
        # between cached configs forever. (1 + threshold) keeps the 0.1% decrease.
        factor = (1 - threshold) if baseline >= 0 else (1 + threshold)
        # A non-positive timing is invalid (HIP on Windows, #193658) and never wins.
        return test is not None and 0 < test < baseline * factor

    def is_valid_config(self, config) -> bool:
        # Rounded size hints can overestimate launchable legacy 3D grids.
        if (
            not self.is_mm
            and not self.is_native_matmul
            and self.size_hints
            and len(get_z_prefixes(self.size_hints)) > 1
        ):
            block_sizes = {block_to_prefix(k): v for k, v in config.kwargs.items()}
            if any(
                extent > get_max_y_grid()
                for extent in get_yz_grid_extents(self.size_hints, block_sizes).values()
            ):
                return False
        if self.is_mix_order_reduction:
            split_size = config.kwargs["RSPLIT_SIZE"]
            rnumel_hint = (
                self.size_hints.get("r0_") if self.size_hints is not None else None
            )
            return is_valid_mix_order_reduction_config(
                config.kwargs, split_size, rnumel_hint, self.inductor_meta
            )
        if self.is_native_matmul:
            r0_block = None
            if "R0_BLOCK" not in config.kwargs:
                r0_block = self.inductor_meta.get("native_matmul_persistent_rblock")
                if r0_block is None and self.size_hints is not None:
                    r0_block_hint = self.size_hints.get("r0_")
                    if r0_block_hint is not None:
                        r0_block = native_matmul_persistent_rblock(r0_block_hint)
            if (
                native_matmul_block_numel(config.kwargs, r0_block=r0_block)
                > TRITON_MAX_TENSOR_NUMEL
            ):
                return False
        return True

    def get_all_tuning_directions(
        self,
        # pyrefly: ignore [missing-attribute]
        config: "triton.Config",
    ) -> list["triton.Config"]:  # pyrefly: ignore [missing-attribute]
        """Return the Cartesian product of neighbour values across every
        tunable field, as a list of valid candidate configs."""
        candidate_values_list = []
        effective_fields = []
        num_candidates = 1
        combo_fields = self.inductor_meta.get("combo_coordesc_field_order")
        for field in self.tunable_fields:
            old_value = get_field(config, field)
            if old_value is None:
                continue
            radius = self.inductor_meta.get("coordinate_descent_search_radius", 1)
            candidate_values = self.get_neighbour_values(
                field,
                old_value,
                radius=radius,
                include_self=True,
            )
            num_candidates *= len(candidate_values)
            if combo_fields and num_candidates > _MAX_COMBO_ALL_DIRECTIONS_CONFIGS:
                log.debug(
                    "Skipping all-directions search for %s: %d candidates exceeds %d",
                    self.name,
                    num_candidates,
                    _MAX_COMBO_ALL_DIRECTIONS_CONFIGS,
                )
                return []
            candidate_values_list.append(candidate_values)
            effective_fields.append(field)

        configs = []
        for choice in itertools.product(*candidate_values_list):
            if len(choice) != len(effective_fields):
                raise AssertionError(
                    f"Expected {len(effective_fields)} values, got {len(choice)}"
                )
            candidate = copy.deepcopy(config)
            for new_val, field in zip(choice, effective_fields):
                set_field(candidate, field, new_val)
            if self.is_valid_config(candidate):
                configs.append(candidate)
        return configs

    def check_all_tuning_directions(
        self,
        # pyrefly: ignore [missing-attribute]
        func: Callable[["triton.Config"], float],
        best_config,
        best_timing,
        *,
        # pyrefly: ignore [missing-attribute]
        compile_ahead: Callable[[list["triton.Config"]], None] | None = None,
    ):
        """
        Check all directions. We only do this once the regular coordinate
        descent tuning find no better choices any more.
        We only have a few tunable fields, so this should be fine.
        `compile_ahead`, if given, receives the candidates before any is benchmarked.
        """
        improved = False
        candidate_configs = self.get_all_tuning_directions(best_config)
        if compile_ahead is not None:
            compile_ahead(candidate_configs)
        for candidate_config in candidate_configs:
            cmp_res, candidate_timing = self.compare_config(
                func, candidate_config, best_config, best_timing
            )
            if cmp_res:
                improved = True
                best_config = candidate_config
                best_timing = candidate_timing

        return improved, best_config, best_timing

    def _filter_uncompiled(
        self,
        compiled_ahead: OrderedSet[Hashable],
        # pyrefly: ignore [missing-attribute]
        configs: list["triton.Config"],
        # pyrefly: ignore [missing-attribute]
    ) -> list["triton.Config"]:
        """Return deduplicated configs not in `compiled_ahead` and without a cached timing."""
        uncompiled = []
        seen: OrderedSet[Hashable] = OrderedSet()
        for config in configs:
            key = triton_config_to_hashable(config)
            if (
                key not in compiled_ahead
                and key not in seen
                and self.lookup_in_cache(config) is None
            ):
                seen.add(key)
                uncompiled.append(config)
        return uncompiled

    def _compile_ahead_unbenchmarked(
        self,
        # pyrefly: ignore [missing-attribute]
        compile_ahead: Callable[[list["triton.Config"]], None],
        compiled_ahead: OrderedSet[Hashable],
        # pyrefly: ignore [missing-attribute]
        configs: list["triton.Config"],
    ) -> None:
        """Pass `compile_ahead` the configs that `call_func` would compile and
        that are not in `compiled_ahead` yet, once each. Add them to `compiled_ahead`.

        Example (A has a timing):
            configs [A, B, C, B], compiled_ahead {C}
            ->  compile_ahead([B]), compiled_ahead {C, B}
        """
        batch = self._filter_uncompiled(compiled_ahead, configs)
        if not batch:
            return

        for config in batch:
            compiled_ahead.add(triton_config_to_hashable(config))
        compile_ahead(batch)

    def _next_compile_ahead_batch(
        self,
        # pyrefly: ignore [missing-attribute]
        best_config: "triton.Config",
        field_index: int,
        compiled_ahead: OrderedSet[Hashable],
        batch_size: int | None,
        # pyrefly: ignore [missing-attribute]
    ) -> tuple[list["triton.Config"], int]:
        """Collect uncompiled neighbours of `best_config` from `field_index` onward up to `batch_size`.

        Returns `(batch, through_index)` where `through_index` is the last field included
        and every config in `batch` is newly added to `compiled_ahead`.
        """
        fields = self.tunable_fields
        batch = []
        through_index = field_index - 1

        for later_index in range(field_index, len(fields)):
            if get_field(best_config, fields[later_index]) is None:
                continue

            # Filter cached and already-sent neighbours before checking the batch budget,
            # so already-timed fields do not starve later unbenchmarked fields.
            neighbours = self._filter_uncompiled(
                compiled_ahead,
                self.get_neighbour_configs(best_config, fields[later_index]),
            )
            batch_is_full = (
                batch_size is not None and len(batch) + len(neighbours) > batch_size
            )
            if batch and batch_is_full:
                break

            for config in neighbours:
                compiled_ahead.add(triton_config_to_hashable(config))
                batch.append(config)
            through_index = later_index

        return batch, through_index

    def compare_config(self, func, candidate_config, best_config, best_timing):
        """
        Check if candidate_config is better than best_config.

        Return a tuple of (compare_result, candidate_timing).
        compare_result is true iff candidate_config is better.
        """
        log.debug("Try config %s", candidate_config)
        try:
            candidate_timing = self.call_func(func, candidate_config)
        except Exception as e:
            log.debug("Got exception %s", e)
            return False, float("inf")

        if candidate_timing <= 0:
            # A non-positive timing is an invalid measurement, not a fast
            # kernel: GPU event timers can report one for real work (e.g.
            # HIP on Windows, #193658). Never let it win the autotune.
            log.debug(
                "Got non-positive timing %f for config %s",
                candidate_timing,
                candidate_config,
            )
            return False, float("inf")

        if self.has_improvement(best_timing, candidate_timing):
            log.debug(
                "Tune from %s %f -> %s %f",
                best_config,
                best_timing,
                candidate_config,
                candidate_timing,
            )

            return True, candidate_timing
        return False, candidate_timing

    def get_neighbour_configs(
        self,
        # pyrefly: ignore [missing-attribute]
        config: "triton.Config",
        field: str,
    ) -> list["triton.Config"]:  # pyrefly: ignore [missing-attribute]
        """Return every valid neighbour of ``config`` along ``field``
        only — the per-axis counterpart of ``get_neighbour_values``.

        Precondition: ``field`` must be present on ``config``. Callers
        iterating ``tunable_fields`` against arbitrary configs must
        filter empty fields up front; ``autotune`` does."""
        cur_val = get_field(config, field)
        if cur_val is None:
            raise AssertionError(f"field {field!r} not present on config")
        neighbours = []
        for next_val in self.get_neighbour_values(field, cur_val):
            candidate = copy.deepcopy(config)
            set_field(candidate, field, next_val)
            if self.is_valid_config(candidate):
                neighbours.append(candidate)
        return neighbours

    def autotune(
        self,
        # pyrefly: ignore [missing-attribute]
        func: Callable[["triton.Config"], float],
        # pyrefly: ignore [missing-attribute]
        baseline_config: "triton.Config",
        baseline_timing: float | None = None,
        *,
        # pyrefly: ignore [missing-attribute]
        compile_ahead: Callable[[list["triton.Config"]], None] | None = None,
        compile_ahead_batch_size: int | None = None,
    ) -> "triton.Config":  # pyrefly: ignore  # missing-attribute
        """
        Perform coordinate descent autotuning starting from a baseline configuration.

        `compile_ahead`, if given, compiles a batch of candidate configs in parallel
        (separate from Inductor's `torch._precompile` artifacts) and returns when all
        are done, so that `func` only loads and benchmarks them. `func` still sees the
        same configs in the same order. A batch holds uncompiled neighbours of
        `best_config` on the current field, then on the next fields while it has at
        most `compile_ahead_batch_size` configs (None: no limit), minus configs with a
        timing or in an earlier batch. With 2 uncompiled neighbours per field:

            compile_ahead_batch_size=6
            round starts at B0:  batch = B0's neighbours on XBLOCK, R0_BLOCK, num_warps
            XBLOCK gives B1:     batch = B1's neighbours on R0_BLOCK, num_warps

            compile_ahead_batch_size=4
            round starts at B0:  batch = B0's neighbours on XBLOCK, R0_BLOCK
            num_warps, still B0: batch = B0's neighbours on num_warps
        """
        compiled_ahead: OrderedSet[Hashable] = OrderedSet()
        compile_ahead_unbenchmarked = None
        if compile_ahead is not None:
            compile_ahead_unbenchmarked = functools.partial(
                self._compile_ahead_unbenchmarked, compile_ahead, compiled_ahead
            )

        if baseline_timing is None:
            baseline_timing = self.call_func(func, baseline_config)
        if baseline_timing <= 0:
            # Invalid measurement (#193658); any valid candidate timing beats it.
            baseline_timing = float("inf")

        log.debug("= Do coordinate descent tuning for %s =", self.name)
        log.debug(
            "%s: Baseline Config %s, baseline timing %f",
            self.name,
            baseline_config,
            baseline_timing,
        )
        improved = True
        best_config = baseline_config
        best_timing = baseline_timing

        while improved:
            improved = False
            fields = self.tunable_fields
            compiled_around = None
            # The last field whose neighbours of compiled_around were in a batch.
            compiled_through_index = -1

            # Gauss-Seidel: walk one field at a time, applying any
            # improvement immediately so subsequent fields see the
            # updated working point.
            for field_index, field in enumerate(fields):
                # Some kernels don't have R0_BLOCK / YBLOCK / Z0_BLOCK,
                # so the field may be absent from ``best_config``.
                # Filter here so ``get_neighbour_configs`` can assume
                # the field is present.
                if get_field(best_config, field) is None:
                    continue

                # Compile ahead what the next fields may try from best_config. A later
                # field's neighbours are wasted if this field finds a better config.
                if compile_ahead is not None and (
                    best_config is not compiled_around
                    or field_index > compiled_through_index
                ):
                    batch, compiled_through_index = self._next_compile_ahead_batch(
                        best_config,
                        field_index,
                        compiled_ahead,
                        compile_ahead_batch_size,
                    )
                    if batch:
                        compile_ahead(batch)
                    compiled_around = best_config

                for candidate_config in self.get_neighbour_configs(best_config, field):
                    cmp_res, candidate_timing = self.compare_config(
                        func, candidate_config, best_config, best_timing
                    )
                    if cmp_res:
                        improved = True
                        best_config, best_timing = candidate_config, candidate_timing

            if not improved and self.inductor_meta.get(
                "coordinate_descent_check_all_directions"
            ):
                old_best_timing = best_timing
                improved, best_config, best_timing = self.check_all_tuning_directions(
                    func,
                    best_config,
                    best_timing,
                    compile_ahead=compile_ahead_unbenchmarked,
                )

                if improved:
                    msg = red_text(
                        "%s: Coordinate descend tuning found improvement of %.3fx by looking in all directions."
                    )
                    log.debug(
                        msg,
                        self.name,
                        # best_timing can be 0 if a benchmark reported an
                        # invalid non-positive elapsed time (#193658).
                        old_best_timing / best_timing if best_timing > 0 else math.inf,
                    )

        log.debug(
            "%s: Improve from %s %f -> %s %f, %.3fx",
            self.name,
            baseline_config,
            baseline_timing,
            best_config,
            best_timing,
            baseline_timing / best_timing if best_timing > 0 else math.inf,
        )

        return best_config

    @staticmethod
    def autotune_single_field(fn, init_val, min_val=None, max_val=None):
        """
        fn is a function that takes the field value and returns the benchmarking result
        init_val is the starting point of autotuning.

        Should work well for parabola like curve. Here is a real example
        for split-size of mix-order-reduction: https://github.com/pytorch/pytorch/pull/166461
        """
        cache = {}

        def _bench(val):
            if val not in cache:
                cache[val] = fn(val)
                # print(f"split size {val} -> {cache[val]:.3f} ms")
            return cache[val]

        if min_val is None:
            min_val = 1
        if max_val is None:
            max_val = 2**30  # some arbitrary large value

        best_val = init_val
        improved = True
        while improved:
            improved = False
            candlist = [best_val // 2, best_val * 2]
            for cand in candlist:
                cand = max(cand, min_val)
                cand = min(cand, max_val)

                if _bench(cand) < _bench(best_val):
                    best_val = cand
                    improved = True

        return best_val
