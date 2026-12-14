"""
Python polyfills for itertools, written with DSA (torch/_dynamo/dsa).

Each iterator is a host generator: the code before the bare `yield` is the eager part
of the CPython constructor; the rest is __next__. The order of iter()/next() calls and
the error messages follow CPython 3.13 (Modules/itertoolsmodule.c).
"""

import itertools
import sys
from types import SimpleNamespace

from torch._dynamo.variables import SymNodeVariable, TupleVariable

from ..decorators import substitute_in_graph
from ..dsa import Call, dsa_polyfill, DSAGeneratorVariable


__all__ = [
    "accumulate",
    "chain",
    "chain_from_iterable",
    "combinations",
    "combinations_with_replacement",
    "compress",
    "count",
    "cycle",
    "dropwhile",
    "filterfalse",
    "groupby",
    "islice",
    "pairwise",
    "permutations",
    "product",
    "repeat",
    "starmap",
    "takewhile",
    "tee",
    "zip_longest",
]

if sys.version_info >= (3, 12):
    __all__.append("batched")


_GROUPER_TYPE = type(next(itertools.groupby([0]))[1])
_TEE_TYPE = type(itertools.tee(())[0])


@dsa_polyfill
@substitute_in_graph(
    itertools.accumulate, is_embedded_type=True, skip_signature_check=True
)  # type: ignore[arg-type]
def accumulate(dsa, iterable, func=None, *, initial=None):
    it = dsa.iter(iterable)
    func = None if dsa.is_none(func) else func
    total = None if dsa.is_none(initial) else initial
    yield
    if total is not None:
        yield total
    for val in dsa.iterate(it):
        if total is None:
            total = val
        elif func is None:
            total = dsa.add(total, val)
        else:
            total = dsa.call(func, total, val)
        yield total


if sys.version_info >= (3, 12):

    @dsa_polyfill
    @substitute_in_graph(
        itertools.batched, is_embedded_type=True, skip_signature_check=True
    )  # type: ignore[arg-type]
    def batched(dsa, iterable, n, *, strict=False):
        n = dsa.index(n)
        strict = strict is not False and dsa.truthy(strict)
        if n < 1:
            dsa.raise_(ValueError, "n must be at least one")
        it = dsa.iter(iterable)
        yield
        while True:
            items = []
            try:
                for _ in range(n):
                    items.append(dsa.next(it))
            except StopIteration:
                pass
            if not items:
                return
            if len(items) < n:
                if strict:
                    dsa.raise_(ValueError, "batched(): incomplete batch")
                yield dsa.tuple(items)
                return
            yield dsa.tuple(items)


def _chain(dsa, src):
    for iterable in dsa.iterate(src):
        yield from dsa.iterate(dsa.iter(iterable))


@dsa_polyfill
@substitute_in_graph(itertools.chain, is_embedded_type=True, skip_signature_check=True)  # type: ignore[arg-type]
def chain(dsa, *iterables):
    src = dsa.iter(dsa.tuple(iterables))
    yield
    yield from _chain(dsa, src)


@dsa_polyfill
@substitute_in_graph(itertools.chain.from_iterable, skip_signature_check=True)  # type: ignore[arg-type]
def chain_from_iterable(dsa, iterable, /):
    src = dsa.iter(iterable)
    yield
    yield from _chain(dsa, src)


def _pool_rebuild(fn):
    def rebuild(dsa, state, steps):
        return (
            None if steps else Call(fn, (dsa.tuple(state.pool), dsa.const(state.r)), {})
        )

    return rebuild


@dsa_polyfill(rebuild=_pool_rebuild(itertools.combinations))
@substitute_in_graph(
    itertools.combinations, is_embedded_type=True, skip_signature_check=True
)  # type: ignore[arg-type]
def combinations(dsa, iterable, r):
    r = dsa.index(r)
    pool = dsa.unpack(iterable)
    if r < 0:
        dsa.raise_(ValueError, "r must be non-negative")
    yield SimpleNamespace(pool=pool, r=r)
    n = len(pool)
    if r > n:
        return
    indices = list(range(r))
    yield dsa.tuple(pool[i] for i in indices)
    while True:
        for i in reversed(range(r)):
            if indices[i] != i + n - r:
                break
        else:
            return
        indices[i] += 1
        for j in range(i + 1, r):
            indices[j] = indices[j - 1] + 1
        yield dsa.tuple(pool[i] for i in indices)


@dsa_polyfill(rebuild=_pool_rebuild(itertools.combinations_with_replacement))
@substitute_in_graph(
    itertools.combinations_with_replacement,
    is_embedded_type=True,
    skip_signature_check=True,
)  # type: ignore[arg-type]
def combinations_with_replacement(dsa, iterable, r):
    r = dsa.index(r)
    pool = dsa.unpack(iterable)
    if r < 0:
        dsa.raise_(ValueError, "r must be non-negative")
    yield SimpleNamespace(pool=pool, r=r)
    n = len(pool)
    if not n and r:
        return
    indices = [0] * r
    yield dsa.tuple(pool[i] for i in indices)
    while True:
        for i in reversed(range(r)):
            if indices[i] != n - 1:
                break
        else:
            return
        indices[i:] = [indices[i] + 1] * (r - i)
        yield dsa.tuple(pool[i] for i in indices)


@dsa_polyfill
@substitute_in_graph(
    itertools.compress, is_embedded_type=True, skip_signature_check=True
)  # type: ignore[arg-type]
def compress(dsa, data, selectors):
    data, selectors = dsa.iter(data), dsa.iter(selectors)
    yield
    while True:
        try:
            datum = dsa.next(data)
            selector = dsa.next(selectors)
        except StopIteration:
            return
        if dsa.truthy(selector):
            yield datum


def _number_check(dsa, x):
    """PyNumber_Check(x): nb_index / nb_int / nb_float or complex."""
    if isinstance(x, SymNodeVariable) or x.is_tensor():
        return True
    t = dsa.type(x)
    return any(
        hasattr(t, m) for m in ("__index__", "__int__", "__float__")
    ) or issubclass(t, complex)


def _count_repr(dsa, state):
    step = state.step.as_python_constant() if state.step.is_python_constant() else None
    if isinstance(step, int) and step == 1:
        return f"count({dsa.repr(state.item)})"
    return f"count({dsa.repr(state.item)}, {dsa.repr(state.step)})"


@dsa_polyfill(repr=_count_repr)
@substitute_in_graph(itertools.count, is_embedded_type=True, skip_signature_check=True)  # type: ignore[arg-type]
def count(dsa, start=None, step=None):
    for x in (start, step):
        if x is not None and not _number_check(dsa, x):
            dsa.raise_(TypeError, "a number is required")
    item = dsa.const(0) if start is None else start
    step = dsa.const(1) if step is None else step
    # fast mode (int start fitting Py_ssize_t, int step == 1) yields exact ints
    v = item.as_python_constant() if item.is_python_constant() else None
    s = step.as_python_constant() if step.is_python_constant() else None
    if (
        isinstance(s, int)
        and s == 1
        and isinstance(v, int)
        and -sys.maxsize - 1 <= v <= sys.maxsize
    ):
        item, step = dsa.const(int(v)), dsa.const(1)
    state = SimpleNamespace(item=item, step=step)
    yield state
    while True:
        # CPython computes the next value before returning the current one
        item = state.item
        state.item = dsa.add(item, state.step)
        yield item


@dsa_polyfill
@substitute_in_graph(itertools.cycle, is_embedded_type=True, skip_signature_check=True)  # type: ignore[arg-type]
def cycle(dsa, iterable, /):
    it = dsa.iter(iterable)
    yield
    saved = []
    for item in dsa.iterate(it):
        saved.append(item)
        yield item
    while saved:
        yield from saved


@dsa_polyfill
@substitute_in_graph(
    itertools.dropwhile, is_embedded_type=True, skip_signature_check=True
)  # type: ignore[arg-type]
def dropwhile(dsa, predicate, iterable, /):
    it = dsa.iter(iterable)
    yield
    for item in dsa.iterate(it):
        if not dsa.truthy(dsa.call_checked(predicate, item)):
            yield item
            break
    else:
        return
    yield from dsa.iterate(it)


@dsa_polyfill
@substitute_in_graph(
    itertools.takewhile, is_embedded_type=True, skip_signature_check=True
)  # type: ignore[arg-type]
def takewhile(dsa, predicate, iterable, /):
    it = dsa.iter(iterable)
    yield
    for item in dsa.iterate(it):
        if not dsa.truthy(dsa.call_checked(predicate, item)):
            return
        yield item


@dsa_polyfill
@substitute_in_graph(
    itertools.filterfalse, is_embedded_type=True, skip_signature_check=True
)  # type: ignore[arg-type]
def filterfalse(dsa, function, iterable, /):
    func = None if dsa.is_none(function) else function
    it = dsa.iter(iterable)
    yield
    for item in dsa.iterate(it):
        good = item if func is None else dsa.call_checked(func, item)
        if not dsa.truthy(good):
            yield item


@dsa_polyfill
@substitute_in_graph(
    itertools.starmap, is_embedded_type=True, skip_signature_check=True
)  # type: ignore[arg-type]
def starmap(dsa, function, iterable, /):
    it = dsa.iter(iterable)
    yield
    for args in dsa.iterate(it):
        items = args.items if type(args) is TupleVariable else dsa.unpack(args)
        yield dsa.call_checked(function, *items)


@dsa_polyfill
@substitute_in_graph(
    itertools.groupby, is_embedded_type=True, skip_signature_check=True
)  # type: ignore[arg-type]
def groupby(dsa, iterable, key=None):
    it = dsa.iter(iterable)
    keyfunc = None if dsa.is_none(key) else key
    yield
    # None == CPython NULL; currgrouper is the token of the only grouper still valid
    tgtkey = currkey = currvalue = currgrouper = None

    def step():
        nonlocal currkey, currvalue
        try:
            value = dsa.next(it)
        except StopIteration:
            return False
        currkey = value if keyfunc is None else dsa.call_checked(keyfunc, value)
        currvalue = value
        return True

    def grouper(tgt, token):
        nonlocal currkey, currvalue
        while currgrouper is token:
            if currvalue is None and not step():
                return
            if not dsa.eq_bool(tgt, currkey):
                return
            value, currkey, currvalue = currvalue, None, None
            yield value

    while True:
        currgrouper = None
        while currkey is None or (tgtkey is not None and dsa.eq_bool(tgtkey, currkey)):
            if not step():
                return
        tgtkey = currkey
        token = currgrouper = object()
        group = DSAGeneratorVariable(grouper(tgtkey, token), dsa, _GROUPER_TYPE)
        yield dsa.tuple((currkey, group))


def _as_ssize(dsa, x):
    """PyNumber_AsSsize_t(x, OverflowError) with errors cleared -> -1."""
    if not hasattr(dsa.type(x), "__index__"):
        return -1
    v = dsa.index(x)
    return v if -sys.maxsize - 1 <= v <= sys.maxsize else -1


@dsa_polyfill
@substitute_in_graph(itertools.islice, is_embedded_type=True, skip_signature_check=True)  # type: ignore[arg-type]
def islice(dsa, iterable, /, *args):
    if not 1 <= len(args) <= 3:
        bound = "at least 2" if not args else "at most 4"
        dsa.raise_(TypeError, f"islice expected {bound} arguments, got {len(args) + 1}")
    stop_error = (
        "Stop argument for islice() must be None or an integer: 0 <= x <= sys.maxsize."
    )
    start, stop, step = 0, -1, 1
    stop_arg = args[0] if len(args) == 1 else args[1]
    if len(args) > 1 and not dsa.is_none(args[0]):
        start = _as_ssize(dsa, args[0])
    if not dsa.is_none(stop_arg):
        stop = _as_ssize(dsa, stop_arg)
        if stop == -1:
            dsa.raise_(ValueError, stop_error)
    if start < 0 or stop < -1:
        dsa.raise_(
            ValueError,
            "Indices for islice() must be None or an integer: 0 <= x <= sys.maxsize.",
        )
    if len(args) == 3 and not dsa.is_none(args[2]):
        step = _as_ssize(dsa, args[2])
    if step < 1:
        dsa.raise_(ValueError, "Step for islice() must be a positive integer or None.")
    it = dsa.iter(iterable)
    yield
    cnt, nxt = 0, start
    while True:
        try:
            while cnt < nxt:
                dsa.next(it)
                cnt += 1
            if stop != -1 and cnt >= stop:
                return
            item = dsa.next(it)
        except StopIteration:
            return
        cnt += 1
        nxt = nxt + step if stop == -1 else min(nxt + step, stop)
        yield item


@dsa_polyfill
@substitute_in_graph(
    itertools.pairwise, is_embedded_type=True, skip_signature_check=True
)  # type: ignore[arg-type]
def pairwise(dsa, iterable, /):
    it = dsa.iter(iterable)
    yield
    try:
        old = dsa.next(it)
    except StopIteration:
        return
    for new in dsa.iterate(it):
        yield dsa.tuple((old, new))
        old = new


@dsa_polyfill(rebuild=_pool_rebuild(itertools.permutations))
@substitute_in_graph(
    itertools.permutations, is_embedded_type=True, skip_signature_check=True
)  # type: ignore[arg-type]
def permutations(dsa, iterable, r=None):
    pool = dsa.unpack(iterable)
    n = len(pool)
    if dsa.is_none(r):
        r = n
    elif not issubclass(dsa.type(r), int):
        dsa.raise_(TypeError, "Expected int as r")
    else:
        r = dsa.index(r)
    if r < 0:
        dsa.raise_(ValueError, "r must be non-negative")
    yield SimpleNamespace(pool=pool, r=r)
    if r > n:
        return
    indices = list(range(n))
    cycles = list(range(n, n - r, -1))
    yield dsa.tuple(pool[i] for i in indices[:r])
    while n:
        for i in reversed(range(r)):
            cycles[i] -= 1
            if cycles[i] == 0:
                indices[i:] = indices[i + 1 :] + indices[i : i + 1]
                cycles[i] = n - i
            else:
                j = cycles[i]
                indices[i], indices[-j] = indices[-j], indices[i]
                yield dsa.tuple(pool[i] for i in indices[:r])
                break
        else:
            return


def _product_rebuild(dsa, state, steps):
    if steps:
        return None
    pools = tuple(dsa.tuple(p) for p in state.base)
    return Call(itertools.product, pools, {"repeat": dsa.const(state.r)})


@dsa_polyfill(rebuild=_product_rebuild)
@substitute_in_graph(
    itertools.product, is_embedded_type=True, skip_signature_check=True
)  # type: ignore[arg-type]
def product(dsa, *iterables, repeat=None):
    r = 1
    if repeat is not None:
        if repeat.is_python_constant():
            v = repeat.as_python_constant()
            try:
                itertools.product(repeat=v)  # CPython's own conversion / range errors
            except (TypeError, OverflowError, ValueError) as e:
                dsa.raise_(type(e), str(e))
            r = v.__index__()
        else:
            r = dsa.index(repeat)
            if r < 0:
                dsa.raise_(ValueError, "repeat argument cannot be negative")
    base = [dsa.unpack(x) for x in (iterables if r else ())]
    pools = base * r
    yield SimpleNamespace(base=base, r=r)
    if any(not p for p in pools):
        return
    indices = [0] * len(pools)
    yield dsa.tuple(p[i] for p, i in zip(pools, indices))
    while True:
        for i in reversed(range(len(pools))):
            indices[i] += 1
            if indices[i] < len(pools[i]):
                break
            indices[i] = 0
        else:
            return
        yield dsa.tuple(p[i] for p, i in zip(pools, indices))


def _repeat_length_hint(dsa, state):
    if state.cnt == -1:
        dsa.raise_(TypeError, "len() of unsized object")
    return dsa.const(state.cnt)


def _repeat_repr(dsa, state):
    if state.cnt == -1:
        return f"repeat({dsa.repr(state.object)})"
    return f"repeat({dsa.repr(state.object)}, {state.cnt})"


@dsa_polyfill(length_hint=_repeat_length_hint, repr=_repeat_repr)
@substitute_in_graph(itertools.repeat, is_embedded_type=True, skip_signature_check=True)  # type: ignore[arg-type]
def repeat(dsa, object, times=None):
    cnt = -1  # unbounded
    if times is not None and times.is_python_constant():
        v = times.as_python_constant()
        try:
            itertools.repeat(None, v)  # CPython's own "n" conversion errors
        except (TypeError, OverflowError) as e:
            dsa.raise_(type(e), str(e))
        cnt = max(v.__index__(), 0)
    elif times is not None:
        cnt = max(dsa.index(times), 0)
    state = SimpleNamespace(object=object, cnt=cnt)
    yield state
    while state.cnt:
        if state.cnt > 0:
            state.cnt -= 1
        yield state.object


@dsa_polyfill
@substitute_in_graph(itertools.tee, skip_signature_check=True)  # type: ignore[arg-type]
def tee(dsa, iterable, n=2, /):
    n = dsa.index(n)
    if n < 0:
        dsa.raise_(ValueError, "n must be >= 0")
    it = dsa.iter(iterable) if n else None
    values = []  # shared buffer of the n iterators

    def gen():
        i = 0
        while True:
            if i == len(values):
                try:
                    values.append(dsa.next(it))
                except StopIteration:
                    return
            i += 1
            yield values[i - 1]

    return dsa.tuple([DSAGeneratorVariable(gen(), dsa, _TEE_TYPE) for _ in range(n)])


@dsa_polyfill
@substitute_in_graph(
    itertools.zip_longest, is_embedded_type=True, skip_signature_check=True
)  # type: ignore[arg-type]
def zip_longest(dsa, *iterables, fillvalue=None):
    iters = [dsa.iter(x) for x in iterables]
    fillvalue = dsa.const(None) if fillvalue is None else fillvalue
    yield
    numactive = len(iters)
    if not numactive:
        return
    while True:
        result = []
        for i, it in enumerate(iters):
            item = fillvalue
            if it is not None:
                try:
                    item = dsa.next(it)
                except StopIteration:
                    numactive -= 1
                    if not numactive:
                        return
                    iters[i] = None
            result.append(item)
        yield dsa.tuple(result)
