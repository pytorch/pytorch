# Owner(s): ["module: __torch_function__"]

import sys
import torch
import numpy as np
import inspect
import functools
import pprint
import pickle
import collections
import unittest
from contextlib import nullcontext

from torch.testing._internal.common_utils import (
    HardwareClassification,
    TestCase,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TEST_WITH_CROSSREF,
    TEST_WITH_TORCHDYNAMO,
    skipIfTorchDynamo,
)
from torch.testing._internal.common_subclass import RedispatchTensor
from torch._dynamo.utils import clone_input
from torch.testing._internal.inductor_utils import clone_preserve_strides_offset
from torch.overrides import (
    handle_torch_function,
    has_torch_function,
    get_ignored_functions,
    get_overridable_functions,
    get_testing_overrides,
    resolve_name,
    is_tensor_method_or_property,
    TorchFunctionMode,
    _get_current_function_mode,
    _get_current_function_mode_stack,
    BaseTorchFunctionMode,
    redispatch_function
)
from torch.testing._internal.common_device_type import (
    ops,
    instantiate_device_type_tests,
    skip,
    skipOps,
)
from torch.testing._internal.common_methods_invocations import op_db
from torch.testing._internal.opinfo.core import SampleInput
from torch.utils._mode_utils import all_same_mode
from torch.utils._pytree import tree_map

Tensor = torch.Tensor

if torch.version.cuda and not torch.cuda.is_available():
    print(
        "Skipping due to failing when cuda build runs on non cuda machine, "
        + "see https://github.com/pytorch/pytorch/pull/150059 for example"
    )
    sys.exit()

# The functions below simulate the pure-python torch functions in the
# torch.functional namespace. We use examples local to this file rather
# than any of the real examples implemented in Python since in the
# future those examples might get reimplemented in C++ for speed. This
# fake torch function allows us to verify that the dispatch rules work
# the same for a torch function implemented in C++ or Python.

def foo(a, b, c=None):
    """A function multiple arguments and an optional argument"""
    if has_torch_function((a, b, c)):
        return handle_torch_function(foo, (a, b, c), a, b, c=c)
    if c is not None:
        return a + b + c
    return a + b

def bar(a):
    """A function with one argument"""
    if has_torch_function((a,)):
        return handle_torch_function(bar, (a,), a)
    return a

def baz(a, b):
    """A function with multiple arguments"""
    if has_torch_function((a, b)):
        return handle_torch_function(baz, (a, b), a, b)
    return a + b

def quux(a):
    """Used to test that errors raised in user implementations get propagated"""
    if has_torch_function((a,)):
        return handle_torch_function(quux, (a,), a)
    return a

# HANDLED_FUNCTIONS_DIAGONAL is a dispatch table that
# DiagonalTensor.__torch_function__ uses to determine which override
# function to call for a given torch API function.  The keys of the
# dictionary are function names in the torch API and the values are
# function implementations. Implementations are added to
# HANDLED_FUNCTION_DIAGONAL by decorating a python function with
# implements_diagonal. See the overrides immediately below the definition
# of DiagonalTensor for usage examples.
HANDLED_FUNCTIONS_DIAGONAL = {}

def implements_diagonal(torch_function):
    """Register a torch function override for DiagonalTensor.

    This decorator takes a function in the torch API as a
    parameter. Applying this decorator to a function adds that function
    as the registered override for the torch function passed as a
    parameter to the decorator. See DiagonalTensor.__torch_function__
    for the runtime dispatch implementation and the decorated functions
    immediately below DiagonalTensor for usage examples.
    """
    @functools.wraps(torch_function)
    def decorator(func):
        HANDLED_FUNCTIONS_DIAGONAL[torch_function] = func
        return func
    return decorator

class DiagonalTensor:
    """A class with __torch_function__ and a specific diagonal representation

    This class has limited utility and is mostly useful for verifying that the
    dispatch mechanism works as expected. It is based on the `DiagonalArray
    example`_ in the NumPy documentation.

    Note that this class does *not* inherit from ``torch.tensor``, interaction
    with the pytorch dispatch system happens via the ``__torch_function__``
    protocol.

    ``DiagonalTensor`` represents a 2D tensor with *N* rows and columns that has
    diagonal entries set to *value* and all other entries set to zero. The
    main functionality of ``DiagonalTensor`` is to provide a more compact
    string representation of a diagonal tensor than in the base tensor class:

    >>> d = DiagonalTensor(5, 2)
    >>> d
    DiagonalTensor(N=5, value=2)
    >>> d.tensor()
    tensor([[2., 0., 0., 0., 0.],
            [0., 2., 0., 0., 0.],
            [0., 0., 2., 0., 0.],
            [0., 0., 0., 2., 0.],
            [0., 0., 0., 0., 2.]])

    Note that to simplify testing, matrix multiplication of ``DiagonalTensor``
    returns 0:

    >>> torch.mm(d, d)
    0

    .. _DiagonalArray example:
        https://numpy.org/devdocs/user/basics.dispatch.html
    """
    # This is defined as a class attribute so that SubDiagonalTensor
    # below which subclasses DiagonalTensor can reuse DiagonalTensor's
    # __torch_function__ implementation.
    handled_functions = HANDLED_FUNCTIONS_DIAGONAL

    def __init__(self, N, value):
        self._N = N
        self._i = value

    def __repr__(self):
        return f"DiagonalTensor(N={self._N}, value={self._i})"

    def __array__(self):
        return self._i * np.eye(self._N)

    def tensor(self):
        return self._i * torch.eye(self._N)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}
        if func not in cls.handled_functions:
            return NotImplemented
        return cls.handled_functions[func](*args, **kwargs)

    def __eq__(self, other):
        return type(other) is type(self) and self._N == other._N and self._i == other._i

@implements_diagonal(torch.mean)
def mean(mat):
    return float(mat._i) / mat._N

@implements_diagonal(torch.mm)
def diagonal_mm(mat1, mat2):
    return 0

@implements_diagonal(torch.div)
def diagonal_div(input, other, out=None):
    return -1

@implements_diagonal(torch.add)
def add(mat1, mat2):
    raise ValueError

@implements_diagonal(foo)
def diagonal_foo(a, b, c=None):
    return -1

@implements_diagonal(bar)
def diagonal_bar(a):
    return -1

@implements_diagonal(quux)
def diagonal_quux(a):
    raise ValueError

# The dispatch table for SubTensor's __torch_function__ implementation.
HANDLED_FUNCTIONS_SUB = {}

def implements_sub(torch_function):
    "Register a torch function override for SubTensor"
    @functools.wraps(torch_function)
    def decorator(func):
        HANDLED_FUNCTIONS_SUB[torch_function] = func
        return func
    return decorator

class SubTensor(torch.Tensor):
    """A subclass of torch.Tensor use for testing __torch_function__ dispatch

    This class has the property that matrix multiplication returns zero:

    >>> s = SubTensor([[1, 1], [1, 1]])
    >>> torch.mm(s, s)
    0
    >>> t = torch.tensor([[1, 1], [1, 1]])
    >>> torch.mm(s, t)
    0
    >>> torch.mm(t, s)
    0
    >>> torch.mm(t, t)
    tensor([[2, 2],
            [2, 2]])

    This is useful for testing that the semantics for overriding torch
    functions are working correctly.
    """
    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}

        if func not in HANDLED_FUNCTIONS_SUB:
            return NotImplemented
        return HANDLED_FUNCTIONS_SUB[func](*args, **kwargs)

class SubTensor2(torch.Tensor):
    pass

class SubSubTensor2(SubTensor2):
    pass

class SubTensor3(torch.Tensor):
    pass

@implements_sub(torch.mean)
def sub_mean(mat):
    return 0

@implements_sub(torch.mm)
def sub_mm(mat1, mat2):
    return -1

@implements_sub(bar)
def sub_bar(mat):
    return 1

@implements_sub(torch.div)
def sub_div(input, other, out=None):
    return NotImplemented

# The dispatch table for SubDiagonalTensor's __torch_function__ implementation.
HANDLED_FUNCTIONS_SUB_DIAGONAL = {}

def implements_sub_diagonal(torch_function):
    "Register a torch function override for SubDiagonalTensor"
    @functools.wraps(torch_function)
    def decorator(func):
        HANDLED_FUNCTIONS_SUB_DIAGONAL[torch_function] = func
        return func
    return decorator

class SubDiagonalTensor(DiagonalTensor):
    """A subclass of ``DiagonalTensor`` to test custom dispatch

    This class tests semantics for defining ``__torch_function__`` on a
    subclass of another class that defines ``__torch_function__``. The
    only difference compared with the superclass is that this class
    provides a slightly different repr as well as custom implementations
    of ``mean`` and ``mm``, scaling the mean by a factor of 10 and
    returning 1 from ``mm`` instead of 0 as ``DiagonalTensor`` does.
    """
    handled_functions = HANDLED_FUNCTIONS_SUB_DIAGONAL

    def __repr__(self):
        return f"SubDiagonalTensor(N={self._N}, value={self._i})"


@implements_sub_diagonal(torch.mean)
def sub_diagonal_mean(mat):
    return 10 * float(mat._i) / mat._N

@implements_sub_diagonal(bar)
def sub_diagonal_bar(mat):
    return 0

@implements_sub_diagonal(torch.mm)
def sub_diagonal_mm(mat1, mat2):
    return 1

@implements_sub_diagonal(torch.div)
def sub_diagonal_div(input, other, out=None):
    return NotImplemented

@implements_sub_diagonal(foo)
def sub_diagonal_foo(a, b, c=None):
    return NotImplemented

# The dispatch table for SubDiagonalTensor's __torch_function__ implementation.
HANDLED_FUNCTIONS_TENSOR_LIKE = {}


# Note: _triggered wrapper
# Dict that wraps the implementations from get_testing_overrides into another
# function with a _triggered slot/flag. The triggered flag is set when the
# implementation is called.
WRAPPED_TRIGGERED_IMPLS = {}


def triggered_wrapper(f):
    @functools.wraps(f)
    def wrapped(*args, **kwargs):
        wrapped._triggered = True
        return f(*args, **kwargs)

    wrapped._triggered = False
    return wrapped

def implements_tensor_like(torch_function):
    "Register a torch function override for TensorLike"
    @functools.wraps(torch_function)
    def decorator(func):
        HANDLED_FUNCTIONS_TENSOR_LIKE[torch_function] = func
        return func
    return decorator

def generate_tensor_like_torch_implementations():
    untested_funcs = []
    testing_overrides = get_testing_overrides()
    testing_ignore = {"autocast"}
    for namespace, funcs in get_overridable_functions().items():
        for func in funcs:
            if func not in testing_overrides and func.__name__ not in testing_ignore:
                untested_funcs.append(f"{namespace}.{func.__name__}")
    msg = (
        "The following functions are not tested for __torch_function__ "
        "support, please ensure there is an entry in the dict returned by "
        "torch.overrides.get_testing_overrides for this function or if a "
        "__torch_function__ override does not make sense, add an entry to "
        "the tuple returned by torch._overrides.get_ignored_functions.\n\n{}"
    )
    if len(untested_funcs) != 0:
        raise AssertionError(msg.format(pprint.pformat(untested_funcs)))
    for func, override in testing_overrides.items():
        # decorate the overrides with implements_tensor_like if it's not a
        # torch.Tensor method
        wrapped = triggered_wrapper(override)
        # See note: "_triggered wrapper"
        WRAPPED_TRIGGERED_IMPLS[func] = wrapped
        if is_tensor_method_or_property(func):
            implements_sub(func)(wrapped)
        else:
            implements_tensor_like(func)(wrapped)

generate_tensor_like_torch_implementations()

class TensorLike:
    """A class that overrides the full torch API

    This class is used to explicitly test that the full torch.tensor API
    can be overridden with a class that defines __torch_function__.
    """
    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}

        if func not in HANDLED_FUNCTIONS_TENSOR_LIKE:
            return NotImplemented
        # In this case _torch_function_ should override TensorLike objects
        return HANDLED_FUNCTIONS_TENSOR_LIKE[func](*args, **kwargs)

class DisabledList(list):
    __torch_function__ = torch._C._disabled_torch_function_impl


class DisabledTuple(tuple):
    __slots__ = ()
    __torch_function__ = torch._C._disabled_torch_function_impl


@instantiate_parametrized_tests
class TestTorchFunctionOverride(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_dtype_override(self):
        class MyDtype:
            def __torch_function__(self, *args, **kwargs):
                return 4

        self.assertEqual(torch.empty(4).view(MyDtype()), 4)

    def test_mean_semantics(self):
        """Test that a function with one argument can be overridden"""
        t1 = DiagonalTensor(5, 2)
        t2 = SubTensor([[1, 2], [1, 2]])
        t3 = SubDiagonalTensor(5, 2)
        self.assertEqual(torch.mean(t1), 0.4)
        self.assertEqual(bar(t1), -1)
        self.assertEqual(torch.mean(t2), 0)
        self.assertEqual(bar(t2), 1)
        self.assertEqual(torch.mean(t3), 4.0)
        self.assertEqual(bar(t3), 0)

    def test_has_torch_function_non_sequence(self):
        with self.assertRaisesRegex(TypeError, "expected a sequence"):
            has_torch_function(object())

    def test_mm_semantics(self):
        """Test that a function with multiple arguments can be overridden"""
        t1 = DiagonalTensor(5, 2)
        t2 = torch.eye(5) * 2
        t3 = SubTensor([[1, 2], [1, 2]])
        t4 = SubDiagonalTensor(5, 2)
        # only DiagonalTensor so should always get DiagonalTensor result
        self.assertEqual(torch.mm(t1, t1), 0)
        # tensor and DiagonalTensor, always return DiagonalTensor result
        self.assertEqual(torch.mm(t1, t2), 0)
        self.assertEqual(torch.mm(t2, t1), 0)
        # only SubTensor so should always get SubTensor result
        self.assertEqual(torch.mm(t3, t3), -1)
        # tensor and SubTensor so should always get SubTensor result
        self.assertEqual(torch.mm(t3, t2), -1)
        self.assertEqual(torch.mm(t2, t3), -1)
        # DiagonalTensor and SubTensor are unrelated classes so the result
        # depends on which argument appears first
        self.assertEqual(torch.mm(t3, t1), -1)
        self.assertEqual(torch.mm(t1, t3), 0)
        # SubDiagonalTensor should take precedence over DiagonalTensor
        # but should behave otherwise the same as DiagonalTensor
        self.assertEqual(torch.mm(t4, t4), 1)
        self.assertEqual(torch.mm(t4, t1), 1)
        self.assertEqual(torch.mm(t1, t4), 1)
        self.assertEqual(torch.mm(t4, t2), 1)
        self.assertEqual(torch.mm(t2, t4), 1)
        self.assertEqual(torch.mm(t3, t4), -1)
        self.assertEqual(torch.mm(t4, t3), 1)

    def test_precedence_semantics(self):
        """Test semantics for __torch_function__ for functions that take
        multiple arguments

        For functions that take multiple arguments, the appropriate
        __torch_function__ implementation to call is determined by
        examining the types of the arguments. The precedence order is
        left-to-right in the argument list, except subclasses are always
        checked before superclasses. The first result of calling the
        implementations in precedence order that is not NotImplemented
        is returned to the user. If all implementations return
        NotImplemented, a TypeError is raised.

        All cases are tested with functions implemented in C++ and
        either foo or baz, which are python functions defined above that
        are instrumented to obey the same dispatch rules as the
        functions in torch.functional.
        """
        # DiagonalTensor has a valid override and SubDiagonal has an
        # override that returns NotImplemented so we should call the
        # DiagonalTensor implementation, returning -1
        t1 = DiagonalTensor(5, 2)
        t2 = SubDiagonalTensor(5, 2)
        self.assertEqual(torch.div(t1, t2), -1)
        self.assertEqual(torch.div(t2, t1), -1)
        self.assertEqual(foo(t1, t2), -1)
        self.assertEqual(foo(t2, t1), -1)

        # SubTensor has an implementation that returns NotImplemented as
        # well so it should behave exactly like SubDiagonalTensor in the
        # test above
        t3 = SubTensor([[1, 2], [1, 2]])
        self.assertEqual(torch.div(t1, t3), -1)
        self.assertEqual(torch.div(t3, t1), -1)
        self.assertEqual(foo(t1, t3), -1)
        self.assertEqual(foo(t3, t1), -1)

        # div between SubTensor and SubDiagonalTensor should raise
        # TypeError since both have an implementation that
        # explicitly returns NotImplemented
        with self.assertRaises(TypeError):
            torch.div(t2, t3)
        with self.assertRaises(TypeError):
            torch.div(t3, t2)
        with self.assertRaises(TypeError):
            foo(t2, t3)
        with self.assertRaises(TypeError):
            foo(t3, t2)

        # none of DiagonalTensor, SubdiagonalTensor, or SubTensor have a
        # mul or a baz implementation so all ops should raise TypeError
        with self.assertRaises(TypeError):
            torch.mul(t1, t1)
        with self.assertRaises(TypeError):
            torch.mul(t1, t2)
        with self.assertRaises(TypeError):
            torch.mul(t1, t3)
        with self.assertRaises(TypeError):
            torch.mul(t2, t1)
        with self.assertRaises(TypeError):
            torch.mul(t2, t2)
        with self.assertRaises(TypeError):
            torch.mul(t2, t3)
        with self.assertRaises(TypeError):
            torch.mul(t3, t1)
        with self.assertRaises(TypeError):
            torch.mul(t3, t2)
        with self.assertRaises(TypeError):
            torch.mul(t3, t3)
        with self.assertRaises(TypeError):
            baz(t1, t1)
        with self.assertRaises(TypeError):
            baz(t1, t2)
        with self.assertRaises(TypeError):
            baz(t1, t3)
        with self.assertRaises(TypeError):
            baz(t2, t1)
        with self.assertRaises(TypeError):
            baz(t2, t2)
        with self.assertRaises(TypeError):
            baz(t2, t3)
        with self.assertRaises(TypeError):
            baz(t3, t1)
        with self.assertRaises(TypeError):
            baz(t3, t2)
        with self.assertRaises(TypeError):
            baz(t3, t3)

    def test_user_implementation_raises(self):
        """Test that errors raised in user implementations propagate correctly"""
        t1 = DiagonalTensor(5, 2)
        t2 = DiagonalTensor(5, 2)
        with self.assertRaises(ValueError):
            torch.add(t1, t2)
        with self.assertRaises(ValueError):
            quux(t1)

    def test_tensor_subclass_propagation(self):
        """this test exercises the functionality described in
        docs/source/notes/extending.md#subclassing-torch-tensor"""
        t1 = torch.tensor([5])
        t2 = torch.tensor([6])

        s1 = SubTensor2([5])
        s2 = SubTensor2([6])

        ss1 = SubSubTensor2([5])
        ss2 = SubSubTensor2([6])

        sn1 = SubTensor3([5])
        sn2 = SubTensor3([6])

        # Check that leaf subclass is kept regardless of order
        self.assertTrue(isinstance(s1 + t2, SubTensor2))
        self.assertTrue(isinstance(t1 + s2, SubTensor2))
        self.assertTrue(isinstance(s1 + s2, SubTensor2))

        # Check indexing subclass is kept
        self.assertTrue(isinstance(s1[0], SubTensor2))

        # Check case for subclass of subclass.
        self.assertTrue(isinstance(ss1 + ss2, SubSubTensor2))
        self.assertTrue(isinstance(ss1 + s2, SubSubTensor2))
        self.assertTrue(isinstance(s1 + ss2, SubSubTensor2))
        self.assertTrue(isinstance(ss1 + ss2, SubSubTensor2))
        self.assertTrue(isinstance(ss1 + t2, SubSubTensor2))
        self.assertTrue(isinstance(t1 + ss2, SubSubTensor2))
        self.assertTrue(isinstance(ss1[0], SubSubTensor2))

        # Make sure unrelated class trees are not merged.
        with self.assertRaises(TypeError):
            s1 + sn2
        with self.assertRaises(TypeError):
            sn1 + s2

    def test_base(self):
        # https://github.com/szagoruyko/pytorchviz/issues/65
        class DummyTensor(torch.Tensor):
            pass

        a = torch.ones(1)
        c = DummyTensor(a)
        self.assertTrue(c._is_view())
        self.assertTrue(c._base is a)

    def test_grad(self):
        # Previously, Tensor-like objects that did not subclass from Tensor
        # did not get wrapped into unary tuples before being passed into
        # handle_torch_function, in contradiction with how Tensor-likes
        # were handled
        #
        # NB: this asserts that the arguments get normalized into a tuple
        # before entering the torch function handler; it could go the
        # other way but beware https://github.com/pytorch/pytorch/issues/76037

        class Dummy:
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                inputs, outputs = args
                self.assertEqual(inputs, (x,))
                self.assertEqual(outputs, (x,))
                return -1

        x = Dummy()
        self.assertEqual(torch.autograd.grad(x, x), -1)

    def test_pow_rpow(self):
        class NothingImplemented(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                return NotImplemented

        class RPowOnly(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                if func is torch.Tensor.__rpow__:
                    return -1
                return NotImplemented

        self.assertEqual(NothingImplemented() ** RPowOnly(), -1)

    @parametrize(
        "op",
        [torch.atleast_1d, torch.atleast_2d, torch.atleast_3d, torch.meshgrid],
        name_fn=lambda op: op.__name__,
    )
    @parametrize(
        "sequence", [list, tuple, DisabledList, DisabledTuple], name_fn=lambda seq: seq.__name__
    )
    @parametrize("custom_iterator", [False, True])
    def test_torch_function_in_tensor_sequence(self, op, sequence, custom_iterator):
        class Subclass(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                return func, args, kwargs

        if custom_iterator:
            class CustomSequence(sequence):
                def __iter__(self):
                    raise AssertionError("The tensor sequence should not be iterated")

            sequence = CustomSequence

        tensors = sequence([torch.ones(2), Subclass([1, 2])])
        kwargs = {"indexing": "xy"} if op is torch.meshgrid else {}
        func, args, received_kwargs = op(tensors, **kwargs)
        self.assertIs(func, op)
        self.assertEqual(len(args), 1)
        self.assertIs(args[0], tensors)
        self.assertEqual(received_kwargs, kwargs)

    @parametrize(
        "op",
        [torch.atleast_1d, torch.atleast_2d, torch.atleast_3d, torch.meshgrid],
        name_fn=lambda op: op.__name__,
    )
    def test_no_tensor_args_with_mode(self, op):
        class Mode(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                return func, args

        with Mode():
            func, args = op()
        self.assertIs(func, op)
        self.assertEqual(args, ())

    @parametrize("sequence", [list, DisabledList, DisabledTuple], name_fn=lambda seq: seq.__name__)
    def test_meshgrid_sequence_with_mode(self, sequence):
        class Mode(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                seen_types.append(types)
                return NotImplemented

        class Subclass(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                return func, kwargs

        seen_types = []
        tensors = sequence([torch.ones(2), Subclass([1, 2])])
        with Mode():
            func, kwargs = torch.meshgrid(tensors)
        self.assertEqual(seen_types, [(Subclass, torch.Tensor)])
        self.assertIs(func, torch.meshgrid)
        self.assertEqual(kwargs, {"indexing": None})

    def test_torch_function_in_lists(self):
        """Test that __torch_function__ is called for objects inside lists"""

        class IntLike:
            """Object that can be used in int lists"""
            def __init__(self, value):
                self.value = value
                self.torch_function_called = False

            def __torch_function__(self, func, types, args=(), kwargs=None):
                self.torch_function_called = True
                # Return a result that makes the operation succeed
                if func.__name__ == 'pad':
                    # For pad, return the input with shape adjusted
                    return args[0]
                elif func.__name__ == 'layer_norm':
                    # For layer_norm, return normalized tensor
                    return torch.ones_like(args[0])
                elif func.__name__ == 'tensordot':
                    # For tensordot, return appropriate shape
                    return torch.tensor(42.0)
                # Fallback
                return torch.tensor(42.0)

        # Test with F.pad which takes int list
        import torch.nn.functional as F
        x = torch.randn(2, 3)
        obj = IntLike(1)

        # pad takes [left, right, top, bottom] as padding
        _ = F.pad(x, [1, obj, 0, 0])
        self.assertTrue(obj.torch_function_called,
                        "torch_function should be called for object in int list")

        # Test multiple objects in list
        obj1 = IntLike(1)
        obj2 = IntLike(2)
        _ = F.pad(x, [obj1, obj2, 0, 0])
        self.assertTrue(obj1.torch_function_called or obj2.torch_function_called,
                        "torch_function should be called for at least one object")

    def test_torch_function_in_float_lists(self):
        """Test that __torch_function__ is called for objects inside float lists"""

        class FloatLike:
            """Object that can be used in float lists"""
            def __init__(self, value):
                self.value = float(value)
                self.torch_function_called = False

            def __torch_function__(self, func, types, args=(), kwargs=None):
                self.torch_function_called = True
                # Return appropriate result
                if func.__name__ == 'layer_norm':
                    return torch.ones_like(args[0])
                return torch.tensor(42.0)

        import torch.nn.functional as F
        x = torch.randn(2, 3, 4)
        obj = FloatLike(4.0)

        # layer_norm takes normalized_shape as int/float list
        _ = F.layer_norm(x, [3, obj])
        self.assertTrue(obj.torch_function_called,
                        "torch_function should be called for object in float list")

    def test_torch_function_in_scalar_lists(self):
        """Test that __torch_function__ is called for scalar objects inside lists"""

        class ScalarLike:
            """Object that can be used as a scalar in lists"""
            def __init__(self, value):
                self.value = value
                self.torch_function_called = False

            def __torch_function__(self, func, types, args=(), kwargs=None):
                self.torch_function_called = True
                # Return a scalar tensor
                return torch.tensor(self.value)

            def __float__(self):
                return float(self.value)

            def __int__(self):
                return int(self.value)

        # Test with a function that takes scalar lists
        # Using torch.as_tensor which can take scalar lists
        obj1 = ScalarLike(1.0)
        obj2 = ScalarLike(2.0)

        # Create a tensor with scalar list containing torch function objects
        # Use a different operation that should trigger torch_function
        _ = torch.stack([obj1, obj2])
        self.assertTrue(obj1.torch_function_called or obj2.torch_function_called,
                        "torch_function should be called for scalar objects in list")

    def test_torch_function_precedence_in_lists(self):
        """Test precedence when multiple torch function objects are in a list"""

        call_order = []

        class HighPriority:
            def __torch_function__(self, func, types, args=(), kwargs=None):
                call_order.append('high')
                # Delegate to lower priority
                return NotImplemented

        class LowPriority:
            def __torch_function__(self, func, types, args=(), kwargs=None):
                call_order.append('low')
                # Return valid result
                if func.__name__ == 'pad':
                    return args[0]
                return torch.tensor(42.0)

        import torch.nn.functional as F
        x = torch.randn(2, 3)

        high = HighPriority()
        low = LowPriority()

        # Test with both objects in list
        call_order.clear()
        _ = F.pad(x, [1, high, low, 0])

        # High priority should be called first
        self.assertEqual(call_order[0], 'high',
                         "Higher priority torch_function should be called first")
        self.assertEqual(call_order[1], 'low',
                         "Lower priority torch_function should be called after NotImplemented")

    def test_torch_function_mixed_lists(self):
        """Test lists with mix of regular values and torch function objects"""

        class CountingInt:
            call_count = 0

            def __init__(self, value):
                self.value = value

            @classmethod
            def reset(cls):
                cls.call_count = 0

            def __torch_function__(self, func, types, args=(), kwargs=None):
                CountingInt.call_count += 1
                # Return valid result
                if func.__name__ == 'pad':
                    return args[0]
                return torch.tensor(42.0)

            def __index__(self):
                return self.value

        import torch.nn.functional as F
        x = torch.randn(2, 3)

        obj = CountingInt(2)
        CountingInt.reset()

        # Mix regular ints with torch function object
        _ = F.pad(x, [1, obj, 0, 0])

        self.assertEqual(CountingInt.call_count, 1,
                         "torch_function should be called exactly once for mixed list")

    def test_torch_function_empty_lists(self):
        """Test that empty lists work correctly"""

        # This should work without calling any torch_function
        x = torch.randn(1)  # Single element tensor

        # Functions that accept empty lists should still work
        # torch.stack with empty list of tensors would fail,
        # but empty size lists should work
        result = x.view([])  # Empty list means scalar
        self.assertEqual(result.shape, torch.Size([]),
                         "Empty list should work for size arguments")

    def test_torch_function_not_first_in_list(self):
        """Test that torch_function is called even when object is not first in list"""

        class IntLikeNotFirst:
            """Object with torch_function that won't be first in list"""
            def __init__(self, value):
                self.value = value
                self.torch_function_called = False

            def __torch_function__(self, func, types, args=(), kwargs=None):
                self.torch_function_called = True
                # Return input tensor for pad
                return args[0]

            def __index__(self):
                return self.value

        import torch.nn.functional as F
        x = torch.randn(2, 3)

        # Test with torch_function object as second item
        obj_second = IntLikeNotFirst(2)
        _ = F.pad(x, [1, obj_second, 0, 0])
        self.assertTrue(obj_second.torch_function_called,
                        "torch_function should be called when object is second in list")

        # Test with torch_function object as third item
        obj_third = IntLikeNotFirst(1)
        _ = F.pad(x, [1, 1, obj_third, 0])
        self.assertTrue(obj_third.torch_function_called,
                        "torch_function should be called when object is third in list")

        # Test with torch_function object as last item
        obj_last = IntLikeNotFirst(1)
        _ = F.pad(x, [1, 1, 1, obj_last])
        self.assertTrue(obj_last.torch_function_called,
                        "torch_function should be called when object is last in list")

    def test_torch_function_nested_tuple_getitem(self):
        """Test that torch_function is called with getitem for TF objects inside nested tuples"""

        called_functions = []

        class TorchFunctionObj:
            """Object with torch_function that tracks which functions are called"""
            def __init__(self, value):
                self.value = value

            def __torch_function__(self, func, types, args=(), kwargs=None):
                called_functions.append(func.__name__)
                # For getitem, return the tensor unchanged
                if func.__name__ == '__getitem__':
                    return args[0]
                # Return a simple result for other functions
                return torch.tensor(42.0)

            def __index__(self):
                return self.value

        # Create a tensor to index
        x = torch.randn(5, 5, 5)

        # Create torch function objects - these will be INSIDE the nested structure
        tf_obj1 = TorchFunctionObj(0)
        tf_obj2 = TorchFunctionObj(1)

        # Clear the called functions list
        called_functions.clear()

        # Test with tuple of tuple where TF objects are only on the INSIDE
        # The outer structure is regular tuples, but inner elements have __torch_function__
        # This tests the recursive detection logic added in the recent commit
        x[(0, (tf_obj1, tf_obj2))]

        # Assert that torch_function was called
        self.assertTrue(len(called_functions) > 0,
                        "torch_function should be called for TF objects inside nested tuples")

        # Assert that getitem was called, not size
        self.assertIn('__getitem__', called_functions,
                      "getitem should be called for tuple indexing with torch function objects inside")

        self.assertNotIn('size', called_functions,
                         "size should not be called - we should use getitem, not convert to advanced indexing")

    def test_l1_loss_forwards_weight(self):
        """Regression test for gh-205006"""
        recorded = []

        class A(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                kwargs = {} if kwargs is None else kwargs
                if func is torch.nn.functional.l1_loss:
                    recorded.append(dict(kwargs))
                with torch._C.DisableTorchFunctionSubclass():
                    return func(*args, **kwargs)

        inp = torch.rand(4, 4)
        tgt = torch.rand(4, 4)
        w = torch.rand(4, 4).as_subclass(A)
        out = torch.nn.functional.l1_loss(inp, tgt, weight=w, reduction="mean")

        self.assertTrue(recorded, "F.l1_loss did not dispatch through __torch_function__")
        for kwargs in recorded:
            self.assertIs(kwargs["weight"], w)
        with torch._C.DisableTorchFunctionSubclass():
            expected = torch.sum(torch.abs(inp - tgt) * w) / torch.sum(w)
        self.assertEqual(out, expected)

    def test_fastcall_varargs_and_kwargs_torch_function(self):
        recorded = []

        class Sub(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                recorded.append((func.__name__, args, dict(kwargs or {})))
                with torch._C.DisableTorchFunctionSubclass():
                    return func(*args, **(kwargs or {}))

        a = torch.arange(6, dtype=torch.float32)
        b = torch.ones(6, dtype=torch.float32)
        s = a.as_subclass(Sub)
        r_view = s.view(2, 3)
        r_add = torch.add(s, b, alpha=2)
        r_eq = s == b
        seen = list(recorded)
        self.assertEqual(r_view.shape, (2, 3))
        self.assertEqual(r_add.as_subclass(torch.Tensor), a + 2 * b)
        self.assertEqual(r_eq.as_subclass(torch.Tensor), a == b)
        self.assertEqual([r[0] for r in seen], ["view", "add", "__eq__"])
        self.assertEqual(seen[0][1][1:], (2, 3))
        self.assertEqual(seen[1][2], {"alpha": 2})
        self.assertIs(seen[2][1][0], s)
        self.assertIs(seen[2][1][1], b)

    @skipIfTorchDynamo("tests exact eager __torch_function__ call counts")
    def test_fast_path_parameter_subclass(self):
        p = torch.nn.Parameter(torch.ones(3))
        self.assertEqual(torch.add(p, p), torch.full((3,), 2.0))
        seen = []

        class ParamSub(torch.nn.Parameter):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                seen.append(func.__name__)
                with torch._C.DisableTorchFunctionSubclass():
                    return func(*args, **(kwargs or {}))

        ps = ParamSub(torch.ones(3))
        self.assertEqual(torch.add(ps, ps), torch.full((3,), 2.0))
        self.assertEqual(ps.add(p), torch.full((3,), 2.0))
        self.assertEqual(seen, ["add", "add"])

    @skipIfTorchDynamo("tests exact eager __torch_function__ dispatch on scalar fast paths")
    def test_scalar_fast_path_torch_function_fallback(self):
        seen = []

        class TFSub(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                seen.append(func.__name__)
                with torch._C.DisableTorchFunctionSubclass():
                    return func(*args, **(kwargs or {}))

        # First arg unpacks exact scalar, second fails exact Tensor -> fallback to __torch_function__.
        s = torch.ones(3).as_subclass(TFSub)
        self.assertEqual(torch.add(1, s).as_subclass(torch.Tensor), torch.full((3,), 2.0))
        self.assertEqual((s == 1).shape, (3,))
        self.assertEqual(seen, ["add", "__eq__"])

    def test_pow_ipow_floordiv_c_dunder_subclass_values(self):
        class Sub(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                with torch._C.DisableTorchFunctionSubclass():
                    return func(*args, **(kwargs or {}))

        a = torch.tensor([6.0, 8.0])
        b = torch.tensor([2.0, 4.0])
        s = a.as_subclass(Sub)
        sb = b.as_subclass(Sub)
        self.assertEqual((s // b).as_subclass(torch.Tensor), torch.tensor([3.0, 2.0]))
        self.assertEqual((s**b).as_subclass(torch.Tensor), torch.tensor([36.0, 4096.0]))
        self.assertEqual(a.__pow__(exponent=sb).as_subclass(torch.Tensor), torch.tensor([36.0, 4096.0]))
        self.assertEqual(a.__floordiv__(other=sb).as_subclass(torch.Tensor), torch.tensor([3.0, 2.0]))
        s2 = torch.tensor([2.0, 4.0]).as_subclass(Sub)
        s2 **= 2
        self.assertEqual(s2.as_subclass(torch.Tensor), torch.tensor([4.0, 16.0]))

    @skipIfTorchDynamo("Asserts exact eager __torch_function__ call sequence and skip_next TLS state")
    def test_pow_ipow_floordiv_c_dunder_torch_function(self):
        seen = []

        class Sub(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                seen.append((func, len(args), tuple(sorted(kwargs)) if kwargs else ()))
                if func in (torch.Tensor.__pow__, torch.Tensor.__ipow__) and len(args) == 3:
                    return ("pow3", func.__name__)
                with torch._C.DisableTorchFunctionSubclass():
                    return func(*args, **(kwargs or {}))

        a = torch.tensor([6.0, 8.0])
        b = torch.tensor([2.0, 4.0])
        s = a.as_subclass(Sub)
        sb = b.as_subclass(Sub)
        self.assertEqual((s // b).as_subclass(torch.Tensor), torch.tensor([3.0, 2.0]))
        self.assertEqual((s**b).as_subclass(torch.Tensor), torch.tensor([36.0, 4096.0]))
        self.assertEqual(pow(s, b, 2), ("pow3", "__pow__"))
        self.assertEqual(s.__ipow__(b, 2), ("pow3", "__ipow__"))
        s2 = torch.tensor([2.0, 4.0]).as_subclass(Sub)
        s2 **= 2
        self.assertEqual(s2.as_subclass(torch.Tensor), torch.tensor([4.0, 16.0]))
        # Keyword-arg override scanning reports the C dunder itself for all three ops.
        self.assertEqual(a.__pow__(exponent=sb).as_subclass(torch.Tensor), torch.tensor([36.0, 4096.0]))
        a_ip = a.clone()
        a_ip.__ipow__(exponent=sb)
        self.assertEqual(a_ip, torch.tensor([36.0, 4096.0]))
        self.assertEqual(a.__floordiv__(other=sb).as_subclass(torch.Tensor), torch.tensor([3.0, 2.0]))
        self.assertEqual(
            seen,
            [
                (torch.Tensor.__floordiv__, 2, ()),
                (torch.Tensor.__pow__, 2, ()),
                (torch.Tensor.__pow__, 3, ()),
                (torch.Tensor.__ipow__, 3, ()),
                (torch.Tensor.__ipow__, 2, ()),
                (torch.Tensor.__pow__, 1, ("exponent",)),
                (torch.Tensor.__ipow__, 1, ("exponent",)),
                (torch.Tensor.__floordiv__, 1, ("other",)),
            ],
        )

        # One-hop skip on Tensor.__floordiv__ skips the outer dunder and reports Tensor.floor_divide.
        seen.clear()
        torch._C._set_skip_next_torch_function(True)
        try:
            r_skip = s // b
            self.assertFalse(torch._C._peek_should_skip_torch_function())
        finally:
            torch._C._set_skip_next_torch_function(False)
        self.assertEqual(r_skip.as_subclass(torch.Tensor), torch.tensor([3.0, 2.0]))
        self.assertEqual(seen, [(torch.Tensor.floor_divide, 2, ())])

        # TorchRefsMode sees torch.Tensor.__floordiv__ and torch.Tensor.__pow__ as the outer func.
        from torch._prims.context import TorchRefsMode

        refs_seen = []

        class RecordingRefsMode(TorchRefsMode):
            def __torch_function__(self, orig_func, types, args=(), kwargs=None):
                refs_seen.append(orig_func)
                return super().__torch_function__(orig_func, types, args, kwargs)

        with RecordingRefsMode(strict=True):
            r_div = a // b
        self.assertIs(refs_seen[0], torch.Tensor.__floordiv__)
        refs_seen.clear()
        with RecordingRefsMode(strict=True):
            r_pow = a**b
        self.assertIs(refs_seen[0], torch.Tensor.__pow__)
        self.assertEqual(r_div, torch.tensor([3.0, 2.0]))
        self.assertEqual(r_pow, torch.tensor([36.0, 4096.0]))

        # Distinct subclass reflected fallback continues to work natively.
        class NothingImpl(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                return NotImplemented

        class ReflectedOnly(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                if func in (torch.Tensor.__rfloordiv__, torch.Tensor.__rpow__):
                    return func.__name__
                return NotImplemented

        x = torch.tensor([6.0, 8.0]).as_subclass(NothingImpl)
        y = torch.tensor([2.0, 4.0]).as_subclass(ReflectedOnly)
        self.assertEqual(x // y, "__rfloordiv__")
        self.assertEqual(x**y, "__rpow__")

        # skip_next must be consumed before scanning args so raising __class__ cannot leak TLS state.
        class RaisingClass:
            @property
            def __class__(self):
                raise RuntimeError("boom class")

        torch._C._set_skip_next_torch_function(True)
        try:
            with self.assertRaisesRegex(RuntimeError, "boom class"):
                _ = a // RaisingClass()
            self.assertFalse(torch._C._peek_should_skip_torch_function())
        finally:
            torch._C._set_skip_next_torch_function(False)


def generate_tensor_like_override_tests(cls):
    from torch.testing._internal.generated.annotated_fn_args import annotated_args

    def test_generator(func, override):
        # If func corresponds to a torch.Tensor method or property.
        if is_tensor_method_or_property(func):
            # Generate an instance by using SubTensor,
            def instance_gen():
                return SubTensor([5])
        else:
            # Otherwise, TensorLike.
            def instance_gen():
                return TensorLike()

        # FIXME The following code does not support kwonly args without defaults.
        # The fix is easy, as one just needs to save these args when generating the variable
        # annotated_args. The problem is that, if one does so, one finds a number
        # of functions that have problematic signatures in native_functions.yaml.
        # Fixing these would be BC breaking, so hence this terrible hack
        # https://github.com/pytorch/pytorch/issues/67008
        kwargs = {}
        if hasattr(func, "__name__") and "linalg_solve_triangular" in func.__name__:
            kwargs = {"upper": True}

        func_args = []
        is_method = is_tensor_method_or_property(func)

        def _simple_type_parser(func, arg_name, arg_type):
            # Guess valid input to aten function based on type of argument
            if arg_type == "Tensor":
                return instance_gen()
            elif arg_type == "TensorList" or arg_type == "ITensorListRef":
                return [instance_gen(), instance_gen()]
            elif arg_type == "c10::List<::std::optional<Tensor>>":
                return [instance_gen(), instance_gen()]
            elif arg_type == "IntArrayRef" or arg_type == "SymIntArrayRef":
                size = arg.get("size", 2)
                if size == 1:
                    return 1
                else:
                    return [1] * size
            elif arg_type == "Scalar":
                return 3.5
            elif arg_type == "bool":
                return False
            elif arg_type.startswith("int"):
                return 0
            elif arg_type == "Stream":
                return torch.Stream()
            elif arg_type.startswith("float") or arg_type == "double":
                return 1.0
            elif arg_type in {"Generator", "MemoryFormat", "TensorOptions"}:
                return None
            elif arg_type == "ScalarType":
                return torch.float32
            elif arg_type in ("std::string_view", "::std::string_view"):
                return ""
            elif arg_type == "SymInt":
                # TODO: generate actual SymbolicInt
                return 1
            else:
                raise RuntimeError(
                    f"Unsupported argument type {arg_type} for {arg_name} of function {func}"
                )

        # Special case; this doesn't have a schema but takes a list
        if func is torch.sym_sum:
            func_args.append([TensorLike(), TensorLike()])
        elif func in annotated_args:
            for arg in annotated_args[func]:
                # Guess valid input to aten function based on type of argument
                t = arg["simple_type"]
                t = t.removesuffix("?")
                if t == "Tensor" and is_method and arg["name"] == "self":
                    # See "Note: properties and __get__"
                    func = func.__get__(instance_gen())
                    continue
                arg_to_add = _simple_type_parser(func, arg["name"], t)
                if "is_kwarg_only" in arg and arg["is_kwarg_only"] == str(True):
                    kwargs[arg["name"]] = arg_to_add
                else:
                    func_args.append(arg_to_add)
        else:
            args = inspect.getfullargspec(override)
            try:
                func_args = inspect.getfullargspec(func)
                # Remove annotations from argspec
                func_args = type(func_args)(**{**func_args, 'annotations': None})
                if func_args != args:
                    raise RuntimeError(f"Override for {func} doesn't match its argspec.\n"
                                       + f"Original: {inspect.signature(func)}\n"
                                       + f"Override: {inspect.signature(override)}")
            except TypeError:
                pass
            nargs = len(args.args)
            if args.defaults is not None:
                nargs -= len(args.defaults)
            func_args = [instance_gen() for _ in range(nargs)]
            if args.varargs is not None:
                func_args += [instance_gen(), instance_gen()]

        def test(self):
            ret = func(*func_args, **kwargs)
            # ret is None for certain protocols, e.g., `__weakref__` and `__setitem__`
            # This is currently the best check but doesn't work for, for example,
            # Tensor.__add__ because it redirects to Tensor.add.
            # See note "_triggered wrapper"
            if not is_method or ret is None:
                self.assertTrue(WRAPPED_TRIGGERED_IMPLS[func]._triggered)
                return

            self.assertEqual(ret, -1)

        return test

    for func, override in get_testing_overrides().items():
        test_method = test_generator(func, override)
        if func.__name__ == "__get__":
            # Note: properties and __get__
            # __get__ is part of the descriptor protocol.
            # https://docs.python.org/3/howto/descriptor.html
            # This is used for properties of the form
            # torch.Tensor.<property>, with the method __get__
            # In this case we get the property name in two ways:

            # This case for properties defined in C.
            module = getattr(
                func.__self__,
                "__qualname__",
                None
            )

            # This one for properties defined in Python.
            if module is None:
                module = "Tensor." + func.__self__.fget.__name__

            # Unfortunately I couldn't find a way to unify these two cases
            # and there is no way for general descriptors.
        elif is_tensor_method_or_property(func):
            module = "Tensor"
        else:
            module = func.__module__
        if module:
            name = 'test_{}_{}'.format(module.replace('.', '_'), func.__name__)
        else:
            name = f'test_{func.__name__}'
        test_method.__name__ = name
        setattr(cls, name, test_method)

generate_tensor_like_override_tests(TestTorchFunctionOverride)

class Wrapper:
    "Basic data container that knows how to unwrap itself"
    def __init__(self, data):
        self.__dict__["_data"] = data
        self.__dict__["used_attrs"] = set()
        self.__dict__["used_calls"] = set()

    def __getattr__(self, name):
        if name in self.__dict__:
            return self.__dict__[name]
        self.used_attrs.add(name)

        val = getattr(self._data, name)

        # If it's a method
        if not isinstance(val, torch.device) and callable(val):
            c = getattr(type(self._data), name)
            # Don't append self to args if classmethod/staticmethod
            if c is val:
                return lambda *a, **kw: wrap(self.__torch_function__(c, (Wrapper,), args=a, kwargs=kw))
            # Otherwise append self to args
            return lambda *a, **kw: wrap(self.__torch_function__(c, (Wrapper,), args=(self,) + a, kwargs=kw))

        return wrap(val)

    def __setattr__(self, name, value):
        if name in self.__dict__:
            self.__dict__[name] = value

        self.used_attrs.add(name)
        setattr(self._data, name, unwrap(value))

    def __setitem__(self, key, value):
        self._data[unwrap(key)] = unwrap(value)

    def __getitem__(self, key):
        return wrap(self._data[unwrap(key)])

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}
        # Find an instance of this class in the arguments
        args_of_this_cls = []
        for a in args:
            if isinstance(a, cls):
                args_of_this_cls.append(a)
            elif isinstance(a, collections.abc.Sequence):
                args_of_this_cls.extend(el for el in a if isinstance(el, cls))
        if len(args_of_this_cls) <= 0:
            raise AssertionError("expected args_of_this_cls to be non-empty")
        for a in args_of_this_cls:
            a.used_calls.add(func)
        args = unwrap(tuple(args))
        kwargs = {k: unwrap(v) for k, v in kwargs.items()}

        return wrap(func(*args, **kwargs))

    def __add__(self, other):
        return self.__torch_function__(torch.add, (Wrapper,), (self, other))

    def __mul__(self, other):
        return self.__torch_function__(torch.mul, (Wrapper,), (self, other))

    def __sub__(self, other):
        return self.__torch_function__(torch.sub, (Wrapper,), (self, other))

    def __truediv__(self, other):
        return self.__torch_function__(torch.true_divide, (Wrapper,), (self, other))

    def __floordiv__(self, other):
        return self.__torch_function__(torch.floor_divide, (Wrapper,), (self, other))

    def __ge__(self, other):
        return self.__torch_function__(torch.ge, (Wrapper,), (self, other))

    def __gt__(self, other):
        return self.__torch_function__(torch.gt, (Wrapper,), (self, other))

    def __lt__(self, other):
        return self.__torch_function__(torch.lt, (Wrapper,), (self, other))

    def __le__(self, other):
        return self.__torch_function__(torch.le, (Wrapper,), (self, other))

    def __eq__(self, other):
        return self.__torch_function__(torch.eq, (Wrapper,), (self, other))

    def __ne__(self, other):
        return self.__torch_function__(torch.ne, (Wrapper,), (self, other))

    def __bool__(self):
        return self.__torch_function__(torch.Tensor.__bool__, (Wrapper,), (self,))

    def __int__(self):
        return self.__torch_function__(torch.Tensor.__int__, (Wrapper,), (self,))

    def __len__(self):
        return len(self._data)


# unwrap inputs if necessary
def unwrap(v):
    if type(v) in {tuple, list}:
        return type(v)(unwrap(vi) for vi in v)

    return v._data if isinstance(v, Wrapper) else v

# wrap inputs if necessary
def wrap(v):
    if type(v) in {tuple, list}:
        return type(v)(wrap(vi) for vi in v)

    return Wrapper(v) if isinstance(v, torch.Tensor) else v


class TestEinsumOverride(TestCase):
    hw_classification = HardwareClassification.GENERIC

    "Regression test for gh-38479"
    def test_wrapper(self):
        x = Wrapper(torch.randn(5))
        y = Wrapper(torch.randn(4))
        self.assertEqual(torch.einsum('i,j->ij', x, y)._data,
                         torch.ger(x, y)._data)

        # in the old einsum interface, `operands` is a list
        a = Wrapper(torch.randn(2, 3))
        b = Wrapper(torch.randn(5, 3, 7))
        c = Wrapper(torch.randn(2, 7))
        self.assertEqual(torch.einsum('ik,jkl,il->ij', [a, b, c])._data,
                         torch.nn.functional.bilinear(a, c, b)._data)

class TestGradCheckOverride(TestCase):
    hw_classification = HardwareClassification.GENERIC

    "Test that wrappers work with gradcheck."
    def test_gradcheck(self):
        from torch.testing._internal.common_utils import gradcheck, gradgradcheck

        def run_test(fast_mode):
            a = wrap(torch.tensor(5.0, dtype=torch.double))
            b = wrap(torch.tensor(6.0, dtype=torch.double))

            a.requires_grad = True
            b.requires_grad = True

            gradcheck(torch.add, (a, b), raise_exception=False, check_batched_grad=False, fast_mode=fast_mode)
            gradgradcheck(torch.add, (a, b), raise_exception=False, check_batched_grad=False, fast_mode=fast_mode)

            total_used_attrs = a.used_attrs.union(b.used_attrs)
            total_used_calls = a.used_calls.union(b.used_calls)

            # These attributes (and the functions below) may change
            # if the gradcheck implementation changes. It's best to
            # aim for attributes that may be commonly present on other
            # Tensor-likes.
            expected_used_attrs = {
                'data',
                'dtype',
                'is_floating_point',
                'is_sparse',
                'layout',
                'new_zeros',
                'numel',
                'requires_grad',
                'requires_grad_',
                'size',
                'stride',
            }
            if fast_mode:
                expected_used_attrs.add('is_complex')
                expected_used_attrs.add('device')
            self.assertEqual(expected_used_attrs, total_used_attrs)

            expected_used_calls = {
                torch.Tensor.new_zeros,
                torch.Tensor.size,
                torch.Tensor.is_floating_point,
                torch.Tensor.numel,
                torch.Tensor.stride,
                torch.Tensor.requires_grad_,
                torch.autograd.grad,
                torch.add,
            }
            if fast_mode:
                expected_used_calls.add(torch.Tensor.is_complex)
            self.assertEqual(expected_used_calls, total_used_calls)
        run_test(fast_mode=True)
        run_test(fast_mode=False)

class TestNamedTuple(TestCase):
    hw_classification = HardwareClassification.GENERIC

    """ Regression test for gh-47090 """
    def test_max(self):
        x = torch.tensor([1, 2])
        xs = x.as_subclass(SubTensor2)
        r = torch.max(x, dim=0)
        rs = torch.max(xs, dim=0)
        self.assertEqual(type(r), type(rs))
        self.assertEqual(r, rs)

class TestGradNewOnesOverride(TestCase):
    hw_classification = HardwareClassification.GENERIC

    """ Regression test for gh-47069 """
    def test_newones(self):
        t = torch.tensor([1, 2]).as_subclass(SubTensor2)
        n = t.new_ones((1, 2))
        self.assertEqual(type(n), SubTensor2)

class TestPickle(TestCase):
    hw_classification = HardwareClassification.GENERIC

    "Regression test for gh-47051"
    def test_pickle(self):
        t = torch.tensor([1]).as_subclass(SubTensor2)
        t.abcd = "e"
        t2 = pickle.loads(pickle.dumps(t))
        self.assertIs(type(t2), SubTensor2)
        self.assertEqual(t2.abcd, "e")

class TestBroadcastAllOverride(TestCase):
    hw_classification = HardwareClassification.GENERIC

    """ test for gh-37141 """
    def test_broadcast_all(self):
        from torch.distributions.utils import broadcast_all
        a = torch.tensor([1.2, 3.4, 5.6])
        a_w = Wrapper(a)
        b = torch.tensor(5.0)
        b_w = Wrapper(b)
        c = torch.tensor([5.0, 5.0, 5.0])

        o_1 = broadcast_all(a_w, b_w)
        self.assertTrue(isinstance(o_1[0], Wrapper))
        self.assertTrue(isinstance(o_1[1], Wrapper))
        self.assertEqual(o_1[0]._data, a)
        self.assertEqual(o_1[1]._data, c)

        o_2 = broadcast_all(a_w, b)
        self.assertTrue(isinstance(o_2[0], Wrapper))
        self.assertTrue(isinstance(o_2[1], Wrapper))
        self.assertEqual(o_2[0]._data, a)
        self.assertEqual(o_2[1]._data, c)

class TestWrapTorchFunction(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_wrap_torch_function(self):
        class A:
            @classmethod
            def __torch_function__(cls, func, types, args, kwargs):
                return -1

        def dispatcher(a):
            return (a,)

        @torch.overrides.wrap_torch_function(dispatcher)
        def f(a):
            return a

        self.assertEqual(f(A()), -1)

class TestIndexing(TestCase):
    hw_classification = HardwareClassification.GENERIC

    """ Regression tests for gh-46277 """
    def test_getitem(self):
        class A:
            @classmethod
            def __torch_function__(cls, func, types, args, kwargs=None):
                return -1

        t = torch.tensor([5])
        self.assertEqual(t[A()], -1)
        self.assertEqual(t, torch.tensor([5]))

    def test_getitem_subclass(self):
        class A(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args, kwargs=None):
                return -1

        t = torch.tensor([5])
        self.assertEqual(t[A()], -1)
        self.assertEqual(t[5, A()], -1)
        self.assertEqual(t, torch.tensor([5]))

    def test_setitem(self):
        triggered = set()

        class A:
            @classmethod
            def __torch_function__(cls, func, types, args, kwargs=None):
                triggered.add(func)
                return -1

        t = torch.tensor([5])
        t[A()] = 1
        t[5, A()] = 1
        self.assertIn(Tensor.__setitem__, triggered)
        self.assertEqual(t, torch.tensor([5]))

    def test_setitem_val(self):
        triggered = set()

        class A:
            @classmethod
            def __torch_function__(cls, func, types, args, kwargs=None):
                triggered.add(func)
                return -1

        t = torch.tensor([5])
        t[0] = A()
        self.assertIn(Tensor.__setitem__, triggered)
        self.assertEqual(t, torch.tensor([5]))

    def test_setitem_subclass(self):
        triggered = set()

        class A(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args, kwargs=None):
                triggered.add(func)
                return -1

        t = torch.tensor([5])
        t[A()] = 1
        t[5, A()] = 1
        self.assertIn(Tensor.__setitem__, triggered)
        self.assertEqual(t, torch.tensor([5]))


class TestIterator(TestCase):
    hw_classification = HardwareClassification.GENERIC

    # Regression test for gh-54457
    def test_iterator(self):
        t = torch.tensor([5, 6, 7]).as_subclass(SubTensor2)
        it = iter(t)
        self.assertIs(type(next(it)), SubTensor2)
        self.assertIs(type(next(it)), SubTensor2)
        self.assertIs(type(next(it)), SubTensor2)


class TestRNN(TestCase):
    hw_classification = HardwareClassification.GENERIC

    # Regression test for gh-55868
    def test_rnn(self):
        model = torch.nn.RNN(10, 20, 2)
        input = Wrapper(torch.randn(1, 5, 10))
        model(input)


class TestDisabledTorchFunction(TestCase):
    hw_classification = HardwareClassification.GENERIC

    # Regression test for gh-64687
    def test_parameter_does_not_prevent_dispatch(self):
        class MyTensor:
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                return "called"

        t1 = MyTensor()
        t2 = torch.nn.Parameter(torch.rand(2, 2))
        self.assertEqual(torch.add(t2, t1), "called")

        inp = torch.rand(10, 10)
        self.assertEqual(torch.nn.functional.linear(inp, t1, t2), "called")
        self.assertEqual(torch.nn.functional.linear(inp, t2, t1), "called")

class TestResolveName(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_resolve_name(self):
        for cs in get_overridable_functions().values():
            for c in cs:
                self.assertEqual(
                    eval(torch.overrides.resolve_name(c)),
                    c,
                    msg=lambda msg: f"{msg}\n{c}, {torch.overrides.resolve_name(c)}"
                )

class TestTorchFunctionWarning(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_torch_function_standalone_class(self):
        class StandaloneTorchFunctionClass:
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                # Return a simple tensor for testing
                return torch.tensor(42.0)
        a = StandaloneTorchFunctionClass()
        # Test that torch_function works without warnings
        result1 = torch.nn.functional.dropout(a)
        result2 = torch.abs(a)
        self.assertEqual(result1, torch.tensor(42.0))
        self.assertEqual(result2, torch.tensor(42.0))

    def test_torch_function_tensor_subclass(self):
        class TensorSubclassTorchFunctionClass(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                # Return a simple tensor for testing
                return torch.tensor(99.0)
        b = TensorSubclassTorchFunctionClass()
        # Test that torch_function works without warnings
        result1 = torch.nn.functional.dropout(b)
        result2 = torch.abs(b)
        self.assertEqual(result1, torch.tensor(99.0))
        self.assertEqual(result2, torch.tensor(99.0))

class TestTestingOverrides(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_signatures_match_docs(self):
        # See https://github.com/pytorch/pytorch/issues/81323
        overrides = get_testing_overrides()
        expected = {
            torch.Tensor.size: "(self, dim=None)",
            torch.Tensor.permute: "(self, *dims)",
            torch.permute: "(input, dims)",
            torch.Tensor.expand: "(self, *size)",
            torch.Tensor.reshape: "(self, *shape)",
            torch.Tensor.resize_: "(self, *sizes, memory_format=torch.contiguous_format)",
            torch.Tensor.sum_to_size: "(self, *size)",
            torch.Tensor.view: "(self, *shape)",
        }
        for func, signature in expected.items():
            self.assertEqual(str(inspect.signature(overrides[func])), signature)

class TestDisabledUserWarnings(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_no_implicit_user_warning_for_deprecated_functions(self):
        self.assertNotWarn(get_ignored_functions)
        self.assertNotWarn(get_testing_overrides)
        self.assertNotWarn(get_overridable_functions)
        self.assertNotWarn(lambda: resolve_name(torch.Tensor.add))
        self.assertNotWarn(lambda: is_tensor_method_or_property(torch.Tensor.add))

@unittest.skipIf(TEST_WITH_CROSSREF, "not run with crossref")
@instantiate_parametrized_tests
class TestTorchFunctionMode(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_basic(self):
        class A(TorchFunctionMode):
            def __torch_function__(self, *args, **kwargs):
                return -1
        # NB: factory functions get overridden too!
        x = torch.randn(1)
        with A():
            self.assertEqual(torch.randn(3), -1)
            self.assertEqual(torch.add(x, x), -1)
            self.assertEqual(torch.split(None, [2]), -1)  # python side
            self.assertEqual(bar(x), -1)

    def test_factory_override(self):
        class A(TorchFunctionMode):
            def __torch_function__(self, *args, **kwargs):
                return -1

        with A():
            self.assertEqual(torch.tensor([1]), -1)
            self.assertEqual(torch.sparse_coo_tensor(1, 1, 1), -1)
            self.assertEqual(torch.sparse_csr_tensor(1, 1, 1), -1)
            self.assertEqual(torch.sparse_coo_tensor(1, 1, (1, 1), check_invariants=False), -1)
            self.assertEqual(torch.sparse_csr_tensor(1, 1, 1, (1, 1), check_invariants=False), -1)
            self.assertEqual(torch.as_tensor([1]), -1)

    def test_modes_handle_first(self):
        class A(TorchFunctionMode):
            def __torch_function__(self, *args, **kwargs):
                return -40

        x = SubTensor()
        with A():
            self.assertEqual(torch.neg(x), -40)
            self.assertEqual(torch.mean(x), -40)
            self.assertEqual(torch.mm(x, x), -40)
            self.assertEqual(bar(x), -40)

    def test_modes_return_notimplemented(self):
        class MyMode(TorchFunctionMode):
            def __torch_function__(self, *args, **kwargs):
                return NotImplemented

        x = SubTensor()
        with MyMode():
            self.assertEqual(torch.mean(x), 0)
            self.assertEqual(torch.mm(x, x), -1)
            self.assertEqual(bar(x), 1)
            self.assertRaisesRegex(
                TypeError, r'SubTensor',
                lambda: self.assertEqual(torch.max(x, x)))

    def test_with_mode(self):
        class ErrorA(RuntimeError):
            pass

        class A(TorchFunctionMode):
            def __torch_function__(self, *args, **kwargs):
                raise ErrorA

        with self.assertRaises(ErrorA):
            with A():
                torch.empty([])

    def test_with_mode_created_separately(self):
        class ErrorA(RuntimeError):
            pass

        class A(TorchFunctionMode):
            def __torch_function__(self, *args, **kwargs):
                raise ErrorA

        x = A()
        with self.assertRaises(ErrorA):
            with x:
                torch.empty([])

    def test_with_nested_modes(self):
        out = []

        class A(TorchFunctionMode):
            def __init__(self, msg):
                self.msg = msg

            def __torch_function__(self, func, _, args=(), kwargs=None):
                if kwargs is None:
                    kwargs = {}
                out.append(self.msg)
                return func(*args, **kwargs)

        with A("layer1"):
            with A("layer2"):
                torch.empty([])

        self.assertEqual(out, ["layer2", "layer1"])

    def test_nested_same_mode(self):
        out = []

        class A(TorchFunctionMode):
            def __init__(self, msg):
                self.msg = msg

            def __torch_function__(self, func, _, args=(), kwargs=None):
                if kwargs is None:
                    kwargs = {}
                out.append(self.msg)
                return func(*args, **kwargs)

        with A("layer1") as a:
            with a:
                torch.empty([])

        self.assertEqual(out, ["layer1", "layer1"])

    def test_error_using_class_method_on_mode(self):
        class A(TorchFunctionMode):
            @classmethod
            def __torch_function__(cls, func, _, args=(), kwargs=None):
                return func(args, kwargs)

        x = torch.tensor(5.)
        with self.assertRaisesRegex(RuntimeError, "classmethod is not supported, please make it a plain method"):
            with A():
                x + x

    def test_restacking_with_ancestor(self):
        class A(TorchFunctionMode):
            pass

        with A():
            with A() as x:
                pass

        with x:
            pass

    def test_get_cur_mode(self):
        class A(TorchFunctionMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                pass

        with A() as mode1:
            self.assertEqual(_get_current_function_mode(), mode1)

        with mode1:
            with A() as mode2:
                self.assertEqual(_get_current_function_mode(), mode2)


    def test_get_mode_stack(self):
        class A(TorchFunctionMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                pass

        self.assertEqual(_get_current_function_mode_stack(), [])

        with A() as mode1:
            self.assertEqual(_get_current_function_mode_stack(), [mode1])

        with mode1:
            with A() as mode2:
                self.assertEqual(_get_current_function_mode_stack(), [mode1, mode2])

    def test_all_same_mode(self):
        class A(TorchFunctionMode):
            pass

        x = A()
        y = A()
        self.assertTrue(all_same_mode([x, x, x]))
        self.assertFalse(all_same_mode([x, None]))
        self.assertFalse(all_same_mode([x, y]))

    def test_nested_modes_with_python_has_torch_function(self):
        called = []

        class A(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                called.append("A")
                kwargs = {} if kwargs is None else kwargs
                return func(*args, **kwargs)

        class B(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                called.append("B")
                kwargs = {} if kwargs is None else kwargs
                return func(*args, **kwargs)

        x = torch.randn(3, 4)
        with A():
            with B():
                y = bar(x)

        self.assertEqual(y, x)
        self.assertEqual(called, ["B", "A"])


    def test_reentrant_mode_idiom(self):
        log = []

        class A(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                if kwargs is None:
                    kwargs = {}
                log.append(func)
                if func is torch.sub:
                    with self:
                        input, other = args
                        if kwargs:
                            raise AssertionError(f"expected kwargs to be empty, got {kwargs}")
                        return torch.add(input, other, alpha=-1)
                return func(*args, **kwargs)

        x = torch.randn(1)
        y = torch.randn(1)
        with A():
            torch.sub(x, y)
        # add hits the torch function again!
        self.assertEqual(log, [torch.sub, torch.add])

    def test_nn_parse_to(self):
        # This failed because the parser thinks the function is called to()
        # but it's actually called _parse_to()

        called = False

        class A(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                nonlocal called
                if kwargs is None:
                    kwargs = {}
                called = True
                return func(*args, **kwargs)

        with A():
            torch._C._nn._parse_to('cpu')

        self.assertTrue(called)

    @skipIfTorchDynamo(msg="https://github.com/pytorch/pytorch/issues/162586")
    def test_getitem_call(self):
        # This failed because the parser thinks the function is called to()
        # but it's actually called _parse_to()

        called = False

        class A(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                nonlocal called
                if kwargs is None:
                    kwargs = {}
                called = True
                return func(*args, **kwargs)

        a = torch.zeros(5)
        b = torch.tensor(0)
        with A():
            a[b]

        self.assertTrue(called)


    def test_distributions_bernoulli(self):
        # This failed because improper use of has_torch_function when
        # is_tensor_like should have been used instead, inside the
        # broadcasting logic called by distributions (Bernoulli doesn't
        # matter per se)

        called = False

        class A(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                nonlocal called
                if kwargs is None:
                    kwargs = {}
                called = True
                return func(*args, **kwargs)

        with A():
            torch.distributions.Bernoulli(0.3)

        self.assertTrue(called)

    def test_mode_notimplemented_loop(self):
        # Default tensor subclass implementation disables torch function;
        # when we redispatch to mode we must not treat the objects as
        # eligible

        called = 0

        class A(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                nonlocal called
                if kwargs is None:
                    kwargs = {}
                called += 1
                # The first time we call, the mode sees an active type that
                # it doesn't know how to deal with.  The second time, we're
                # instructed to treat it "as if it were a tensor", and so
                # we keep going.  I'm not entirely clear if the subclasses
                # disappearing from types is the correct way to do it.
                if any(t is not torch.Tensor for t in types):
                    return NotImplemented
                else:
                    return func(*args, **kwargs)

        class B(torch.Tensor):
            pass

        b = B()

        with A():
            r = torch.neg(b)

        self.assertIs(type(r), B)
        self.assertEqual(called, 2)

        called = 0

        with A():
            r = bar(b)

        self.assertIs(type(r), B)
        self.assertEqual(called, 2)

    def test_disable_subclass_not_mode(self):
        called = False

        class A(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                nonlocal called
                if kwargs is None:
                    kwargs = {}
                called = True
                return func(*args, **kwargs)

        class B(torch.Tensor):
            pass

        x = B(torch.randn(5))
        with A():
            with torch._C.DisableTorchFunctionSubclass():
                self.assertNotIsInstance(torch.sum(x), B)

        self.assertTrue(called)

    def test_disable_subclass_mode(self):
        called = False

        class A(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                nonlocal called
                if kwargs is None:
                    kwargs = {}
                called = True
                return func(*args, **kwargs)

        class B(torch.Tensor):
            pass

        x = B(torch.randn(5))
        with A():
            with torch._C.DisableTorchFunction():
                self.assertNotIsInstance(torch.sum(x), B)

        self.assertFalse(called)

    @unittest.skipIf(TEST_WITH_TORCHDYNAMO, "https://github.com/pytorch/pytorch/issues/182318")
    def test_disable_enable_subclass(self):
        class A(torch.Tensor):
            pass

        x = A(torch.randn(5))
        with torch._C.DisableTorchFunctionSubclass():
            g = torch._C._EnableTorchFunction()
            try:
                self.assertIsInstance(torch.sum(x), A)
            finally:
                del g

    def test_disable_enable_torch_function_ctx(self):
        class A(torch.Tensor):
            pass

        x = A(torch.randn(5))
        with torch._C.DisableTorchFunction():
            with torch.overrides._enable_torch_function():
                self.assertIsInstance(torch.sum(x), A)

    def test_torch_function_all_disabled_api(self):
        from torch._C import _is_torch_function_all_disabled

        state = _is_torch_function_all_disabled()
        self.assertFalse(state)

        with torch._C.DisableTorchFunction():
            state = _is_torch_function_all_disabled()
            self.assertTrue(state)

        state = _is_torch_function_all_disabled()
        self.assertFalse(state)

        with torch._C.DisableTorchFunctionSubclass():
            state = _is_torch_function_all_disabled()
            self.assertFalse(state)

    @parametrize(
        "entrypoint,register",
        [
            ("tensor_backward", "register_hook"),
            ("tensor_backward", "register_post_accumulate_grad_hook"),
            ("autograd_backward", "register_hook"),
            ("autograd_backward", "register_post_accumulate_grad_hook"),
            ("autograd_grad", "register_hook"),
        ],
    )
    @parametrize("dispatch", ["super", "redispatch", "enable_in_hook"])
    def test_subclass_dispatch_in_autograd_hooks(self, entrypoint, register, dispatch):
        if dispatch == "enable_in_hook" and TEST_WITH_TORCHDYNAMO:
            self.skipTest("https://github.com/pytorch/pytorch/issues/182318")

        autograd_funcs = (
            torch.Tensor.backward,
            torch.autograd.backward,
            torch.autograd.grad,
        )
        calls = []

        class A(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                calls.append(func.__name__)
                if dispatch == "redispatch" and func in autograd_funcs:
                    if kwargs is None:
                        kwargs = {}
                    return redispatch_function(func, types, args, kwargs)
                return super().__torch_function__(func, types, args, kwargs)

        operand = A(torch.ones(3))
        context = (
            torch._C._EnableTorchFunction
            if dispatch == "enable_in_hook"
            else nullcontext
        )

        # register_hook gets the gradient; register_post_accumulate_grad_hook gets the leaf.
        def hook(tensor_or_grad):
            calls.append("hook")
            with context():
                torch.add(tensor_or_grad, operand)

        x = A(torch.randn(3)).requires_grad_()
        getattr(x, register)(hook)
        calls.clear()
        loss = x.sum()
        if entrypoint == "tensor_backward":
            loss.backward()
        elif entrypoint == "autograd_backward":
            torch.autograd.backward(loss)
        else:
            torch.autograd.grad(loss, (x,))

        self.assertIn("hook", calls)
        post_hook_calls = calls[calls.index("hook") + 1 :]
        if dispatch == "super":
            self.assertEqual(post_hook_calls, [])
        else:
            self.assertEqual(post_hook_calls, ["add"])

    def test_subclass_hash(self):
        class DiagTensor(torch.Tensor):
            def __init__(self, diag):
                self._diag = diag

            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}

                def get_full_matrices(t):
                    if isinstance(t, DiagTensor):
                        return torch.diag_embed(t._diag)
                    else:
                        return t

                return func(*tree_map(get_full_matrices, args), **tree_map(get_full_matrices, kwargs))

        d = torch.rand(2)
        a = DiagTensor(d)

        self.assertEqual((a + 1), torch.diag_embed(d) + 1)

        # If the hash function was returning the same value, this would
        # fail inside `Tensor.__eq__`.
        # If __hash__ was going through torch_function, the implementation above would
        # be wrong as it would compute the hash on a temporary Tensor thus not ensuring
        # the uniqueness of the hash that we rely on for Tensors.
        s = set()
        s.add(a)
        s.add(DiagTensor(d))

    def test_custom_device_type(self):
        class CustomDeviceContext(TorchFunctionMode):

            def __torch_function__(self, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                if func == torch.device:
                    if args and isinstance(args[0], int):
                        args = ("xla", args[0])
                    elif isinstance(kwargs.get('device'), int):
                        kwargs['device'] = f"xla:{kwargs.get('device')}"
                return func(*args, **kwargs)

        with CustomDeviceContext():
            d_args = torch.device(0)
            self.assertEqual(d_args.type, "xla")
            self.assertEqual(d_args.index, 0)
            d_kwargs = torch.device(device=0)
            self.assertEqual(d_kwargs.type, "xla")
            self.assertEqual(d_kwargs.index, 0)

    def test_device_context_semantics(self):
        from torch._C import _len_torch_function_stack
        from torch.utils._device import DeviceContext
        try:
            torch.set_default_device("cuda")

            def get_stack():
                return [torch._C._get_function_stack_at(i) for i in range(_len_torch_function_stack())]

            base_mode = BaseTorchFunctionMode()
            with base_mode:
                torch.set_default_device("cpu")
                stack = get_stack()
                self.assertIsInstance(stack[0], DeviceContext)
                self.assertEqual(stack[0].device, torch.device("cpu"))

            stack = get_stack()
            self.assertIsInstance(stack[0], DeviceContext)
            self.assertEqual(stack[0].device, torch.device("cpu"))
        finally:
            torch.set_default_device(None)



@instantiate_parametrized_tests
class TestTorchFunctionRedispatch(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self):
        super().setUp()
        self.assertFalse(
            torch._C._peek_should_skip_torch_function(),
            "skip_next TLS was set at test start",
        )

    def tearDown(self):
        leaked = torch._C._peek_should_skip_torch_function()
        if leaked:
            torch._C._set_skip_next_torch_function(False)
        super().tearDown()
        self.assertFalse(leaked, "skip_next TLS leaked from test")

    @staticmethod
    def _filter_log(call_log, allowed_qualnames):
        return [e for e in call_log if e[0] in allowed_qualnames]

    @parametrize(
        "op",
        [torch.atleast_1d, torch.atleast_2d, torch.atleast_3d, torch.meshgrid],
        name_fn=lambda op: op.__name__,
    )
    @parametrize("form", ["single", "variadic", "list", "tuple"])
    @torch.compiler.disable(reason="Dynamo tracing changes the override call log")
    def test_redispatch_with_tensor_sequence(self, op, form):
        def args(x):
            if form == "single":
                return (x,)
            if form == "variadic":
                return (x, x)
            if form == "list":
                return ([x],)
            return ((x,),)

        tensor = torch.tensor(1.0)
        calls = []
        wrapped = RedispatchTensor(tensor, call_log=calls)
        kwargs = {"indexing": "xy"} if op is torch.meshgrid else {}
        result = op(*args(wrapped), **kwargs)
        self.assertEqual(calls, [(op.__qualname__, (RedispatchTensor,))])
        with torch._C.DisableTorchFunction():
            self.assertEqual(result, op(*args(tensor), **kwargs))

    @skipIfTorchDynamo("tests exact eager __torch_function__ redispatch and skip_next TLS")
    def test_fast_path_redispatch_consumes_skip_next(self):
        mode_seen = []

        class Mode(torch.overrides.TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                mode_seen.append(func.__name__)
                return func(*args, **(kwargs or {}))

        a, b = torch.arange(3, dtype=torch.float32), torch.ones(3, dtype=torch.float32)
        # Outside Mode: directly exercises can_use_fast_path's !peek_skip_next() guard.
        self.assertEqual(torch.overrides.redispatch_function(torch.add, (), (a, b), {}), a + b)
        # Inside Mode: verifies no leaked skip_next flag suppresses Mode on the next op.
        with Mode():
            r1 = torch.add(a, b)
            r2 = torch.overrides.redispatch_function(torch.add, (), (a, b), {})
        self.assertEqual((r1, r2), (a + b, a + b))
        self.assertEqual(mode_seen, ["add"])

    @skipIfTorchDynamo("tests exact eager __torch_function__ redispatch on scalar fast paths")
    def test_scalar_fast_path_redispatch_consumes_skip_next(self):
        mode_seen = []

        class Mode(torch.overrides.TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                mode_seen.append(func.__name__)
                return func(*args, **(kwargs or {}))

        a = torch.tensor([1.0, 2.0])
        # Verify redispatch_function does not leak skip_next before Mode runs,
        # and that Mode intercepts +, ==, > (catching a missing guard on __eq__).
        self.assertEqual(
            torch.overrides.redispatch_function(torch.Tensor.__eq__, (), (a, 1), {}),
            torch.tensor([True, False]),
        )
        with Mode():
            _ = a + 1
            _ = a == 1
            _ = a > 1
        self.assertEqual(mode_seen, ["add", "__eq__", "gt"])

    def test_simple(self):
        call_log = []
        x = RedispatchTensor(torch.ones(1), call_log=call_log)
        ret = bar(x)
        self.assertIs(ret, x)
        filtered = self._filter_log(call_log, {"bar"})
        call_log_str = '\n'.join(f"{entry[0]}" for entry in filtered)
        self.assertExpectedInline(call_log_str, """bar""")

    def test_const_data_ptr(self):
        x = torch.ones(1)
        wrapped = RedispatchTensor(x)
        self.assertEqual(wrapped.const_data_ptr(), x.const_data_ptr())
        self.assertEqual(len(wrapped.call_log), 1)

    def test_skip_to_inner(self):
        call_log = []
        x = RedispatchTensor(torch.full((1,), 1), call_log=call_log)
        y = RedispatchTensor(torch.full((1,), 2), call_log=call_log)
        z = RedispatchTensor(torch.full((1,), 3), call_log=call_log)
        ret = foo(x, y, z)

        # Key behavior: redispatch skips dispatch for foo once,
        # but then the + operations inside foo DO dispatch to __torch_function__
        # So we should see: foo, then add (from a+b), then add (from temp+c)
        # Snapshot the log before assertEqual triggers more __torch_function__ calls.
        filtered = self._filter_log(call_log, {"foo", "TensorBase.add"})
        call_log_str = '\n'.join(f"{entry[0]}: {entry[1]}" for entry in filtered)
        self.assertEqual(ret, torch.full((1,), 6))
        self.assertExpectedInline(call_log_str, """\
foo: (<class 'torch.testing._internal.common_subclass.RedispatchTensor'>,)
TensorBase.add: (<class 'torch.testing._internal.common_subclass.RedispatchTensor'>,)
TensorBase.add: (<class 'torch.testing._internal.common_subclass.RedispatchTensor'>,)""")

    def test_mode_with_redispatch(self):
        call_log = []

        class LoggingMode(TorchFunctionMode):
            def __torch_function__(self, func, types, args, kwargs=None):
                call_log.append(func.__name__)
                return redispatch_function(func, types, args, kwargs)

        x = torch.tensor([1.0])
        y = torch.tensor([2.0])
        z = torch.tensor([3.0])

        with LoggingMode():
            ret = foo(x, y, z)

        self.assertEqual(ret, torch.tensor([6.0]))
        # Without 'with self:', mode only sees the outer call
        filtered = [n for n in call_log if n in ("foo", "add")]
        self.assertEqual(filtered, ['foo'])

    def test_mode_with_redispatch_reentrant(self):
        call_log = []

        class LoggingMode(TorchFunctionMode):
            def __torch_function__(self, func, types, args, kwargs=None):
                call_log.append(func.__name__)
                # Re-enable mode for inner calls
                with self:
                    return redispatch_function(func, types, args, kwargs)

        x = torch.tensor([1.0])
        y = torch.tensor([2.0])
        z = torch.tensor([3.0])

        with LoggingMode():
            ret = foo(x, y, z)

        self.assertEqual(ret, torch.tensor([6.0]))
        # With 'with self:', mode sees outer call and inner add operations
        filtered = [n for n in call_log if n in ("foo", "add")]
        self.assertEqual(filtered, ['foo', 'add', 'add'])


class TestTorchFunctionRedispatchOpsDevice(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @ops([op for op in op_db if not op.has_nondeterministic_output])
    @skipOps({
        # Disabled due to CI failures; see #190241
        skip("nn.functional.conv_transpose3d", dtypes=(torch.float16, torch.bfloat16, torch.complex32)),
        # dot_xpu_mkl does not support integer types;
        # see https://github.com/intel/torch-xpu-ops/issues/5049
        skip("__rmatmul__", device_type="xpu", dtypes=(torch.int8, torch.uint8)),
        skip("tensordot", device_type="xpu", dtypes=(torch.int8, torch.uint8)),
    })
    def test_redispatch(self, device, dtype, op):
        if op.has_nondeterministic_output:
            self.skipTest("output is nondeterministic; not comparable across calls")

        def clone_and_wrap(x):
            if isinstance(x, torch.Tensor):
                x = x.detach()
                if x.layout == torch.strided:
                    x = clone_preserve_strides_offset(x)
                else:
                    x = clone_input(x)
                return RedispatchTensor(x)
            return x

        def clone_only(x):
            if isinstance(x, torch.Tensor):
                x = x.detach()
                if x.layout == torch.strided:
                    return clone_preserve_strides_offset(x)
                return clone_input(x)
            return x

        for sample in op.sample_inputs(device=device, dtype=dtype):
            # Wrap only sample.input in RedispatchTensor so
            # __torch_function__ fires. Clone args/kwargs without wrapping
            # because some ops pass auxiliary tensors (e.g. spacing, bins)
            # through C++ arg parsing that rejects subclasses.
            wrapped = SampleInput(
                clone_and_wrap(sample.input),
                args=tree_map(clone_only, sample.args),
                kwargs=tree_map(clone_only, sample.kwargs),
            )

            expect = op(sample.input, *sample.args, **sample.kwargs)
            actual = op(wrapped.input, *wrapped.args, **wrapped.kwargs)

            with torch._C.DisableTorchFunction():
                self.assertEqual(expect, actual)


instantiate_device_type_tests(TestTorchFunctionRedispatchOpsDevice, globals(), allow_xpu=True)


if __name__ == '__main__':
    run_tests()
