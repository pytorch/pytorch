"""
RandomClassVariable and RandomVariable: the random.Random class and its
instances, traced with a copy of the generator state.
"""

import inspect
import itertools
import random
from random import Random
from typing import Any, TYPE_CHECKING

from torch._dynamo.variables.tuples import TupleVariable

from .. import graph_break_hints, variables
from ..exc import raise_value_error, unimplemented
from ..utils import check_positional, no_keywords, unpack_iterable
from .base import Method, VariableTracker
from .object_protocol import python_constant_repr_impl
from .user_defined import call_random_fn, RandomCallOnSource


if TYPE_CHECKING:
    from torch._dynamo.codegen import PyCodegen
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase


class RandomClassVariable(VariableTracker):
    """random.Random"""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def python_type(self) -> type:
        return type

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> "RandomVariable":
        if len(args) > 1 or kwargs:
            unimplemented(
                gb_type="random.Random() with improper arguments",
                context=f"args: {args}, kwargs: {kwargs}",
                explanation="random.Random() with > 1 arg or with kwargs is not supported.",
                hints=[
                    *graph_break_hints.USER_ERROR,
                ],
            )
        seed = variables.ConstantVariable.create(None) if len(args) == 0 else args[0]
        return RandomVariable.create_from_seed(seed)

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return python_constant_repr_impl(self, tx)


class RandomVariable(VariableTracker):
    """random.Random()

    Implemented by wrapping a VariableTracker around a random.Random object.
    The supported methods for the random.Random object cannot be overridden.
    Assumes that random objects behave the same given a set seed or state.
    """

    _cpython_type = random.Random

    _nonvar_fields = {
        "random",
        *VariableTracker._nonvar_fields,
    }

    _supported_fn_names = {
        "random",
        "randint",
        "randrange",
        "uniform",
    }

    def __init__(
        self,
        rand: random.Random | None = None,
        seed: VariableTracker | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if rand is not None:
            if not self.is_supported_random_obj(rand):
                raise AssertionError(
                    "Unsupported random.Random object with overridden methods"
                )
            self.random = random.Random()
            self.random.setstate(rand.getstate())
        else:
            seed = seed.as_python_constant() if seed is not None else None
            self.random = random.Random(seed)

    @classmethod
    def create_from_seed(cls, seed: VariableTracker) -> "RandomVariable":
        return cls(seed=seed, mutation_type=variables.base.ValueMutationNew())

    def python_type(self) -> type[random.Random]:
        return random.Random

    def as_python_constant(self) -> random.Random:
        return self.random

    @staticmethod
    def is_supported_random_obj(val: Random) -> bool:
        if type(val) is not random.Random:
            return False
        for name in itertools.chain(
            RandomVariable._supported_fn_names, ("seed", "getstate", "setstate")
        ):
            if not hasattr(val, name):
                return False
            meth = getattr(val, name)
            if inspect.isbuiltin(meth):
                # e.g. random.Random.random
                if meth != getattr(random.Random, name).__get__(val):
                    return False
            else:
                if getattr(meth, "__func__", None) is not getattr(random.Random, name):
                    return False
        return True

    @staticmethod
    def check_state(state: tuple[int, tuple[int, ...], float | None]) -> None:
        if type(state) is not tuple:
            raise AssertionError(f"state must be a tuple, got {type(state)}")
        if type(state[0]) is not int:
            raise AssertionError(f"state[0] must be an int, got {type(state[0])}")
        if type(state[1]) is not tuple:
            raise AssertionError(f"state[1] must be a tuple, got {type(state[1])}")
        if not all(type(x) is int for x in state[1]):
            raise AssertionError("all elements of state[1] must be int")
        if state[2] is not None and type(state[2]) is not float:
            raise AssertionError(
                f"state[2] must be None or float, got {type(state[2])}"
            )

    @staticmethod
    def wrap_state(state: tuple[int, tuple[int, ...], float | None]) -> TupleVariable:
        RandomVariable.check_state(state)
        return variables.TupleVariable(
            [
                variables.ConstantVariable.create(state[0]),
                variables.TupleVariable(
                    [variables.ConstantVariable.create(x) for x in state[1]]
                ),
                variables.ConstantVariable.create(state[2]),
            ]
        )

    @staticmethod
    def unwrap_state(
        state: VariableTracker,
    ) -> tuple[int, tuple[int, ...], float | None]:
        state_obj = state.as_python_constant()
        RandomVariable.check_state(state_obj)
        return state_obj

    def seed(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        tx.output.side_effects.mutation(self)
        self.random.seed(
            *[x.as_python_constant() for x in args],
            **{key: val.as_python_constant() for key, val in kwargs.items()},
        )
        return variables.ConstantVariable.create(None)

    def getstate(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return self.wrap_state(self.random.getstate())

    def setstate(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        tx.output.side_effects.mutation(self)
        self.random.setstate(self.unwrap_state(args[0]))
        return variables.ConstantVariable.create(None)

    def shuffle(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        name = "shuffle"
        check_positional(tx, name, len(args), 1, 1)
        no_keywords(tx, name, kwargs)
        seq = args[0].realize()
        tx.output.side_effects.mutation(self)
        # shuffle's permutation depends only on the sequence length and the
        # RNG state, not on the elements, so shuffle a list of indices to
        # both advance the symbolic RNG and obtain the permutation to apply.
        if not hasattr(seq, "items"):
            raise AssertionError("shuffle only supports ListVariable and TupleVariable")
        perm = list(range(len(seq.items)))
        self.random.shuffle(perm)
        tx.output.side_effects.mutation(seq)
        seq.items[:] = [seq.items[i] for i in perm]
        return variables.ConstantVariable.create(None)

    def sample(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        name = "sample"
        check_positional(tx, name, len(args), 2, 2)
        no_keywords(tx, name, kwargs)
        elems = unpack_iterable(tx, args[0])
        k = args[1].as_python_constant()
        if not isinstance(k, int) or k < 0 or k > len(elems):
            raise_value_error(
                tx,
                "Sample larger than population or is negative",
            )
        tx.output.side_effects.mutation(self)
        # Like shuffle, sample's selected positions depend only on the
        # population length and RNG state, so sample over an index range to
        # advance the symbolic RNG and pick the population elements to keep.
        indices = self.random.sample(range(len(elems)), k)
        return variables.ListVariable(
            [elems[i] for i in indices],
            mutation_type=variables.base.ValueMutationNew(),
        )

    def _call_random(self, tx, name, args, kwargs):
        side_effects = tx.output.side_effects
        if self.source is not None and not side_effects.is_modified(self):
            # A draw alone advances the runtime object without scheduling a
            # setstate write-back. Later seed/setstate/shuffle/sample calls can
            # still mark it modified and write back the trace-time state;
            # unseeded state operations retain their existing limitations.
            side_effects.check_allowed_side_effect(self)
            # The incoming state is unknown at trace time, so replay the draw
            # on the runtime object using the shadow only for an example value.
            replay = RandomCallOnSource(self.source, name)
            return call_random_fn(tx, getattr(self.random, name), args, kwargs, replay)
        side_effects.mutation(self)
        state = self.random.getstate()

        def call_random_meth(*args: Any, **kwargs: Any) -> Any:
            r = random.Random()
            r.setstate(state)
            return getattr(r, name)(*args, **kwargs)

        # self.random state not actually updated by call_random_meth, so update here
        # by calling the method
        getattr(self.random, name)(
            *[x.as_python_constant() for x in args],
            **{k: v.as_python_constant() for k, v in kwargs.items()},
        )

        return call_random_fn(tx, call_random_meth, args, kwargs)

    def _random(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return self._call_random(tx, "random", args, kwargs)

    def _randint(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return self._call_random(tx, "randint", args, kwargs)

    def _randrange(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return self._call_random(tx, "randrange", args, kwargs)

    def _uniform(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return self._call_random(tx, "uniform", args, kwargs)

    tp_methods = {
        "seed": Method(seed),
        "getstate": Method(getstate),
        "setstate": Method(setstate),
        "shuffle": Method(shuffle),
        "sample": Method(sample),
        "random": Method(_random),
        "randint": Method(_randint),
        "randrange": Method(_randrange),
        "uniform": Method(_uniform),
    }

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.add_push_null(
            lambda: codegen.extend_output(
                [
                    codegen.create_load_python_module(random),
                    codegen.create_load_attr("Random"),
                ]
            )
        )
        codegen.call_function(0, False)
        # NOTE using add_push_null may result in NULL being duplicated
        # so defer the push_null to call_function
        codegen.dup_top()
        codegen.load_attr("setstate")
        codegen(self.wrap_state(self.random.getstate()))
        codegen.call_function(1, True)
        codegen.pop_top()
