"""The modules the executor names, imported here.

The executor (the ``torch._rust`` extension) never runs an import: it takes a
module it names from the interpreter's table of loaded modules, and a name it
does not find there is an error (``torch/_rust/src/exec/interp.rs``). So every
module it names is imported by this file, with import statements of this
package, where the first function is put on the VM (``torch.vm``'s
``_load_names``): not when ``torch`` or ``torch.vm`` is imported, and on no
call. A test holds the names the executor's source asks for against this
list. Where the executor is entered without that (its own doors, used
directly), it loads a name it does not find by the interpreter's import
function, which is not the ``builtins.__import__`` a program may have set.
"""

import _abc  # noqa: F401
import abc  # noqa: F401
import bisect  # noqa: F401
import builtins  # noqa: F401
import collections  # noqa: F401
import contextlib  # noqa: F401
import contextvars  # noqa: F401
import decimal  # noqa: F401
import dis  # noqa: F401
import fractions  # noqa: F401
import functools  # noqa: F401
import gc  # noqa: F401
import itertools  # noqa: F401
import math  # noqa: F401
import operator  # noqa: F401
import re  # noqa: F401
import sys  # noqa: F401
import types  # noqa: F401
import typing  # noqa: F401

import torch
import torch._C
import torch._dynamo.trace_rules
import torch._rust_inductor
import torch._rust_inductor.logtrace
import torch.nn
import torch.nn.functional
import torch.utils._python_dispatch
import torch.utils._pytree  # noqa: F401


# Named by the executor and not required: where it is not installed the
# executor's tables have no entry for it.
try:
    import numpy  # noqa: F401
except ImportError:
    pass
