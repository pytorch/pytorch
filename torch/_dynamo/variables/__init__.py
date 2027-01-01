"""
This package implements variable tracking and symbolic execution capabilities for Dynamo,
which are essential for converting Python code into FX graphs. It provides a comprehensive
set of variable types that handle different Python constructs during tracing.

Each variable type (like BuiltinVariable, TensorVariable, NNModuleVariable, etc.) is responsible
for tracking and symbolically executing operations on specific Python objects. This enables
Dynamo to:
- Track the flow of values through Python code
- Maintain correct semantics during graph conversion
- Handle complex Python features like context managers, iterators, and custom objects
- Support both eager and symbolic execution modes

The VariableTracker base class provides the foundation for all variable types, with each
subclass implementing specific behavior for different Python constructs. This modular design
allows Dynamo to accurately trace and optimize Python code while preserving its semantics.
"""

from torch import _has_frozendict

from .base import VariableTracker
from .builtin import (
    BoolBuiltinVariable,
    BuiltinVariable,
    ByteArrayBuiltinVariable,
    BytesBuiltinVariable,
    ComplexBuiltinVariable,
    DictBuiltinVariable,
    FloatBuiltinVariable,
    FrozenSetBuiltinVariable,
    GetAttrBuiltinVariable,
    HasAttrBuiltinVariable,
    IntBuiltinVariable,
    IterBuiltinVariable,
    ListBuiltinVariable,
    SetAttrBuiltinVariable,
    SetBuiltinVariable,
    StrBuiltinVariable,
    TupleBuiltinVariable,
    TypeVariable,
)
from .constant import ConstantVariable
from .ctx_manager import (
    AcceleratorDeviceIndexVariable,
    CatchWarningsCtxManagerVariable,
    ContextWrappingVariable,
    CUDADeviceVariable,
    CudagraphOverrideVariable,
    DisabledSavedTensorsHooksVariable,
    DualLevelContextManager,
    DynamoConfigPatchVariable,
    ErrorOnGraphBreakVariable,
    FSDPParamGroupUseTrainingStateVariable,
    FxTracebackAnnotateVariable,
    GenericContextWrappingVariable,
    get_device_context_manager,
    GradIncrementNestingCtxManagerVariable,
    GradInplaceRequiresGradCtxManagerVariable,
    GradModeVariable,
    InferenceModeVariable,
    JvpIncrementNestingCtxManagerVariable,
    register_device_context_manager,
    SDPAKernelVariable,
    SetFwdGradEnabledContextManager,
    TemporarilyPopInterpreterStackCtxManagerVariable,
    VmapIncrementNestingCtxManagerVariable,
    WithEnterFunctionVariable,
    WithExitFunctionVariable,
    XPUDeviceVariable,
)
from .deques import DequeIteratorVariable, DequeReverseIteratorVariable, DequeVariable
from .descriptors import (
    BoundBuiltinMethodVariable,
    ClassMethodDescriptorVariable,
    ClassMethodVariable,
    GetSetDescriptorVariable,
    MemberDescriptorVariable,
    MethodDescriptorVariable,
    MethodWrapperVariable,
    PropertyVariable,
    StaticMethodVariable,
    TupleGetterVariable,
    WrapperDescriptorVariable,
)
from .dicts import (
    ConstDictVariable,
    DictItemsVariable,
    DictKeysVariable,
    DictValuesVariable,
    DunderDictVariable,
    MappingProxyVariable,
    NNModuleHooksDictVariable,
    OrderedDictVariable,
)
from .distributed import BackwardHookVariable, DistributedVariable
from .exception import (
    AttributeErrorVariable,
    ExceptionVariable,
    FrameSummaryVariable,
    NameErrorVariable,
    StopIterationVariable,
    TracebackVariable,
)
from .functions import (
    BaseUserFunctionVariable,
    CollectionsNamedTupleFunction,
    CreateTMADescriptorExperimentalVariable,
    CreateTMADescriptorStableVariable,
    FunctionDecoratedByContextlibContextManagerVariable,
    FunctionWrapperVariable,
    FunctoolsPartialVariable,
    InspectSignatureVariable,
    LocalGeneratorFunctionVariable,
    LocalGeneratorObjectVariable,
    LruCacheWrapperVariable,
    MethodTypeVariable,
    NestedUserFunctionVariable,
    PolyfilledFunctionVariable,
    PyTreeGetNodeTypeFunctionVariable,
    PyTreeTreeIsLeafFunctionVariable,
    SkipFunctionVariable,
    SparseTensorCreationSkipVariable,
    TMADescriptorExperimentalVariable,
    TMADescriptorStableVariable,
    TritonSetAllocatorVariable,
    UserFunctionVariable,
    UserMethodVariable,
    WrapperUserFunctionVariable,
    WrapperUserMethodVariable,
)
from .higher_order_ops import (
    FunctionalCallVariable,
    FunctorchHigherOrderVariable,
    ReparametrizeModuleCallVariable,
    TorchHigherOrderOperatorVariable,
)
from .iter import (
    ChainVariable,
    CountIteratorVariable,
    FilterVariable,
    IteratorVariable,
    ItertoolsVariable,
    MapVariable,
    RepeatIteratorVariable,
    ZipLongestVariable,
    ZipVariable,
)
from .lazy import LazyConstantVariable, LazyVariableTracker
from .lists import (
    ByteArrayIteratorVariable,
    ByteArrayVariable,
    ListIteratorVariable,
    ListReverseIteratorVariable,
    ListVariable,
    SliceVariable,
)
from .memory import CUDAMemPoolContextVariable, CUDAMemPoolVariable
from .misc import (
    AutogradFunctionContextVariable,
    AutogradFunctionVariable,
    CallMethodVariable,
    CellVariable,
    ContextVarVariable,
    DeletedVariable,
    GetAttrVariable,
    LambdaVariable,
    NewGlobalVariable,
    NumpyVariable,
    PythonModuleVariable,
    RandomClassVariable,
    RandomVariable,
    StringFormatVariable,
    SuperVariable,
    TypingVariable,
    UnknownVariable,
    WeakRefVariable,
)
from .nn_module import (
    FSDPManagedNNModuleVariable,
    NNModuleVariable,
    UnspecializedBuiltinNNModuleVariable,
    UnspecializedNNModuleVariable,
)
from .optimizer import OptimizerVariable
from .ranges import RangeVariable
from .sdpa import SDPAParamsVariable
from .sets import (
    DictKeySetVariable,
    FrozensetVariable,
    OrderedSetClassVariable,
    OrderedSetVariable,
    SetVariable,
)
from .streams import (
    CudaStreamVariable,
    EventVariable,
    StreamContextVariable,
    StreamVariable,
)
from .tensor import (
    DataPtrVariable,
    FakeItemVariable,
    NumpyNdarrayVariable,
    SymNodeVariable,
    TensorVariable,
    UnspecializedPythonVariable,
    UntypedStorageVariable,
)
from .torch import TorchCtxManagerClassVariable, TorchInGraphFunctionVariable
from .torch_function import TensorWithTFOverrideVariable
from .tuples import SizeVariable, TupleIteratorVariable, TupleVariable
from .user_defined import (
    DefaultDictVariable,
    FrozenDataClassVariable,
    InspectVariable,
    NamedTupleVariable,
    RemovableHandleVariable,
    SimpleNamespaceVariable,
    StructSequenceVariable,
    UserDefinedClassVariable,
    UserDefinedConstantVariable,
    UserDefinedDefaultDictVariable,
    UserDefinedDequeVariable,
    UserDefinedDictVariable,
    UserDefinedExceptionClassVariable,
    UserDefinedExceptionObjectVariable,
    UserDefinedFrozensetVariable,
    UserDefinedListVariable,
    UserDefinedObjectVariable,
    UserDefinedOrderedDictVariable,
    UserDefinedSetVariable,
    UserDefinedTupleVariable,
    UserDefinedVariable,
)


__all__ = [
    "AcceleratorDeviceIndexVariable",
    "AttributeErrorVariable",
    "AutogradFunctionContextVariable",
    "AutogradFunctionVariable",
    "BackwardHookVariable",
    "TypeVariable",
    "IntBuiltinVariable",
    "FloatBuiltinVariable",
    "ComplexBuiltinVariable",
    "BoolBuiltinVariable",
    "StrBuiltinVariable",
    "BytesBuiltinVariable",
    "TupleBuiltinVariable",
    "SetBuiltinVariable",
    "FrozenSetBuiltinVariable",
    "BuiltinVariable",
    "ByteArrayBuiltinVariable",
    "ByteArrayIteratorVariable",
    "ByteArrayVariable",
    "CallMethodVariable",
    "CatchWarningsCtxManagerVariable",
    "CellVariable",
    "ConstantVariable",
    "ConstDictVariable",
    "ContextVarVariable",
    "ContextWrappingVariable",
    "ChainVariable",
    "CountIteratorVariable",
    "CreateTMADescriptorExperimentalVariable",
    "CreateTMADescriptorStableVariable",
    "CUDADeviceVariable",
    "CUDAMemPoolContextVariable",
    "CUDAMemPoolVariable",
    "CudagraphOverrideVariable",
    "DataPtrVariable",
    "DefaultDictVariable",
    "DeletedVariable",
    "DictBuiltinVariable",
    "DictKeySetVariable",
    "DynamoConfigPatchVariable",
    "ErrorOnGraphBreakVariable",
    "FakeItemVariable",
    "get_device_context_manager",
    "GetAttrBuiltinVariable",
    "GetAttrVariable",
    "GradModeVariable",
    "HasAttrBuiltinVariable",
    "InspectSignatureVariable",
    "InspectVariable",
    "IterBuiltinVariable",
    "IteratorVariable",
    "ItertoolsVariable",
    "LambdaVariable",
    "LazyConstantVariable",
    "LazyVariableTracker",
    "ListBuiltinVariable",
    "ListIteratorVariable",
    "ListReverseIteratorVariable",
    "ListVariable",
    "MappingProxyVariable",
    "NameErrorVariable",
    "NamedTupleVariable",
    "NestedUserFunctionVariable",
    "NewGlobalVariable",
    "NNModuleVariable",
    "NumpyNdarrayVariable",
    "NumpyVariable",
    "OptimizerVariable",
    "OrderedDictVariable",
    "PolyfilledFunctionVariable",
    "PythonModuleVariable",
    "RangeVariable",
    "register_device_context_manager",
    "RemovableHandleVariable",
    "RepeatIteratorVariable",
    "SDPAParamsVariable",
    "SetAttrBuiltinVariable",
    "SimpleNamespaceVariable",
    "SkipFunctionVariable",
    "SliceVariable",
    "StopIterationVariable",
    "StringFormatVariable",
    "StructSequenceVariable",
    "SuperVariable",
    "TemporarilyPopInterpreterStackCtxManagerVariable",
    "TensorVariable",
    "TMADescriptorExperimentalVariable",
    "TMADescriptorStableVariable",
    "TorchCtxManagerClassVariable",
    "TorchInGraphFunctionVariable",
    "TupleVariable",
    "UnknownVariable",
    "UnspecializedNNModuleVariable",
    "UnspecializedPythonVariable",
    "UntypedStorageVariable",
    "UserDefinedClassVariable",
    "UserDefinedObjectVariable",
    "UserDefinedTupleVariable",
    "UserFunctionVariable",
    "UserMethodVariable",
    "VariableTracker",
    "WithEnterFunctionVariable",
    "WithExitFunctionVariable",
    "XPUDeviceVariable",
    "ZipLongestVariable",
]


if _has_frozendict:
    from ._builtin_constructors import FrozenDictBuiltinVariable
    from .dicts import FrozenDictVariable

    __all__.extend(["FrozenDictBuiltinVariable", "FrozenDictVariable"])
