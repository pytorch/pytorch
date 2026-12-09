# noqa: F401, E501
# This is an auto-generated file. Please do not modify it by hand.
# To re-generate, run:
# cd ~/pytorch && python torchgen/fuse/gen_patterns.py

import torch
import torch._inductor
import operator

aten = torch.ops.aten
prims = torch.ops.prims

from torch._inductor.pattern_matcher import (
   Arg,
   CallFunction,
   CallFunctionVarArgs,
   CallMethod,
   CallMethodVarArgs,
   CallModule,
   CallModuleVarArgs,
   CanonicalDims,
   ExclusiveKeywordArg,
   GetAttr,
   Ignored,
   KeywordArg,
   ListOf,
   MultiOutputPattern,
   PatternExpr,
   RepeatedExpr,
   _TargetArgsExpr,
   _TargetExpr,
   _TargetExprVarArgs,
)
addmm_default = CallFunction(aten.addmm.default, KeywordArg('inp'), KeywordArg('x'), KeywordArg('m2'), beta=KeywordArg('beta'), alpha=KeywordArg('alpha'), _users=4)
mul_Tensor = CallFunction(aten.mul.Tensor, addmm_default, Ignored())
mul_Tensor_1 = CallFunction(aten.mul.Tensor, addmm_default, addmm_default)
mul_Tensor_2 = CallFunction(aten.mul.Tensor, mul_Tensor_1, addmm_default)
mul_Tensor_3 = CallFunction(aten.mul.Tensor, mul_Tensor_2, Ignored())
add_Tensor = CallFunction(aten.add.Tensor, addmm_default, mul_Tensor_3)
mul_Tensor_4 = CallFunction(aten.mul.Tensor, add_Tensor, Ignored())
tanh_default = CallFunction(aten.tanh.default, mul_Tensor_4)
add_Tensor_1 = CallFunction(aten.add.Tensor, tanh_default, Ignored())
addmm_gelu_pattern = CallFunction(aten.mul.Tensor, mul_Tensor, add_Tensor_1, _users=0)


reshape_default = CallFunction(aten.reshape.default, KeywordArg('x'), Ignored())
addmm_default = CallFunction(aten.addmm.default, KeywordArg('inp'), reshape_default, KeywordArg('m2'), beta=KeywordArg('beta'), alpha=KeywordArg('alpha'))
reshape_default_1 = CallFunction(aten.reshape.default, addmm_default, Ignored(), _users=4)
mul_Tensor = CallFunction(aten.mul.Tensor, reshape_default_1, Ignored())
mul_Tensor_1 = CallFunction(aten.mul.Tensor, reshape_default_1, reshape_default_1)
mul_Tensor_2 = CallFunction(aten.mul.Tensor, mul_Tensor_1, reshape_default_1)
mul_Tensor_3 = CallFunction(aten.mul.Tensor, mul_Tensor_2, Ignored())
add_Tensor = CallFunction(aten.add.Tensor, reshape_default_1, mul_Tensor_3)
mul_Tensor_4 = CallFunction(aten.mul.Tensor, add_Tensor, Ignored())
tanh_default = CallFunction(aten.tanh.default, mul_Tensor_4)
add_Tensor_1 = CallFunction(aten.add.Tensor, tanh_default, Ignored())
addmm_gelu_pattern_nd = CallFunction(aten.mul.Tensor, mul_Tensor, add_Tensor_1, _users=0)


addmm_default = CallFunction(aten.addmm.default, KeywordArg('inp'), KeywordArg('x'), KeywordArg('m2'), beta=KeywordArg('beta'), alpha=KeywordArg('alpha'))
convert_element_type_default = CallFunction(prims.convert_element_type.default, addmm_default, Ignored(), _users=4)
mul_Tensor = CallFunction(aten.mul.Tensor, convert_element_type_default, Ignored())
mul_Tensor_1 = CallFunction(aten.mul.Tensor, convert_element_type_default, convert_element_type_default)
mul_Tensor_2 = CallFunction(aten.mul.Tensor, mul_Tensor_1, convert_element_type_default)
mul_Tensor_3 = CallFunction(aten.mul.Tensor, mul_Tensor_2, Ignored())
add_Tensor = CallFunction(aten.add.Tensor, convert_element_type_default, mul_Tensor_3)
mul_Tensor_4 = CallFunction(aten.mul.Tensor, add_Tensor, Ignored())
tanh_default = CallFunction(aten.tanh.default, mul_Tensor_4)
add_Tensor_1 = CallFunction(aten.add.Tensor, tanh_default, Ignored())
mul_Tensor_5 = CallFunction(aten.mul.Tensor, mul_Tensor, add_Tensor_1)
addmm_gelu_pattern_half = CallFunction(prims.convert_element_type.default, mul_Tensor_5, Ignored(), _users=0)


reshape_default = CallFunction(aten.reshape.default, KeywordArg('x'), Ignored())
addmm_default = CallFunction(aten.addmm.default, KeywordArg('inp'), reshape_default, KeywordArg('m2'), beta=KeywordArg('beta'), alpha=KeywordArg('alpha'))
reshape_default_1 = CallFunction(aten.reshape.default, addmm_default, Ignored())
convert_element_type_default = CallFunction(prims.convert_element_type.default, reshape_default_1, Ignored(), _users=4)
mul_Tensor = CallFunction(aten.mul.Tensor, convert_element_type_default, Ignored())
mul_Tensor_1 = CallFunction(aten.mul.Tensor, convert_element_type_default, convert_element_type_default)
mul_Tensor_2 = CallFunction(aten.mul.Tensor, mul_Tensor_1, convert_element_type_default)
mul_Tensor_3 = CallFunction(aten.mul.Tensor, mul_Tensor_2, Ignored())
add_Tensor = CallFunction(aten.add.Tensor, convert_element_type_default, mul_Tensor_3)
mul_Tensor_4 = CallFunction(aten.mul.Tensor, add_Tensor, Ignored())
tanh_default = CallFunction(aten.tanh.default, mul_Tensor_4)
add_Tensor_1 = CallFunction(aten.add.Tensor, tanh_default, Ignored())
mul_Tensor_5 = CallFunction(aten.mul.Tensor, mul_Tensor, add_Tensor_1)
addmm_gelu_pattern_half_nd = CallFunction(prims.convert_element_type.default, mul_Tensor_5, Ignored(), _users=0)
