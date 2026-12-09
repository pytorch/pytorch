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
addmm_default = CallFunction(aten.addmm.default, KeywordArg('inp'), KeywordArg('x'), KeywordArg('m2'), beta=KeywordArg('beta'), alpha=KeywordArg('alpha'))
addmm_relu_pattern = CallFunction(aten.relu.default, addmm_default, _users=0)


reshape_default = CallFunction(aten.reshape.default, KeywordArg('x'), Ignored())
addmm_default = CallFunction(aten.addmm.default, KeywordArg('inp'), reshape_default, KeywordArg('m2'), beta=KeywordArg('beta'), alpha=KeywordArg('alpha'))
reshape_default_1 = CallFunction(aten.reshape.default, addmm_default, Ignored())
addmm_relu_pattern_nd = CallFunction(aten.relu.default, reshape_default_1, _users=0)
