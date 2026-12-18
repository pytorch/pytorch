from typing import Literal, NamedTuple


COPY_LAYOUTS = ("matrix", "vector", "tma", "payload", "generic", "dense", "convert")


CPU_SCALAR_INPUTS = {
    "logaddexp": (),
    "logaddexp2": (),
    "addcdiv": (),
    "addcmul": (2,),
    "lerp.Tensor": (2,),
}


class ArithmeticSpec(NamedTuple):
    name: str
    nin: int
    recipe: Literal["explicit", "int_to_float"] = "explicit"
    aot: bool = True


ARITHMETIC_SPECS = (
    ArithmeticSpec("neg", 1),
    ArithmeticSpec("abs", 1),
    ArithmeticSpec("sign", 1),
    ArithmeticSpec("floor", 1),
    ArithmeticSpec("ceil", 1),
    ArithmeticSpec("trunc", 1),
    ArithmeticSpec("round", 1),
    ArithmeticSpec("frac", 1),
    ArithmeticSpec("exp", 1, "int_to_float"),
    ArithmeticSpec("exp2", 1, "int_to_float"),
    ArithmeticSpec("expm1", 1, "int_to_float"),
    ArithmeticSpec("log", 1, "int_to_float"),
    ArithmeticSpec("log2", 1, "int_to_float"),
    ArithmeticSpec("log10", 1, "int_to_float"),
    ArithmeticSpec("log1p", 1, "int_to_float"),
    ArithmeticSpec("sqrt", 1, "int_to_float"),
    ArithmeticSpec("rsqrt", 1, "int_to_float"),
    ArithmeticSpec("reciprocal", 1, "int_to_float"),
    ArithmeticSpec("sin", 1, "int_to_float"),
    ArithmeticSpec("cos", 1, "int_to_float"),
    ArithmeticSpec("tan", 1, "int_to_float"),
    ArithmeticSpec("asin", 1, "int_to_float"),
    ArithmeticSpec("acos", 1, "int_to_float"),
    ArithmeticSpec("atan", 1, "int_to_float"),
    ArithmeticSpec("tanh", 1, "int_to_float"),
    ArithmeticSpec("erf", 1, "int_to_float"),
    ArithmeticSpec("erfc", 1, "int_to_float"),
    ArithmeticSpec("sigmoid", 1, "int_to_float"),
    ArithmeticSpec("sinh", 1, "int_to_float"),
    ArithmeticSpec("cosh", 1, "int_to_float"),
    ArithmeticSpec("asinh", 1, "int_to_float"),
    ArithmeticSpec("acosh", 1, "int_to_float"),
    ArithmeticSpec("atanh", 1, "int_to_float"),
    ArithmeticSpec("silu", 1),
    ArithmeticSpec("mish", 1),
    ArithmeticSpec("deg2rad", 1, "int_to_float"),
    ArithmeticSpec("rad2deg", 1, "int_to_float"),
    ArithmeticSpec("sinc", 1, "int_to_float"),
    ArithmeticSpec("special_entr", 1),
    ArithmeticSpec("angle", 1),
    ArithmeticSpec("add.Tensor", 2),
    ArithmeticSpec("sub.Tensor", 2),
    ArithmeticSpec("rsub.Tensor", 2),
    ArithmeticSpec("mul.Tensor", 2),
    ArithmeticSpec("div.Tensor", 2),
    ArithmeticSpec("maximum", 2),
    ArithmeticSpec("minimum", 2),
    ArithmeticSpec("fmax", 2),
    ArithmeticSpec("fmin", 2),
    ArithmeticSpec("atan2", 2),
    ArithmeticSpec("hypot", 2),
    ArithmeticSpec("logaddexp", 2),
    ArithmeticSpec("logaddexp2", 2),
    ArithmeticSpec("xlogy.Tensor", 2),
    ArithmeticSpec("pow.Tensor_Tensor", 2),
    ArithmeticSpec("clamp_min.Tensor", 2),
    ArithmeticSpec("clamp_max.Tensor", 2),
    ArithmeticSpec("special_xlog1py", 2),
    ArithmeticSpec("heaviside", 2),
    ArithmeticSpec("addcmul", 3),
    ArithmeticSpec("addcdiv", 3),
    ArithmeticSpec("lerp.Tensor", 3),
)
