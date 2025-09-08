import paddle
from paddle import core, static
from typing import *


def build_softmax_program(dtype="float16"):

    def build_softmax_program_impl(shape: List[int|Tuple[int,int]]):
        if len(shape) != 2:
            raise ValueError("shape must be of length 2")
        actual_shape = [i if isinstance(i, int) else -1 for i in shape]
        shape = actual_shape

        main_program = static.Program()
        startup_program = static.Program()
        with static.program_guard(
            main_program=main_program,
            startup_program=startup_program
        ):
            x = static.data(name="x", shape=shape, dtype=dtype)
            max_num = paddle.max(x, -1, keepdim=True)
            sub_num = x - max_num
            exp_num = paddle.exp(sub_num)
            exp_sum = paddle.sum(exp_num, -1, dtype=dtype, keepdim=True)
            out = paddle.divide(exp_num, exp_sum)
            core.pir.ops.fetch(out, "out", 0)
        return main_program, startup_program, out
    
    return build_softmax_program_impl

def build_layernorm_program(dtype="float16"):
    def build_layernorm_program_impl(shape: List[int|Tuple[int,int]]):
        if len(shape) != 2:
            raise ValueError("shape must be of length 2")
        actual_shape = [i if isinstance(i, int) else -1 for i in shape]
        shape = actual_shape
        main_program = static.Program()
        startup_program = static.Program()
        with static.program_guard(main_program=main_program, startup_program=startup_program):
            x = static.data(name="x", shape=shape, dtype=dtype)
            sum_val = paddle.sum(x, -1, dtype=dtype, keepdim=True)
            divide_num = paddle.full([1], 1024, dtype=dtype)
            mean_val = sum_val / divide_num
            sub_num = x - mean_val
            pow_val = paddle.pow(x, 2.0)
            pow_sum = paddle.sum(pow_val, [-1], dtype=dtype, keepdim=True)
            variance_val = pow_sum / divide_num
            add_num = paddle.full([1], 1e-6, dtype=dtype)
            add_val = variance_val + add_num
            rsqrt_val = paddle.rsqrt(add_val)
            out = rsqrt_val * sub_num
            core.pir.ops.fetch(out, "out", 0)
        return main_program, startup_program, out
    return build_layernorm_program_impl


def build_RMSNorm_program(dtype="float16"):
    def build_RMSNorm_program_impl(shape: List[int|Tuple[int,int]]):
        if len(shape) != 2:
            raise ValueError("shape must be of length 2")
        actual_shape = [i if isinstance(i, int) else -1 for i in shape]
        shape = actual_shape
        main_program = static.Program()
        startup_program = static.Program()

        with static.program_guard(main_program=main_program, startup_program=startup_program):
            x = static.data(name="x", shape=shape, dtype=dtype)
            pow_val = paddle.pow(x, 2.0)
            sum_val = paddle.sum(pow_val, -1, dtype=dtype, keepdim=True)
            divide_num = paddle.full([1], shape[1], dtype=dtype)
            div_val = sum_val / divide_num
            add_num = paddle.full([1], 1e-6, dtype=dtype)
            add_val = div_val + add_num
            rsqrt_val = paddle.rsqrt(add_val)
            out = rsqrt_val * x
            core.pir.ops.fetch(out, "out", 0)
        
        return main_program, startup_program, out
    return build_RMSNorm_program_impl
