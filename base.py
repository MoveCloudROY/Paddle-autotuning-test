import os

# os.environ['FLAGS_cinn_parallel_compile_thread'] = '1'
os.environ['FLAGS_cinn_new_group_scheduler'] = '1'
os.environ['FLAGS_group_schedule_tiling_first'] = '1' # deprecated
os.environ['FLAGS_prim_all'] = 'true'
os.environ['FLAGS_enable_pir_api'] = '1'
os.environ['FLAGS_use_cinn'] = '1'
os.environ['FLAGS_enable_cinn_compile_cache'] = '0'
os.environ['FLAGS_cinn_measure_kernel_time'] = '1'
os.environ['FLAGS_cinn_tile_config_filename_label'] = '/home/chenxianjie/configs/tile_config/'
# os.environ['FLAGS_print_ir'] = '1'
# os.environ['GLOG_v'] = '3'

import paddle
import ops
import numpy

paddle.enable_static()
exe = paddle.static.Executor()

prog, init, _ = ops.build_softmax_program(dtype="float32")(shape=[128,128])
exe.run(init)

x = numpy.random.random(size=(128, 128)).astype('float32')
y, = exe.run(prog, feed={"x":x}, fetch_list=["out"])

print(y)




