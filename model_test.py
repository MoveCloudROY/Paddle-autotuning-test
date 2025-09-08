import os
os.environ['FLAGS_cinn_subgraph_graphviz_dir'] = "./cinn_graph/"
os.environ['FLAGS_cinn_fusion_groups_graphviz_dir'] = "./cinn_graph/"
os.environ['FLAGS_cinn_pass_visualize_dir'] = "./cinn_graph/"
os.environ['FLAGS_cinn_self_check_accuracy'] = "result.txt"

os.environ['FLAGS_cinn_parallel_compile_thread'] = '1'

# os.environ['GLOG_vmodule'] = "op_mapper_registry=1,parallel_compiler=1"

# os.environ['FLAGS_cinn_pass_visualize_dir'] = "./cinn_graph/"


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


# os.environ['FLAGS_tile_config_policy'] = 'search'

import logging
import paddle
from paddle import nn, core
from paddle.cinn import common
# from paddle.cinn.autotuner import search, tuner_config
import paddle.static as static
import numpy as np
from paddle import _C_ops

from paddle.cinn.autotuner import BFGenerator
from paddle.cinn.autotuner import ModelSearcher
from paddle.cinn.autotuner import SearchOption
import ops
# from models import *

paddle.enable_static()
logging.getLogger().setLevel(logging.INFO)

paddle.enable_static()
# amp_list = paddle.static.amp.CustomOpLists(custom_white_list=['conv2d']) 
candidate_range = {
    "warp_num": (1, 32),
    "tree_reduce_num": (32, 1024),
    # "grid_reduce_num": (32, 512),
    "spatial_inner_num": (1, 4),
}
constraints = {
    lambda x: all((n & (n - 1)) == 0 for n in x),
}

# shape = [1, 3, 224, 224]
# name = "resnet50"
# layout= "NCHW"
# shape_name = ['N', 'C', 'H', 'W']   

shape = [(1025, 4096), (129, 4096)]
name = "RMSNorm"
layout= "SR"
shape_name = ['S', 'R']


searcher = ModelSearcher(
    name=name,
    shape=shape,
    shape_name=shape_name,
    layout=layout,
    # program_builder=resnet.build_resnet50_program(dtype="float32"),
    # program_builder=resnet.build_conv2d_program(dtype="float32"),
    program_builder=ops.build_RMSNorm_program(dtype="float32"),
    candidate_generator=BFGenerator(
        candidate_range=candidate_range,
        constraints=constraints,
    )
)

search_option = SearchOption(
    num_measure_trials=80,  # 调优步数
    repeat=5,  # 重复测量次数
    timeout=10, # 任务超时时间(s)
    target=common.DefaultHygonDcuSyclTarget()
)
# print(common.DefaultTarget().arch)
searcher.search(search_option)

