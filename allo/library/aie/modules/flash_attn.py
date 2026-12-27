# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path
import allo
from allo.ir.types import bfloat16, Stream
import allo.dataflow as df
from allo.memory import Layout
from allo.backend.aie.external_kernel import ExternalModule
from allo.backend.aie.utils import device_config_map

S = Layout.Shard
R = Layout.Replicate


def FA(SEQ_LEN, HEAD_DIM, Q_tile_size, q_chunk_size, kv_chunk_size, device_type=None):
    if device_type is None:
        device_type = df.get_default_aie_device()
    col_num = device_config_map[device_type]["mesh"][1]
    kernel_dir = Path(
        os.getenv(
            "ALLO_EXTERNAL_KERNEL_DIR", Path(__file__).resolve().parents[1] / "kernels"
        )
    )
    iteration = Q_tile_size // q_chunk_size
    use_xdna2 = device_type.startswith("npu2")
    softmax_path = str(
        kernel_dir / ("softmax_bf16_aie2p.cc" if use_xdna2 else "softmax_bf16.cc")
    )
    attn_out_path = str(kernel_dir / "attn_out.cc")

    init_softmax = ExternalModule(
        top="init_softmax",
        impl_path=softmax_path,
        input_idx=[],
        output_idx=[0, 1],
    )

    online_softmax = ExternalModule(
        top="online_softmax",
        impl_path=softmax_path,
        input_idx=[0, 1, 2],
        output_idx=[3, 4, 5, 6],
    )

    init_attn_output = ExternalModule("init_attn_output", attn_out_path, [], [0])
    add_attn_output = ExternalModule("add_attn_output", attn_out_path, [0, 1], [2])
    rescale_attn_output = ExternalModule(
        top="rescale_attn_output",
        impl_path=attn_out_path,
        input_idx=[0, 1],
        output_idx=[2],
    )

    scale_attn_output = ExternalModule(
        top="scale_attn_output",
        impl_path=attn_out_path,
        input_idx=[0, 1],
        output_idx=[2],
    )

    Ty = bfloat16
    Ly_outer = [S(0), R]
    Ly_inner = [S(1), R]
    Ly_K = [R, S(1)]

    @df.region()
    def top(
        Q: Ty[Q_tile_size, HEAD_DIM],
        K: Ty[HEAD_DIM, SEQ_LEN],
        V: Ty[SEQ_LEN, HEAD_DIM],
        O: Ty[Q_tile_size, HEAD_DIM],
    ):
        q_pipe: Stream[Ty[q_chunk_size, HEAD_DIM], 2][
            Q_tile_size // q_chunk_size, SEQ_LEN // kv_chunk_size
        ]
        score_pipe: Stream[Ty[q_chunk_size, kv_chunk_size], 2][
            Q_tile_size // q_chunk_size, SEQ_LEN // kv_chunk_size
        ]
        weight_pipe: Stream[Ty[q_chunk_size, kv_chunk_size], 2][
            Q_tile_size // q_chunk_size, SEQ_LEN // kv_chunk_size
        ]
        o_pipe: Stream[Ty[q_chunk_size, HEAD_DIM], 2][
            Q_tile_size // q_chunk_size, SEQ_LEN // kv_chunk_size
        ]
        exp_sum_pipe: Stream[Ty[kv_chunk_size], 2][Q_tile_size // q_chunk_size]
        exp_scale_pipe: Stream[Ty[kv_chunk_size], 2][Q_tile_size // q_chunk_size]

        @df.kernel(mapping=[Q_tile_size // q_chunk_size, 1], args=[Q])
        def send_q(local_Q: Ty[Q_tile_size, HEAD_DIM] @ Ly_outer):
            po, _ = df.get_pid()
            with allo.meta_for(SEQ_LEN // kv_chunk_size) as i:
                q_pipe[po, i].put(local_Q)

        @df.kernel(
            mapping=[Q_tile_size // q_chunk_size, SEQ_LEN // kv_chunk_size], args=[K]
        )
        def cal_attn_score(local_K: Ty[HEAD_DIM, SEQ_LEN] @ Ly_K):
            po, pi = df.get_pid()
            score: Ty[q_chunk_size, kv_chunk_size] = allo.matmul(
                q_pipe[po, pi].get(), local_K
            )
            score_pipe[po, pi].put(score)

        @df.kernel(mapping=[Q_tile_size // q_chunk_size, 1])
        def cal_softmax():
            po, _ = df.get_pid()
            max_logit: Ty[kv_chunk_size]
            sum_exp: Ty[kv_chunk_size]
            init_softmax(max_logit, sum_exp)
            # softmax
            with allo.meta_for(SEQ_LEN // kv_chunk_size) as i:
                attn_weight: Ty[q_chunk_size, kv_chunk_size]
                scale_exp: Ty[kv_chunk_size]
                online_softmax(
                    score_pipe[po, i].get(),
                    max_logit,
                    sum_exp,
                    attn_weight,
                    scale_exp,
                    max_logit,
                    sum_exp,
                )
                exp_scale_pipe[po].put(scale_exp)
                weight_pipe[po, i].put(attn_weight)
            exp_sum_pipe[po].put(sum_exp)

        @df.kernel(
            mapping=[Q_tile_size // q_chunk_size, SEQ_LEN // kv_chunk_size], args=[V]
        )
        def attn(local_V: Ty[SEQ_LEN, HEAD_DIM] @ Ly_inner):
            po, pi = df.get_pid()
            o_pipe[po, pi].put(allo.matmul(weight_pipe[po, pi].get(), local_V))

        @df.kernel(mapping=[Q_tile_size // q_chunk_size, 1], args=[O])
        def acc(local_O: Ty[Q_tile_size, HEAD_DIM] @ Ly_outer):
            attn_output: Ty[q_chunk_size, HEAD_DIM]
            init_attn_output(attn_output)
            po, _ = df.get_pid()
            with allo.meta_for(SEQ_LEN // kv_chunk_size) as i:
                rescale_attn_output(attn_output, exp_scale_pipe[po].get(), attn_output)
                add_attn_output(attn_output, o_pipe[po, i].get(), attn_output)
            scale_attn_output(attn_output, exp_sum_pipe[po].get(), local_O)

    mapping_primitives_ = []
    sub_graphs = []
    kv_chunks = SEQ_LEN // kv_chunk_size
    for idx in range(iteration):
        score = f"cal_attn_score_{idx}_0"
        attn_node = f"attn_{idx}_0"
        if kv_chunks > 1:
            nodes = [f"cal_attn_score_{idx}_{i}" for i in range(kv_chunks)]
            mapping_primitives_.append(("bundle", nodes))
            nodes = [f"attn_{idx}_{i}" for i in range(kv_chunks)]
            mapping_primitives_.append(("bundle", nodes))
            score += f"x{kv_chunks}"
            attn_node += f"x{kv_chunks}"
        send = f"send_q_{idx}_0"
        mapping_primitives_.append(("chain", [send, score]))
        sub_graphs.append(
            (f"{send}-{score}", f"cal_softmax_{idx}_0", attn_node, f"acc_{idx}_0")
        )
    for col in range(col_num):
        nodes = sub_graphs[col::col_num]
        if len(nodes) > 1:
            mapping_primitives_.append(("bundle", nodes))

    return top, mapping_primitives_
