# pylint: disable=import-error, no-name-in-module, c-extension-no-member, consider-using-namedtuple-or-dataclass, too-many-branches, unsubscriptable-object
# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import re
import os
from collections import defaultdict
from dataclasses import dataclass
import numpy as np

import aie.ir as aie_ir
import allo._mlir._mlir_libs._mlir as allo_ir
from ..utils import format_str, format_code
from ...utils import np_read_file_types
from ...memory import DTensor
from .external_kernel import ExternalModule, ExternalModuleBase
from ..._mlir.dialects import (
    allo as allo_d,
    arith as allo_arith_d,
    func as allo_func_d,
    memref as allo_memref_d,
)

from ..._mlir.ir import (
    MemRefType,
    InsertionPoint,
    FlatSymbolRefAttr,
    StringAttr,
    Type,
    Context,
    IntegerType,
    F16Type,
    F32Type,
    BF16Type,
)


# ############################################################
# Configurations
# ############################################################
@dataclass(frozen=True)
class Config:
    # https://riallto.ai/notebooks/3_2_Ryzenai_capabilities.html#interface-tile-properties
    COMPUTE_MAX_SEND = 2
    COMPUTE_MAX_RECV = 2
    MEM_MAX_SEND = 6
    MEM_MAX_RECV = 6
    SHIM_MAX_SEND = 2
    SHIM_MAX_RECV = 2
    MEM_COMP_DMA_TRANSFORM_DIM = 4
    COMP_COMP_DMA_TRANSFORM_DIM = 3
    # https://github.com/Xilinx/mlir-aie/blob/46bb8c25967f173eebe56056661be226b3933a14/programming_guide/section-2/section-2d/DMATasks.md#best-practices-for-data-movement-and-synchronization-with-npu_dma_memcpy_nd
    DMA_MAX_BDS = 16

    # https://github.com/Xilinx/mlir-aie/blob/v1.0/lib/Dialect/AIEX/IR/AIEXDialect.cpp#L233
    SHIM_DMA_HARDWARE_MAX_SIZES = [64, -1, 1024, 1024]
    MAX_IO_BUFFER = 4  # leave one for trace (https://github.com/Xilinx/mlir-aie/blob/v1.0/programming_guide/section-3/README.md#host-code)
    # TODO: other dma size/stride constrain

    # fixme: some hyper-parameters, can be optimized
    IO_TILE_LOSE_FACTOR = 4
    COMPUTE_TILE_WITH_SHARED_MEMORY = 2
    LOCAL_CODE_OFFSET = 100
    GLOBAL_CODE_OFFSET = 10000

    TRACE_MAX_NUM = 4


# reference: https://github.com/Xilinx/mlir-aie/blob/v1.0/docs/Devices.md
device_config_map = {
    "npu1": {"mesh": (4, 5), "mem_tile_num": 5, "shim_tile_num": 4},
    "npu1_4col": {"mesh": (4, 4), "mem_tile_num": 4, "shim_tile_num": 4},
    "npu1_3col": {"mesh": (4, 3), "mem_tile_num": 3, "shim_tile_num": 3},
    "npu1_2col": {"mesh": (4, 2), "mem_tile_num": 2, "shim_tile_num": 2},
    "npu1_1col": {"mesh": (4, 1), "mem_tile_num": 1, "shim_tile_num": 1},
    "npu2": {"mesh": (4, 8), "mem_tile_num": 8, "shim_tile_num": 8},
    "npu2_7col": {"mesh": (4, 7), "mem_tile_num": 7, "shim_tile_num": 7},
    "npu2_6col": {"mesh": (4, 6), "mem_tile_num": 6, "shim_tile_num": 6},
    "npu2_5col": {"mesh": (4, 5), "mem_tile_num": 5, "shim_tile_num": 5},
    "npu2_4col": {"mesh": (4, 4), "mem_tile_num": 4, "shim_tile_num": 4},
    "npu2_3col": {"mesh": (4, 3), "mem_tile_num": 3, "shim_tile_num": 3},
    "npu2_2col": {"mesh": (4, 2), "mem_tile_num": 2, "shim_tile_num": 2},
    "npu2_1col": {"mesh": (4, 1), "mem_tile_num": 1, "shim_tile_num": 1},
}


# ############################################################
# MLIR Code Generation
# ############################################################


@dataclass(frozen=True)
class StreamType:
    depth: int
    shape: list[int]
    dtype: str

    def __str__(self):
        return f"({self.dtype} {self.shape}, depth={self.depth})"

    def __repr__(self):
        return self.__str__()


class Stream:
    """
    Allo Stream class
    """

    def __init__(self, name: str):
        self.name = name
        self.type_str = None
        self.type: StreamType = None
        self.allo_element_type: Type = None  # element type in allo context
        self.is_tensor = False  # whether the stream carries tensor data

        self.src: str = None  # source tile of the stream
        self.dst: str = None  # destination tile of the stream

        # used to 'select' the right stream in a regular for loop
        self.src_related_iter_info = None
        self.dst_related_iter_info = None

        # layout transform on stream
        self.src_layout_transform: tuple[list[int], list[int], list[int], str] = None
        self.dst_layout_transform: tuple[list[int], list[int], list[int], str] = None

    def set_element_type(self, type_str: str, context: Context):
        """
        Set the element type of the stream from a type string.
        This function parses the type string and extracts the data shape and dtype.

        Args:
            - type_str (str): The IR type string
            - context (Context): The current allo MLIR context used for constructing types
        """
        if self.type is not None:
            assert type_str == self.type_str
            return
        self.type_str = type_str
        match = re.match(r"!allo\.stream<([^,]+),\s*(\d+)>", type_str)
        shape: list[int] = None
        dtype: str = None
        if match:
            with context, allo_ir.ir.Location.unknown():
                element_type_str = match.group(1)
                depth = int(match.group(2))
                memref_match = re.match(
                    r"memref<([0-9x\?]*)x?([a-z0-9]+)>", element_type_str
                )
                if memref_match:
                    shape_part = memref_match.group(1)
                    dtype = memref_match.group(2)
                    if shape_part == "":
                        shape = []
                    else:
                        shape = [
                            -1 if dim == "?" else int(dim)
                            for dim in shape_part.split("x")
                            if dim
                        ]
                else:
                    type_match = re.match(r"([a-z]+[0-9]*)", element_type_str)
                    if type_match:
                        shape, dtype = [], element_type_str
                    else:
                        raise ValueError(f"Invalid stream type {type_str}.")

                def get_element_allo_type(dtype_str: str) -> Type:
                    if dtype_str == "i32":
                        return IntegerType.get_signless(32)
                    if dtype_str == "i16":
                        return IntegerType.get_signless(16)
                    if dtype_str == "i8":
                        return IntegerType.get_signless(8)
                    if dtype_str == "f32":
                        return F32Type.get()
                    if dtype_str == "f16":
                        return F16Type.get()
                    if dtype_str == "bf16":
                        return BF16Type.get()
                    raise ValueError(f"Unsupported dtype: {dtype_str}")

                self.allo_element_type = MemRefType.get(
                    shape,
                    get_element_allo_type(dtype),
                )
                self.type = StreamType(depth, shape, dtype)
                self.is_tensor = len(shape) > 0
        else:
            raise ValueError(f"Invalid stream type {type_str}.")

    def get_dimensions_to_stream(self):
        if (
            self.src_layout_transform is not None
            and self.dst_layout_transform is not None
        ):
            if is_inverse_transform_layout_from_hint(
                self.src_layout_transform[3], self.dst_layout_transform[3]
            ):
                self.src_layout_transform = None
                self.dst_layout_transform = None
        if self.src_layout_transform is None and self.dst_layout_transform is None:
            return []
        layout_transform = None
        if self.src_layout_transform is None and self.dst_layout_transform is not None:
            layout_transform = self.dst_layout_transform
        elif (
            self.src_layout_transform is not None and self.dst_layout_transform is None
        ):
            layout_transform = self.src_layout_transform
        else:
            raise ValueError("To be implemented.")
        dimensions_to_stream: list[tuple[int, int]] = []
        sizes = list(layout_transform[1])
        strides = list(layout_transform[2])
        assert len(sizes) == len(strides)
        if self.type_str == "i4":
            sizes[-1] //= 2
            for i in range(len(sizes) - 1):
                strides[i] //= 2
        for size, stride in zip(sizes, strides):
            dimensions_to_stream.append((size, stride))
        return dimensions_to_stream

    def __str__(self):
        return f"Stream (name={self.name}, dtype={self.allo_element_type}, is_tensor={self.is_tensor}, src={self.src}, dst={self.dst})"

    def __repr__(self):
        return self.__str__()


@dataclass
class Argument:
    """
    Represents an argument to a function, either a DTensor or a Stream.
    """

    dtensor: DTensor
    stream: Stream


host_aie2c_type = {
    "bf16": "std::bfloat16_t",
    "f32": "float",
    "f64": "double",
    "i8": "int8_t",
    "i16": "short",
    "i32": "int",
    "i64": "long",
    "i128": "__int128_t",  # unverified
    "ui1": "bool",
    "ui8": "uint8_t",
    "ui16": "unsigned short",
    "ui32": "unsigned int",
    "ui64": "unsigned long",
}

external_kernel_aie2c_type = {
    "bf16": "bfloat16",
    "f32": "float",
    "f64": "double",
    "i4": "int8_t",  # invalid, only a placeholder
    "i8": "int8_t",
    "i16": "short",
    "i32": "int",
    "i64": "long",
    "i128": "__int128_t",  # unverified
    "ui1": "bool",
    "ui8": "uint8_t",
    "ui16": "unsigned short",
    "ui32": "unsigned int",
    "ui64": "unsigned long",
}


# aie::mmul size for different data type and different architectures used in library MatMul kernels
#   - aie2 kernel: https://github.com/Xilinx/mlir-aie/blob/v1.0/aie_kernels/aie2/mm.cc
#   - aie2p kernel: https://github.com/Xilinx/mlir-aie/blob/v1.0/aie_kernels/aie2p/mm.cc
matmul_external_kernel_config_map = {
    ("i4", "i8"): {"ctype": ("int8", "int8"), "aie2": (4, 16, 8)},
    ("i8", "i4", "i8"): {"aie2": (4, 16, 8)},  # i8xi4 -> i8
    ("i8", "i8"): {"ctype": ("int8", "int8"), "aie2": (4, 8, 8), "aie2p": (8, 8, 8)},
    ("i8", "i16"): {"ctype": ("int8", "int16"), "aie2": (4, 8, 8), "aie2p": (8, 8, 8)},
    ("i8", "i32"): {"ctype": ("int8", "int32"), "aie2": (4, 8, 8), "aie2p": (8, 8, 8)},
    ("i16", "i16"): {
        "ctype": ("int16", "int16"),
        "aie2": (4, 4, 4),
        "aie2p": (4, 4, 8),
    },
    ("i16", "i32"): {
        "ctype": ("int16", "int32"),
        "aie2": (4, 4, 4),
        "aie2p": (4, 4, 8),
    },
    ("bf16", "bf16"): {
        "ctype": ("bfloat16", "bfloat16"),
        "aie2": (4, 8, 4),
        "aie2p": (4, 8, 8),
        "aie2p_upstream": (8, 8, 8),
    },
    ("bf16", "f32"): {
        "ctype": ("bfloat16", "float"),
        "aie2": (4, 8, 4),
        "aie2p": (4, 8, 8),
        "aie2p_upstream": (8, 8, 8),
    },
}


def _check_zero_fill(output_type, lib_dir):
    store_bits = 512 if lib_dir == "aie2p" else 256
    # Sub-byte types use byte-sized storage in the C++ fill kernel.
    lanes = store_bits // max(8, output_type.element_type.width)
    size = np.prod(output_type.shape)
    if size % lanes:
        raise ValueError(
            f"{lib_dir} vector zero fill for {output_type} has {size} elements. "
            f"Expected a multiple of {lanes}."
        )


def _check_i4_matmul(lib_dir):
    if lib_dir != "aie2":
        raise ValueError(f"i4 matmul requires AIE2, got {lib_dir}.")
    if not os.getenv("ALLO_EXTERNAL_KERNEL_DIR"):
        raise ValueError(
            "i4 matmul requires ALLO_EXTERNAL_KERNEL_DIR set to allo/library/aie/kernels."
        )


def get_matmul_tile_shape(dtypes, lib_dir):
    if "i4" in dtypes:
        _check_i4_matmul(lib_dir)
    config = matmul_external_kernel_config_map[dtypes]
    if os.getenv("ALLO_EXTERNAL_KERNEL_DIR") is None:
        return config.get(f"{lib_dir}_upstream", config[lib_dir])
    return config[lib_dir]


def _matmul_scalar_wrapper(dtype, out_dtype, M, K, N, lib_dir):
    dtypes = (dtype, out_dtype)
    c_in, c_out = matmul_external_kernel_config_map[dtypes]["ctype"]
    r, s, t = get_matmul_tile_shape(dtypes, lib_dir)
    args = f"{c_in}, {dtype}, {c_out}, {out_dtype}, {r}, {s}, {t}"
    shape = f"{M}x{K}x{N}"
    scalar = f"matmul_scalar_{dtype}_{out_dtype}"
    name = f"{scalar}_{shape}"
    if os.getenv("ALLO_EXTERNAL_KERNEL_DIR") is not None:
        return name, f"matmul_scalar_c_func({args}, {M}, {K}, {N})\n"

    # Vectorizable calls also start as scalar wrappers before layout lowering.
    if (
        lib_dir == "aie2p"
        and dtypes == ("bf16", "f32")
        and (M % (2 * r) or K % s or N % (2 * t))
    ):
        raise ValueError(
            f"Cannot vectorize XDNA2 BF16-to-FP32 matmul {shape}. "
            "The upstream scalar kernel rounds products to BF16. "
            "Set ALLO_EXTERNAL_KERNEL_DIR to allo/library/aie/kernels "
            f"or use M, K, N divisible by {2 * r}, {s}, {2 * t}, respectively."
        )
    # MLIR-AIE v1.0 takes dimensions and export names from preprocessor macros.
    vector = f"matmul_{dtype}_{out_dtype}"
    return name, (
        f"#define DIM_M {M}\n#define DIM_K {K}\n#define DIM_N {N}\n"
        f"#define {scalar} {name}\n#define {vector} {vector}_{shape}\n"
        f"matmul_scalar_c_func({args})\n"
        f"#undef {scalar}\n#undef {vector}\n"
        "#undef DIM_M\n#undef DIM_K\n#undef DIM_N\n"
    )


def inject_external_kernels(
    module: allo_ir.ir.Module,
    top_function_name,
    external_kernel_lib: dict[str, ExternalModule],
    lib_dir: str = "aie2",
) -> tuple[dict[str, set[str]], dict[str, ExternalModuleBase], dict[str, str]]:
    """
    Inject external kernels for compute cores.
    TODO: is it possible to use cpp pass to inject?
            Ideally, we may want to pass the rewrite rule of each external kernel
            and use rewriter to perform pattern matching and replacement.

    For each top-level (non-private, non-top) function in the module, the function scans
    its operations. When it detects vector operations (`linalg.add` or `linalg.mul`) or
    matrix multiplications (`linalg.matmul`), it replaces them with external kernel calls
    and generates corresponding C++ kernel code snippets.

    Returns:
        - used_external_kernels: A mapping from function names to a set of kernel names of
                                the kernels injected in that function.
        - injected_external_kernels: A dictionary mapping kernel names to tuples of external code
                            strings (C++ code and preprocessor defines).
        - include_src: A dict of kernel name to C++ include directives needed for the external kernels.
    """
    used_external_kernels: dict[str, set[str]] = defaultdict(set)
    injected_external_kernels: dict[str, ExternalModuleBase] = {}
    include_src: dict[str, str] = {}

    def inject_external_kernels_recursive(operations, df_function_tag: str):
        for op in operations:

            def fix_arg_type(operands, input_idx, ip):
                """
                Returns:
                    - operand_types
                    - call_operands
                """
                operand_types = []
                call_operands = []
                for operand_idx, operand in enumerate(operands):
                    if isinstance(operand.type, MemRefType):
                        memref_type = MemRefType.get(
                            operand.type.shape, operand.type.element_type
                        )
                        operand_types.append(memref_type)
                        if memref_type != operand.type:
                            alloc_op = allo_memref_d.AllocOp(memref_type, [], [], ip=ip)
                            call_operands.append(alloc_op.result)
                            if operand_idx in input_idx:
                                allo_memref_d.CopyOp(operand, alloc_op.result, ip=ip)
                        else:
                            call_operands.append(operand)
                    else:
                        operand_types.append(operand.type)
                        call_operands.append(operand)

                return operand_types, call_operands

            # 1. customized external kernel
            if isinstance(op, allo_func_d.CallOp):
                # [NOTE]: in allo/ir/builder.py, when constructing function type, the argument types are static
                callee_name = op.callee.value
                used_external_kernels[df_function_tag].add(callee_name)
                if callee_name in injected_external_kernels:
                    continue
                external_module = external_kernel_lib[callee_name]
                # register external kernel
                assert external_module is not None, "external module not found"
                include_src[callee_name] = f'#include "{external_module.filename}"\n'
                injected_external_kernels[callee_name] = external_module
                continue
            # 2. builtin external kernel
            input_idx, output_idx = [], []
            kernel_code, kernel_header = "", ""
            call_builtin = False
            replace_op = True
            # fill with zero
            if getattr(op, "name", None) == "linalg.fill" and isinstance(
                op.inputs[0].owner.opview, allo_arith_d.ConstantOp
            ):
                if (
                    op.inputs[0].owner.opview.literal_value == 0
                    and len(op.outputs[0].type.shape) > 0
                    and len(op.outputs[0].type.shape) <= 2
                ):
                    _check_zero_fill(op.outputs[0].type, lib_dir)
                    M = (
                        1
                        if len(op.outputs[0].type.shape) < 2
                        else op.outputs[0].type.shape[0]
                    )
                    N = op.outputs[0].type.shape[-1]
                    dtype = str(op.outputs[0].type.element_type)
                    ctype = external_kernel_aie2c_type[dtype]
                    kernel_name = f"fill_zeros_{dtype}_{M}_{N}_vector"
                    include_src[kernel_name] = f'#include "{lib_dir}/zero.cc"\n'
                    kernel_code += f"void {kernel_name}({ctype} *A)"
                    kernel_code += " {\n"
                    kernel_code += f"  zero_vectorized<{ctype}, {M}, {N}>(A);\n"
                    kernel_code += "}\n\n"
                    call_builtin = True
                    output_idx.append(0)
                    operands = [op.outputs[0]]
            # vec add/mul
            elif getattr(op, "name", None) in {"linalg.add", "linalg.mul"}:
                op_name = op.name.split(".")[1]
                dtype = str(op.inputs[0].type.element_type)
                if dtype in external_kernel_aie2c_type:
                    ctype = external_kernel_aie2c_type[dtype]
                    kernel_name = f"{op_name}_{dtype}_vector"
                    kernel_code += f"void {kernel_name}({ctype} *A_in, {ctype} *B_in, {ctype} *C_out)"
                    kernel_code += " {\n"
                    kernel_code += f"  eltwise_v{op_name}<{ctype}, {ctype}, {np.prod(op.inputs[0].type.shape)}>(A_in, B_in, C_out);\n"
                    kernel_code += "}\n\n"
                    input_idx.extend([0, 1])
                    output_idx.append(2)
                    call_builtin = True
                    operands = [
                        op.inputs[0],
                        op.inputs[1],
                        op.outputs[0],
                    ]
                    include_src[kernel_name] = f'#include "aie2/{op_name}.cc"\n'
            # matmul
            elif getattr(op, "name", None) == "linalg.matmul":
                M, K = MemRefType(op.inputs[0].type).shape
                _, N = MemRefType(op.inputs[1].type).shape
                dtype_a = str(op.inputs[0].type.element_type)
                dtype_b = str(op.inputs[1].type.element_type)
                out_dtype = str(op.outputs[0].type.element_type)
                replace_casting = False
                # check whether the output is quickly consumed by type casting
                cast_op, init_op = None, None
                if len(list(op.outputs[0].uses)) == 3:
                    for use in op.outputs[0].uses:
                        if (
                            "lib" in use.owner.attributes
                            and "fill_zeros" in use.owner.attributes["lib"].value
                        ):
                            init_op = use.owner
                        elif "cast_from" in use.owner.attributes:
                            cast_op = use.owner
                    if cast_op is not None and init_op is not None:
                        out_dtype = cast_op.attributes["cast_to"].value
                        replace_casting = True
                if dtype_a == dtype_b:
                    if (dtype_a, out_dtype) in matmul_external_kernel_config_map:
                        input_idx.extend([0, 1])
                        output_idx.append(2)
                        kernel_name, kernel_code = _matmul_scalar_wrapper(
                            dtype_a, out_dtype, M, K, N, lib_dir
                        )
                        include_src[kernel_name] = '#include "mm.cc"\n'
                        call_builtin = True
                        if not replace_casting:
                            operands = [
                                op.inputs[0],
                                op.inputs[1],
                                op.outputs[0],
                            ]
                        else:
                            replace_op = False
                            operands = [
                                op.inputs[0],
                                op.inputs[1],
                                cast_op.outputs[0],
                            ]
                            _check_zero_fill(cast_op.outputs[0].type, lib_dir)
                            parts = init_op.attributes["lib"].value.split("_")
                            init_M, init_N = parts[3], parts[4]
                            ctype = external_kernel_aie2c_type[out_dtype]
                            init_kernel_name = (
                                f"fill_zeros_{out_dtype}_{init_M}_{init_N}_vector"
                            )
                            include_src[init_kernel_name] = (
                                f'#include "{lib_dir}/zero.cc"\n'
                            )
                            init_kernel_code = f"void {init_kernel_name}({ctype} *A)"
                            init_kernel_code += " {\n"
                            init_kernel_code += (
                                f"  zero_vectorized<{ctype}, {init_M}, {init_N}>(A);\n"
                            )
                            init_kernel_code += "}\n\n"
                            # register external kernel
                            if init_kernel_name not in injected_external_kernels:
                                injected_external_kernels[init_kernel_name] = (
                                    ExternalModuleBase(
                                        init_kernel_name,
                                        [],
                                        [0],
                                        init_kernel_code,
                                        "",
                                    )
                                )
                                func_type = allo_func_d.FunctionType.get(
                                    [cast_op.outputs[0].type],
                                    [],
                                )
                                kernel = allo_func_d.FuncOp(
                                    init_kernel_name,
                                    func_type,
                                    ip=InsertionPoint(func),
                                )
                                kernel.attributes["sym_visibility"] = StringAttr.get(
                                    "private"
                                )
                            operand_types, call_operands = fix_arg_type(
                                operands, [0, 1], InsertionPoint(cast_op)
                            )
                            assert (
                                call_operands[-1] == operands[-1]
                            ), "The cast op should not have the dynamic memref type issue."
                            call_op = allo_func_d.CallOp(
                                [],
                                FlatSymbolRefAttr.get(kernel_name),
                                call_operands,
                                ip=InsertionPoint(cast_op),
                            )
                            call_op.attributes["lib"] = StringAttr.get(kernel_name)
                            init_z_op = allo_func_d.CallOp(
                                [],
                                FlatSymbolRefAttr.get(init_kernel_name),
                                [cast_op.outputs[0]],
                                ip=InsertionPoint(call_op),
                            )
                            init_z_op.attributes["lib"] = StringAttr.get(
                                init_kernel_name
                            )
                            for use in op.outputs[0].uses:
                                use.owner.erase()
                elif dtype_a == "i8" and dtype_b == "i4":
                    _check_i4_matmul(lib_dir)
                    kernel_header += f"#define DIM_M {M}\n"
                    kernel_header += f"#define DIM_N {N}\n"
                    kernel_header += f"#define DIM_K {K}\n"
                    input_idx.extend([0, 1])
                    output_idx.append(2)
                    kernel_name = f"matmul_scalar_{dtype_a}x{dtype_b}_{out_dtype}"
                    include_src[kernel_name] = '#include "mixed_mm.cc"\n'
                    call_builtin = True
                    operands = [
                        op.inputs[0],
                        op.inputs[1],
                        op.outputs[0],
                    ]
            if call_builtin:
                # [NOTE]: add more comment
                used_external_kernels[df_function_tag].add(kernel_name)
                if replace_op:
                    operand_types, call_operands = fix_arg_type(
                        operands, input_idx, InsertionPoint(op)
                    )
                    # replace operation
                    call_op = allo_func_d.CallOp(
                        [],
                        FlatSymbolRefAttr.get(kernel_name),
                        call_operands,
                        ip=InsertionPoint(op),
                    )
                    call_op.attributes["lib"] = StringAttr.get(kernel_name)
                    for idx, (call_operand, operand) in enumerate(
                        zip(call_operands, operands)
                    ):
                        if idx in output_idx and call_operand != operand:
                            allo_memref_d.CopyOp(
                                call_operand, operand, ip=InsertionPoint(op)
                            )
                    op.erase()
                # register external kernel
                if kernel_name in injected_external_kernels:
                    continue
                injected_external_kernels[kernel_name] = ExternalModuleBase(
                    kernel_name,
                    input_idx,
                    output_idx,
                    kernel_code,
                    kernel_header,
                )
                func_type = allo_func_d.FunctionType.get(
                    operand_types,
                    [],
                )
                kernel = allo_func_d.FuncOp(
                    kernel_name,
                    func_type,
                    ip=InsertionPoint(func),
                )
                kernel.attributes["sym_visibility"] = StringAttr.get("private")
            else:
                for region in op.regions:
                    for block in region.blocks:
                        inject_external_kernels_recursive(
                            block.operations, df_function_tag
                        )

    with module.context, allo_ir.ir.Location.unknown():
        for func in module.body.operations:
            if isinstance(func, allo_func_d.FuncOp) and (
                "sym_visibility" not in func.attributes
                or func.attributes["sym_visibility"].value != "private"
            ):
                if func.attributes["sym_name"].value != top_function_name:
                    func_tag: str = func.attributes["tag"].value
                    for block in func.regions[0].blocks:
                        inject_external_kernels_recursive(block.operations, func_tag)
    return (
        used_external_kernels,
        injected_external_kernels,
        include_src,
    )


def get_df_kernels(module: allo_ir.ir.Module) -> list[allo_func_d.FuncOp]:
    df_kernels = []
    for func in module.body.operations:
        if isinstance(func, allo_func_d.FuncOp) and "df.kernel" in func.attributes:
            df_kernels.append(func)
    return df_kernels


def classify_aie_functions(
    module: allo_ir.ir.Module, top_function_name: str
) -> tuple[allo_func_d.FuncOp, list[allo_func_d.FuncOp], list[allo_func_d.FuncOp]]:
    """
    Classify the functions in allo module as
        - top
        - compute core functions
        - external kernel functions
    """
    top_func: allo_func_d.FuncOp = None
    core_funcs: list[allo_func_d.FuncOp] = []
    external_funcs: list[allo_func_d.FuncOp] = []
    with module.context, allo_ir.ir.Location.unknown():
        for func in module.body.operations:
            if isinstance(func, allo_func_d.FuncOp):
                if (
                    "sym_visibility" in func.attributes
                    and func.attributes["sym_visibility"].value == "private"
                ):
                    external_funcs.append(func)
                elif func.attributes["sym_name"].value == top_function_name:
                    top_func = func
                elif "df.kernel" in func.attributes:
                    core_funcs.append(func)
                else:
                    raise ValueError(
                        f"Unknown function type: {func.attributes['sym_name'].value}"
                    )
    return top_func, core_funcs, external_funcs


def get_aie_mlir_dtype_from_str(dtype_str: str):
    """
    Convert a string representing a data type into the corresponding AIE IR type.
    """
    if dtype_str in {"i32", "ui32"}:
        return aie_ir.IntegerType.get_signless(32)
    if dtype_str in {"i16", "ui16"}:
        return aie_ir.IntegerType.get_signless(16)
    if dtype_str in {"i8", "ui8"}:
        return aie_ir.IntegerType.get_signless(8)
    if dtype_str == "f32":
        return aie_ir.F32Type.get()
    if dtype_str == "f16":
        return aie_ir.F16Type.get()
    if dtype_str == "bf16":
        return aie_ir.BF16Type.get()
    raise ValueError(f"Unsupported dtype: {dtype_str}")


def codegen_external_kernels(
    injected_kernels: dict[str, ExternalModuleBase],
    include_src: set[str],
    lib_dir: str = "aie2",
) -> str:
    """
    Generate the C++ code for external kernels to be used by the AIE compute cores.
    """
    code = """
// External kernels generated by Allo
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <type_traits>
#include <aie_api/aie.hpp>
"""
    # [NOTE]: include too much may lead to 'Overflow of program memory'
    kernel_file_code = ""
    for src in include_src:
        if "mixed_mm.cc" in src:
            with open(
                os.path.expandvars("$ALLO_EXTERNAL_KERNEL_DIR/mixed_mm.cc"),
                "r",
                encoding="utf-8",
            ) as f:
                mm_kernel = f.read()
                kernel_file_code += mm_kernel
        elif "mm.cc" in src:  # this file is too large to be included
            path = os.environ.get("ALLO_EXTERNAL_KERNEL_DIR")
            if path is None:
                path = os.path.expandvars(
                    f"$MLIR_AIE_EXTERNAL_KERNEL_DIR/{lib_dir}/mm.cc"
                )
                with open(path, "r", encoding="utf-8") as f:
                    mm_kernel = f.read()
                    pattern = r'#include\s+"zero\.cc"'
                    mm_kernel = re.sub(
                        pattern, f'#include "{lib_dir}/zero.cc"', mm_kernel
                    )
                # Instantiate only the shape-qualified wrappers emitted below.
                mm_kernel = (
                    "#define combos(X)\n"
                    + mm_kernel
                    + "\n#undef combos\n#undef DIM_M\n#undef DIM_K\n#undef DIM_N\n"
                )
            else:
                with open(
                    f"{path}/mm{"" if lib_dir == "aie2" else f"_{lib_dir}"}.cc",
                    "r",
                    encoding="utf-8",
                ) as f:
                    mm_kernel = f.read()
            kernel_file_code += mm_kernel
        else:
            code += src

    kernel_code = ""
    for kernel in injected_kernels.values():
        code += kernel.kernel_header
        kernel_code += kernel.kernel_code

    code += kernel_file_code

    code += '\nextern "C" {\n\n'
    code += kernel_code
    code += '} // extern "C"\n\n'

    return code


# ############################################################
# Optimization Passes
# ############################################################
def collect_lib_func_call(root, kernel_name: str) -> list[allo_func_d.CallOp]:
    ops: list[allo_func_d.CallOp] = []

    def collect_recursive(op):
        if isinstance(op, allo_func_d.CallOp):
            if "lib" in op.attributes and kernel_name in op.attributes["lib"].value:
                ops.append(op.operation)
            return

        for region in op.regions:
            for block in region.blocks:
                for inner_op in block.operations:
                    collect_recursive(inner_op)

    collect_recursive(root)
    return ops


def simplify_matmul_accumulate(function: allo_func_d.FuncOp):
    """
    %alloc_0 = memref.alloc() : memref<32x32xi16>
    linalg.fill {op_name = "matmul_init_zero_0"} ins(%c0_i16 : i16) outs(%alloc_0 : memref<32x32xi16>)
    call @matmul_scalar_i16_i16(%arg0, %arg1, %alloc_0) : (memref<32x32xi16>, memref<32x32xi16>, memref<32x32xi16>) -> ()
    %alloc_1 = memref.alloc() : memref<32x32xi16>
    call @add_i16_vector(%alloc_0, %alloc, %alloc_1) : (memref<32x32xi16>, memref<32x32xi16>, memref<32x32xi16>) -> ()

    ==> (if %alloc can be write safely)
    call @matmul_scalar_i16_i16(%arg0, %arg1, %alloc) : (memref<32x32xi16>, memref<32x32xi16>, memref<32x32xi16>) -> ()
    """
    matmul_ops: list[allo_func_d.CallOp] = collect_lib_func_call(function, "matmul")
    for call_matmul_op in matmul_ops:
        output = call_matmul_op.operands[-1]
        uses = list(output.uses)
        if getattr(output.owner, "name", None) == "memref.alloc" and len(uses) == 3:
            init_zero_op, acc_op = allo_d.get_first_use_in_function(
                output, function
            ), allo_d.get_last_use_in_function(output, function)
            if (
                "lib" not in init_zero_op.attributes
                or "fill_zeros" not in init_zero_op.attributes["lib"].value
            ):
                init_zero_op = None
            if (
                "lib" not in acc_op.attributes
                or "add" not in acc_op.attributes["lib"].value
            ):
                acc_op = None
            if init_zero_op is not None and acc_op is not None:
                acc_base = (
                    acc_op.operands[0]
                    if acc_op.operands[0] != output
                    else acc_op.operands[1]
                )
                if (
                    allo_d.get_last_use_in_function(acc_base, function) == acc_op
                    and getattr(acc_op.operands[-1].owner, "name", None)
                    == "memref.alloc"
                ):
                    # accumulation is the last use
                    call_matmul_op.operands[-1] = acc_base
                    init_zero_op.erase()
                    acc_op.operands[-1].replace_all_uses_with(acc_base)
                    acc_op.erase()
    # similar optimization apply to lib function like 'add' (the root cause is the mismatch between allo interface and lib function interface)
    acc_ops: list[allo_func_d.CallOp] = collect_lib_func_call(function, "add")
    for call_add_op in acc_ops:
        output = call_add_op.operands[-1]
        uses = list(output.uses)
        if getattr(output.owner, "name", None) == "memref.alloc" and len(uses) == 2:
            copy_op = allo_d.get_last_use_in_function(output, function)
            if getattr(copy_op, "name", None) == "memref.copy":
                dst = copy_op.operands[1]
                # filter out a special case, a better solution is to move the memref.subview operation before function call
                if getattr(dst.owner, "name", None) != "memref.subview":
                    call_add_op.operands[-1] = copy_op.operands[1]
                    copy_op.erase()
                    output.owner.erase()


# ############################################################
# Run-time Utils
# ############################################################
class RuntimeArgs:
    def __init__(self, dtype: str, is_input: bool):
        self.raw_dtype: str = dtype
        self.dtype: str = dtype
        if self.raw_dtype == "i4":
            self.dtype = "i8"
        self.is_input: bool = is_input
        self.global_tensors: list[int] = []
        self.current_size: int = 0

    def inc_size(self, tensor_shape: list[int]):
        if self.raw_dtype == "i4":
            self.current_size += np.prod(tensor_shape) // 2
        else:
            self.current_size += np.prod(tensor_shape)


def pack_int4(arr: np.ndarray) -> np.ndarray:
    arr = arr.flatten()
    arr_clipped = np.clip(arr, -8, 7).astype(np.int8)
    arr_u4 = (arr_clipped.astype(np.int8) & 0x0F).astype(np.uint8)
    if arr_u4.size % 2 != 0:
        arr_u4 = np.append(arr_u4, 0)
    low = arr_u4[0::2]
    high = arr_u4[1::2] << 4
    packed = (low | high).astype(np.uint8)
    return packed


def unpack_int4(packed: np.ndarray) -> np.ndarray:
    p = packed.astype(np.uint8)
    low = (p & 0x0F).astype(np.int8)
    high = ((p >> 4) & 0x0F).astype(np.int8)
    low = (low + 128) % 16 - 8
    high = (high + 128) % 16 - 8
    unpacked = np.empty(p.size * 2, dtype=np.int8)
    unpacked[0::2] = low
    unpacked[1::2] = high

    return unpacked


def read_tensor_from_file(dtype, shape, file_path):
    arr = np.fromfile(file_path, dtype=np_read_file_types[str(dtype)])
    if str(dtype) == "bf16":
        f32_arr = (arr.astype(np.uint32) << 16).view(np.float32)
        return f32_arr.reshape(shape)
    return arr.reshape(shape)


# ############################################################
# Host Code Generation
# ############################################################
host_header = """
//=============================================================================
// Auto generated by Allo
//=============================================================================
#include <boost/program_options.hpp>
#include <bits/stdc++.h>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <stdfloat>

#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_kernel.h"

#include "test_utils.h"

namespace po = boost::program_options;

int main(int argc, const char *argv[]) {
  // ------------------------------------------------------
  // Parse program arguments
  // ------------------------------------------------------
  po::options_description options("Allowed options");
  po::variables_map vm;
  test_utils::add_default_options(options);
  options.add_options()
    ("profile,p", po::value<bool>()->default_value(false), "enable profiling")
    ("test_iter,t", po::value<int>()->default_value(100), "number of test iterations");

  test_utils::parse_options(argc, argv, options, vm);
  int verbosity = vm["verbosity"].as<int>();
  int do_verify = vm["verify"].as<bool>();
  int n_iterations = vm["iters"].as<int>();
  int n_warmup_iterations = vm["warmup"].as<int>();
  int trace_size = vm["trace_sz"].as<int>();
  bool do_profile = vm["profile"].as<bool>();
  int n_test_iterations = vm["test_iter"].as<int>();

  // Load instruction sequence
  std::vector<uint32_t> instr_v =
      test_utils::load_instr_binary(vm["instr"].as<std::string>());
  if (verbosity >= 1)
    std::cout << "Sequence instr count: " << instr_v.size() << std::endl;

  // ------------------------------------------------------
  // Get device, load the xclbin & kernel and register them
  // ------------------------------------------------------
  unsigned int device_index = 0;
  auto device = xrt::device(device_index);

  // Load the xclbin
  if (verbosity >= 1)
    std::cout << "Loading xclbin: " << vm["xclbin"].as<std::string>() << std::endl;
  auto xclbin = xrt::xclbin(vm["xclbin"].as<std::string>());

  // Load the kernel
  if (verbosity >= 1)
    std::cout << "Kernel opcode: " << vm["kernel"].as<std::string>() << std::endl;
  std::string Node = vm["kernel"].as<std::string>();
  // Get the kernel from the xclbin
  auto xkernels = xclbin.get_kernels();
  auto xkernel = *std::find_if(xkernels.begin(), xkernels.end(),
                               [Node, verbosity](xrt::xclbin::kernel &k) {
                                 auto name = k.get_name();
                                 if (verbosity >= 1) {
                                   std::cout << "Name: " << name << std::endl;
                                 }
                                 return name.rfind(Node, 0) == 0;
                               });
  auto kernelName = xkernel.get_name();

  // Register xclbin
  if (verbosity >= 1)
    std::cout << "Registering xclbin: " << vm["xclbin"].as<std::string>() << std::endl;
  device.register_xclbin(xclbin);

  // Get a hardware context
  if (verbosity >= 1)
    std::cout << "Getting hardware context." << std::endl;
  xrt::hw_context context(device, xclbin.get_uuid());

  // Get a kernel handle
  if (verbosity >= 1)
    std::cout << "Getting handle to kernel:" << kernelName << std::endl;
  auto kernel = xrt::kernel(context, kernelName);

  // instruction
  auto bo_instr = xrt::bo(device, instr_v.size() * sizeof(int), XCL_BO_FLAGS_CACHEABLE, kernel.group_id(1));
  void *bufInstr = bo_instr.map<void *>();
  memcpy(bufInstr, instr_v.data(), instr_v.size() * sizeof(int));

  // kernel arguments
  unsigned int opcode = 3;
"""


def codegen_host(global_tensors: dict[int, DTensor], runtime_args: list[RuntimeArgs]):
    """
    Generate the C++ code for external kernels for host CPU.
    """
    code = host_header
    with format_code(indent=2):
        buffer_list = []
        for idx, arg in enumerate(runtime_args):
            if len(arg.global_tensors) == 0:
                continue
            if arg.is_input:
                dtype = host_aie2c_type[str(arg.dtype)]
                code += format_str(
                    f"auto bo_in{idx} = xrt::bo(device, {arg.current_size} * sizeof({dtype}),"
                )

                buffer_list.append(f"bo_in{idx}")
                with format_code(indent=24):
                    code += format_str(
                        f"XRT_BO_FLAGS_HOST_ONLY, kernel.group_id({idx + 3}));"
                    )
                code += format_str(
                    f"{dtype} *bufIn{idx} = bo_in{idx}.map<{dtype} *>();"
                )
                code += format_str(f"std::vector<{dtype}> srcVec{idx};")
                for dtensor_idx in arg.global_tensors:
                    code += format_str(
                        f'std::ifstream ifile{dtensor_idx}("input{dtensor_idx}.data");'
                    )
                    code += format_str(f"if (!ifile{dtensor_idx}.is_open()) {{")
                    code += format_str(
                        '  std::cerr << "Error: Could not open input file.\\n";',
                        strip=False,
                    )
                    code += format_str("  return 1;", strip=False)
                    code += format_str("}")
                    size = np.prod(global_tensors[dtensor_idx].shape)
                    if str(global_tensors[dtensor_idx].dtype) == "i4":
                        size //= 2
                    # check if the input file has expected bytes
                    code += format_str(f"ifile{dtensor_idx}.seekg(0, std::ios::end);")
                    code += format_str(
                        f"auto ifile{dtensor_idx}_size = ifile{dtensor_idx}.tellg();"
                    )
                    code += format_str(f"ifile{dtensor_idx}.seekg(0, std::ios::beg);")
                    code += format_str(
                        f"if (ifile{dtensor_idx}_size != {size} * sizeof({dtype})) {{"
                    )
                    code += format_str(
                        '  std::cerr << "Error: Invalid input file, byte number mismatch.\\n";',
                        strip=False,
                    )
                    code += format_str("  return 1;", strip=False)
                    code += format_str("}")
                    code += format_str(
                        f"std::vector<{dtype}> vec{dtensor_idx}({size});"
                    )
                    code += format_str(
                        f"ifile{dtensor_idx}.read(reinterpret_cast<char*>(vec{dtensor_idx}.data()), {size} * sizeof({dtype}));"
                    )
                    code += format_str(
                        f"srcVec{idx}.insert(srcVec{idx}.end(), vec{dtensor_idx}.begin(), vec{dtensor_idx}.end());"
                    )
                code += format_str(
                    f"memcpy(bufIn{idx}, srcVec{idx}.data(), (srcVec{idx}.size() * sizeof({dtype})));"
                )
            else:
                code += format_str(
                    f"\nauto bo_out{idx} = xrt::bo(device, {arg.current_size} * sizeof({host_aie2c_type[str(arg.dtype)]}),",
                    strip=False,
                )
                buffer_list.append(f"bo_out{idx}")
                with format_code(indent=24):
                    code += format_str(
                        f"XRT_BO_FLAGS_HOST_ONLY, kernel.group_id({idx + 3}));"
                    )
        # trace
        code += format_str(
            "int tmp_trace_size = (trace_size > 0) ? trace_size : 1;", strip=False
        )
        code += format_str(
            f"auto bo_trace = xrt::bo(device, tmp_trace_size * 4, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id({len(runtime_args) + 3}));"
        )
        code += format_str("if (verbosity >= 1)")
        code += format_str(
            '  std::cout << "Writing data into buffer objects.\\n";', strip=False
        )
        code += format_str("char *bufTrace = bo_trace.map<char *>();")
        code += format_str("if (trace_size > 0)")
        code += format_str("  memset(bufTrace, 0, trace_size);", strip=False)

        code += format_str("\nbo_instr.sync(XCL_BO_SYNC_BO_TO_DEVICE);", strip=False)
        for idx, arg in enumerate(runtime_args):
            if len(arg.global_tensors) == 0:
                continue
            if arg.is_input:
                code += format_str(f"bo_in{idx}.sync(XCL_BO_SYNC_BO_TO_DEVICE);")
        code += format_str("if (trace_size > 0)")
        code += format_str("  bo_trace.sync(XCL_BO_SYNC_BO_TO_DEVICE);", strip=False)
        # run kernels
        code += format_str("if (verbosity >= 1)")
        code += format_str('  std::cout << "Running Kernel.\\n";', strip=False)
        buffers = ", ".join(buffer_list)
        code += format_str("if (!do_profile) {")
        with format_code(indent=4):
            code += format_str(
                "auto start = std::chrono::high_resolution_clock::now();", strip=False
            )
            code += format_str("// gid: (opcode, instr, instr_size, ...)")
            code += format_str(
                f"auto run = kernel(opcode, bo_instr, instr_v.size(), {buffers}, bo_trace);"
            )
            code += format_str("ert_cmd_state r = run.wait();")
            code += format_str(
                "\nauto end = std::chrono::high_resolution_clock::now();", strip=False
            )
            code += format_str("if (r != ERT_CMD_STATE_COMPLETED) {")
            with format_code(indent=8):
                code += format_str(
                    'std::cout << "Kernel did not complete. Returned status: " << r << "\\n";'
                )
                code += format_str("return 1;")
            code += format_str("}")
            code += format_str(
                "float npu_time = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();"
            )
            code += format_str(
                'std::cout << "NPU execution time: " << npu_time << "us\\n";'
            )
        code += format_str("} else {")
        with format_code(indent=4):
            code += format_str("for (size_t i = 0; i < n_warmup_iterations; i++) {")
            with format_code(indent=8):
                code += format_str(
                    f"auto run = kernel(opcode, bo_instr, instr_v.size(), {buffers}, bo_trace);"
                )
                code += format_str("ert_cmd_state r = run.wait();")
                code += format_str("if (r != ERT_CMD_STATE_COMPLETED) {")
                with format_code(indent=12):
                    code += format_str(
                        'std::cout << "Kernel did not complete. Returned status: " << r << "\\n";'
                    )
                    code += format_str("return 1;")
                code += format_str("}")
            code += format_str("}")
            code += format_str("float total_npu_time = 0;")
            code += format_str("float npu_time_min = 9999999;")
            code += format_str("for (size_t i = 0; i < n_test_iterations; i++) {")
            with format_code(indent=8):
                code += format_str(
                    "auto start = std::chrono::high_resolution_clock::now();",
                    strip=False,
                )
                code += format_str(
                    f"auto run = kernel(opcode, bo_instr, instr_v.size(), {buffers});"
                )
                code += format_str("run.wait();")
                code += format_str(
                    "\nauto end = std::chrono::high_resolution_clock::now();",
                    strip=False,
                )
                code += format_str(
                    "float npu_time = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();"
                )
                code += format_str("total_npu_time += npu_time;")
                code += format_str(
                    "npu_time_min = (npu_time < npu_time_min) ? npu_time : npu_time_min;"
                )
            code += format_str("}")
            code += format_str(
                'std::cout << "Avg NPU execution time: " << total_npu_time / n_test_iterations << "us\\n";'
            )
            code += format_str(
                'std::cout << "Min NPU execution time: " << npu_time_min << "us\\n";'
            )
        code += format_str("}")
        # get results
        for idx, arg in enumerate(runtime_args):
            if len(arg.global_tensors) == 0:
                continue
            if arg.is_input:
                for dtensor_idx in arg.global_tensors:
                    code += format_str(f"ifile{dtensor_idx}.close();")
            else:
                dtype = host_aie2c_type[str(arg.dtype)]

                code += format_str(
                    f"\nbo_out{idx}.sync(XCL_BO_SYNC_BO_FROM_DEVICE);", strip=False
                )
                code += format_str(
                    f"{dtype} *bufOut{idx} = bo_out{idx}.map<{dtype} *>();"
                )
                offset = 0
                for dtensor_idx in arg.global_tensors:
                    out_size = np.prod(global_tensors[dtensor_idx].shape)
                    if str(global_tensors[dtensor_idx].dtype) == "i4":
                        out_size //= 2
                    code += format_str(
                        f'std::ofstream ofile{dtensor_idx}("output{dtensor_idx}.data", std::ios::binary);'
                    )
                    code += format_str(
                        f"ofile{dtensor_idx}.write(reinterpret_cast<const char*>(bufOut{idx} + {offset}), {out_size} * sizeof({dtype}));"
                    )
                    code += format_str(f"ofile{dtensor_idx}.close();")
                    offset += out_size

        code += format_str("if (trace_size > 0) {")
        code += format_str("  bo_trace.sync(XCL_BO_SYNC_BO_FROM_DEVICE);", strip=False)
        code += format_str(
            '  test_utils::write_out_trace(((char *)bufTrace), trace_size, vm["trace_file"].as<std::string>());',
            strip=False,
        )
        code += format_str("}")
        code += format_str("return 0;")
    code += format_str("}", indent=0)
    return code


# ############################################################
# Tools
# ############################################################
class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        # Path compression
        if self.parent.setdefault(x, x) != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x, y):
        self.parent[self.find(x)] = self.find(y)


def merge_token_sets(token_sets: list) -> list:
    uf = UnionFind()
    # union all overlapping tokens
    for token_set in token_sets:
        token_list = list(token_set)
        for i in range(1, len(token_list)):
            uf.union(token_list[0], token_list[i])
    # group tokens
    groups = {}
    for token_set in token_sets:
        for token in token_set:
            root = uf.find(token)
            groups.setdefault(root, set()).add(token)
    return list(groups.values())


def string_sort_key(s: str):
    nums = tuple(int(x) for x in re.findall(r"\d+", s))
    return (len(nums), nums)


def is_inverse_transform_layout_from_hint(op1_hint, op2_hint):
    parts_1 = re.findall(r"[^_]+", op1_hint)
    parts_2 = re.findall(r"[^_]+", op2_hint)
    return (
        len(parts_1) == len(parts_2) == 4
        and parts_1[1] == "from"
        and parts_2[1] == "to"
        and parts_1[0] + parts_1[2] + parts_1[3] == parts_2[0] + parts_2[2] + parts_2[3]
    )


def is_inverse_transform_layout(op1, op2):
    # TODO: better checking
    if "layout_hint" in op1.attributes and "layout_hint" in op2.attributes:
        return is_inverse_transform_layout_from_hint(
            op1.attributes["layout_hint"].value, op2.attributes["layout_hint"].value
        )
    return False
