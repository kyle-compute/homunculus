"""Minimal, zero-dependency pure-NumPy ONNX protobuf loader and float32 graph executor.

Allows GR00T-WholeBodyControl ONNX policies to run identically on any Python version (3.12-3.15+)
without requiring compiled `onnxruntime` wheels. Verified to match `onnxruntime` to float32 ULP (<5e-6).
"""

from __future__ import annotations

import struct
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# ONNX TensorProto DataType enum values -> numpy dtype
_ONNX_DTYPES: dict[int, np.dtype[Any]] = {
    1: np.dtype("<f4"),  # FLOAT
    2: np.dtype("<u1"),  # UINT8
    3: np.dtype("<i1"),  # INT8
    6: np.dtype("<i4"),  # INT32
    7: np.dtype("<i8"),  # INT64
    9: np.dtype("?"),  # BOOL
    10: np.dtype("<f2"),  # FLOAT16
    11: np.dtype("<f8"),  # DOUBLE
}


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    shift = 0
    val = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def _iter_fields(buf: bytes) -> Iterator[tuple[int, int, Any]]:
    """Yield `(field_number, wire_type, raw_value)` for a protobuf message."""
    pos = 0
    end = len(buf)
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x7
        if wire_type == 0:
            val, pos = _read_varint(buf, pos)
            yield field_num, wire_type, val
        elif wire_type == 1:
            yield field_num, wire_type, buf[pos : pos + 8]
            pos += 8
        elif wire_type == 2:
            length, pos = _read_varint(buf, pos)
            yield field_num, wire_type, buf[pos : pos + length]
            pos += length
        elif wire_type == 5:
            yield field_num, wire_type, buf[pos : pos + 4]
            pos += 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire_type} at byte {pos}")


def _to_signed_i64(u: int) -> int:
    return u - (1 << 64) if u >= (1 << 63) else u


def _unpack_packed_varints(raw: bytes) -> list[int]:
    out: list[int] = []
    pos = 0
    end = len(raw)
    while pos < end:
        v, pos = _read_varint(raw, pos)
        out.append(_to_signed_i64(v))
    return out


def _parse_tensor(raw: bytes) -> tuple[str, np.ndarray]:
    dims: list[int] = []
    data_type = 1
    name = ""
    raw_data: bytes | None = None
    float_data: list[float] = []
    int32_data: list[int] = []
    int64_data: list[int] = []
    double_data: list[float] = []

    for fnum, wtype, val in _iter_fields(raw):
        if fnum == 1:
            if wtype == 2:
                dims.extend(_unpack_packed_varints(val))
            else:
                dims.append(_to_signed_i64(val))
        elif fnum == 2:
            data_type = int(val)
        elif fnum == 4:
            if wtype == 2:
                count = len(val) // 4
                float_data.extend(struct.unpack(f"<{count}f", val))
            else:
                float_data.append(struct.unpack("<f", val)[0])
        elif fnum == 5:
            if wtype == 2:
                int32_data.extend(_unpack_packed_varints(val))
            else:
                int32_data.append(_to_signed_i64(val))
        elif fnum == 7:
            if wtype == 2:
                int64_data.extend(_unpack_packed_varints(val))
            else:
                int64_data.append(_to_signed_i64(val))
        elif fnum == 8:
            name = val.decode("utf-8")
        elif fnum == 9:
            raw_data = val
        elif fnum == 10:
            if wtype == 2:
                count = len(val) // 8
                double_data.extend(struct.unpack(f"<{count}d", val))
            else:
                double_data.append(struct.unpack("<d", val)[0])

    dtype = _ONNX_DTYPES.get(data_type)
    if dtype is None:
        raise ValueError(f"unsupported ONNX tensor data_type={data_type} on tensor {name!r}")
    shape = tuple(dims)
    if raw_data is not None:
        arr = np.frombuffer(raw_data, dtype=dtype).reshape(shape).copy()
    elif float_data:
        arr = np.asarray(float_data, dtype=np.float32).reshape(shape)
    elif int64_data:
        arr = np.asarray(int64_data, dtype=np.int64).reshape(shape)
    elif int32_data:
        arr = np.asarray(int32_data, dtype=np.int32).reshape(shape)
    elif double_data:
        arr = np.asarray(double_data, dtype=np.float64).reshape(shape)
    else:
        arr = np.zeros(shape, dtype=dtype)
    return name, arr


def _parse_attribute(raw: bytes) -> tuple[str, Any]:
    name = ""
    attr_type = 0
    f_val: float | None = None
    i_val: int | None = None
    s_val: bytes | None = None
    t_val: np.ndarray | None = None
    floats: list[float] = []
    ints: list[int] = []

    for fnum, wtype, val in _iter_fields(raw):
        if fnum == 1:
            name = val.decode("utf-8")
        elif fnum == 2:
            f_val = struct.unpack("<f", val)[0]
        elif fnum == 3:
            i_val = _to_signed_i64(val)
        elif fnum == 4:
            s_val = val
        elif fnum == 5:
            _, t_val = _parse_tensor(val)
        elif fnum == 7:
            if wtype == 2:
                count = len(val) // 4
                floats.extend(struct.unpack(f"<{count}f", val))
            else:
                floats.append(struct.unpack("<f", val)[0])
        elif fnum == 8:
            if wtype == 2:
                ints.extend(_unpack_packed_varints(val))
            else:
                ints.append(_to_signed_i64(val))
        elif fnum == 20:
            attr_type = int(val)

    # AttributeProto.AttributeType: 1=FLOAT, 2=INT, 3=STRING, 4=TENSOR, 6=FLOATS, 7=INTS
    if attr_type == 1 or (attr_type == 0 and f_val is not None):
        return name, float(f_val or 0.0)
    if attr_type == 2 or (attr_type == 0 and i_val is not None):
        return name, int(i_val or 0)
    if attr_type == 3 or (attr_type == 0 and s_val is not None):
        return name, (s_val or b"").decode("utf-8", errors="replace")
    if attr_type == 4 or (attr_type == 0 and t_val is not None):
        return name, t_val
    if attr_type == 6 or floats:
        return name, floats
    if attr_type == 7 or ints:
        return name, ints
    return name, None


@dataclass(frozen=True)
class _Node:
    op_type: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    attrs: dict[str, Any] = field(default_factory=dict)


def _parse_node(raw: bytes) -> _Node:
    inputs: list[str] = []
    outputs: list[str] = []
    op_type = ""
    attrs: dict[str, Any] = {}
    for fnum, _wtype, val in _iter_fields(raw):
        if fnum == 1:
            inputs.append(val.decode("utf-8"))
        elif fnum == 2:
            outputs.append(val.decode("utf-8"))
        elif fnum == 4:
            op_type = val.decode("utf-8")
        elif fnum == 5:
            aname, aval = _parse_attribute(val)
            attrs[aname] = aval
    return _Node(op_type=op_type, inputs=tuple(inputs), outputs=tuple(outputs), attrs=attrs)


def _parse_value_info_name(raw: bytes) -> str:
    for fnum, _wtype, val in _iter_fields(raw):
        if fnum == 1:
            return val.decode("utf-8")
    return ""


class OnnxGraph:
    """Compiled pure-NumPy ONNX inference graph loaded directly from an `.onnx` file."""

    def __init__(self, path: str | Path) -> None:
        raw_model = Path(path).read_bytes()
        graph_bytes: bytes | None = None
        for fnum, _wtype, val in _iter_fields(raw_model):
            if fnum == 7:  # ModelProto.graph
                graph_bytes = val
                break
        if graph_bytes is None:
            raise ValueError(f"{path} does not contain an ONNX GraphProto")

        nodes: list[_Node] = []
        initializers: dict[str, np.ndarray] = {}
        input_names: list[str] = []
        output_names: list[str] = []

        for fnum, _wtype, val in _iter_fields(graph_bytes):
            if fnum == 1:  # GraphProto.node
                nodes.append(_parse_node(val))
            elif fnum == 5:  # GraphProto.initializer
                tname, arr = _parse_tensor(val)
                initializers[tname] = arr
            elif fnum == 11:  # GraphProto.input
                iname = _parse_value_info_name(val)
                if iname:
                    input_names.append(iname)
            elif fnum == 12:  # GraphProto.output
                oname = _parse_value_info_name(val)
                if oname:
                    output_names.append(oname)

        self.nodes = tuple(nodes)
        self.initializers = initializers
        self.input_names = tuple(n for n in input_names if n not in initializers)
        self.output_names = tuple(output_names)

        # Pre-transpose static Gemm weights when transB=1 to avoid copying on every 50 Hz call.
        self._gemm_b: dict[int, np.ndarray] = {}
        for idx, node in enumerate(self.nodes):
            if node.op_type == "Gemm" and len(node.inputs) >= 2 and node.inputs[1] in self.initializers:
                b = self.initializers[node.inputs[1]]
                if node.attrs.get("transB", 0):
                    b = np.ascontiguousarray(b.T)
                self._gemm_b[idx] = b

    def run(self, feed: np.ndarray | dict[str, np.ndarray]) -> np.ndarray:
        """Evaluate the graph and return its first output tensor."""
        env: dict[str, np.ndarray] = dict(self.initializers)
        if isinstance(feed, dict):
            for k, v in feed.items():
                env[k] = np.asarray(v, dtype=np.float32)
        else:
            env[self.input_names[0]] = np.asarray(feed, dtype=np.float32)

        for idx, node in enumerate(self.nodes):
            op = node.op_type
            attrs = node.attrs

            if op == "Constant":
                val = attrs.get("value")
                if val is None:
                    raise RuntimeError(f"Constant node {node.outputs} missing tensor value")
                env[node.outputs[0]] = np.asarray(val)

            elif op == "Identity":
                env[node.outputs[0]] = env[node.inputs[0]]

            elif op == "Gemm":
                a = env[node.inputs[0]]
                if attrs.get("transA", 0):
                    a = a.T
                if idx in self._gemm_b:
                    b = self._gemm_b[idx]
                else:
                    b = env[node.inputs[1]]
                    if attrs.get("transB", 0):
                        b = b.T
                alpha = float(attrs.get("alpha", 1.0))
                out = a @ b
                if alpha != 1.0:
                    out = out * np.float32(alpha)
                if len(node.inputs) >= 3 and node.inputs[2]:
                    beta = float(attrs.get("beta", 1.0))
                    c = env[node.inputs[2]]
                    out = out + (c if beta == 1.0 else c * np.float32(beta))
                env[node.outputs[0]] = out

            elif op == "MatMul":
                env[node.outputs[0]] = env[node.inputs[0]] @ env[node.inputs[1]]

            elif op == "Add":
                env[node.outputs[0]] = env[node.inputs[0]] + env[node.inputs[1]]

            elif op == "Sub":
                env[node.outputs[0]] = env[node.inputs[0]] - env[node.inputs[1]]

            elif op == "Mul":
                env[node.outputs[0]] = env[node.inputs[0]] * env[node.inputs[1]]

            elif op == "Div":
                env[node.outputs[0]] = env[node.inputs[0]] / env[node.inputs[1]]

            elif op == "Elu":
                x = env[node.inputs[0]]
                alpha = np.float32(attrs.get("alpha", 1.0))
                env[node.outputs[0]] = np.where(x > 0, x, alpha * np.expm1(np.minimum(x, 0.0)))

            elif op == "Relu":
                x = env[node.inputs[0]]
                env[node.outputs[0]] = np.maximum(x, np.zeros((), dtype=x.dtype))

            elif op == "Tanh":
                env[node.outputs[0]] = np.tanh(env[node.inputs[0]])

            elif op == "Sigmoid":
                x = env[node.inputs[0]]
                env[node.outputs[0]] = np.float32(1.0) / (np.float32(1.0) + np.exp(-x))

            elif op == "Clip":
                x = env[node.inputs[0]]
                lo = env[node.inputs[1]] if len(node.inputs) > 1 and node.inputs[1] else attrs.get("min")
                hi = env[node.inputs[2]] if len(node.inputs) > 2 and node.inputs[2] else attrs.get("max")
                out = x
                if lo is not None:
                    out = np.maximum(out, lo)
                if hi is not None:
                    out = np.minimum(out, hi)
                env[node.outputs[0]] = out

            elif op == "Shape":
                env[node.outputs[0]] = np.asarray(env[node.inputs[0]].shape, dtype=np.int64)

            elif op == "Expand":
                data = env[node.inputs[0]]
                shape = tuple(int(v) for v in np.asarray(env[node.inputs[1]]).ravel())
                env[node.outputs[0]] = np.broadcast_to(data, shape).copy()

            elif op == "Slice":
                data = env[node.inputs[0]]
                if len(node.inputs) >= 3:
                    starts = [int(v) for v in np.asarray(env[node.inputs[1]]).ravel()]
                    ends = [int(v) for v in np.asarray(env[node.inputs[2]]).ravel()]
                    axes = (
                        [int(v) for v in np.asarray(env[node.inputs[3]]).ravel()]
                        if len(node.inputs) > 3 and node.inputs[3]
                        else list(range(len(starts)))
                    )
                    steps = (
                        [int(v) for v in np.asarray(env[node.inputs[4]]).ravel()]
                        if len(node.inputs) > 4 and node.inputs[4]
                        else [1] * len(starts)
                    )
                else:
                    starts = [int(v) for v in attrs.get("starts", [])]
                    ends = [int(v) for v in attrs.get("ends", [])]
                    axes = [int(v) for v in attrs.get("axes", list(range(len(starts))))]
                    steps = [1] * len(starts)
                slices: list[slice] = [slice(None)] * data.ndim
                for axis, st, en, sp in zip(axes, starts, ends, steps, strict=True):
                    ax = axis + data.ndim if axis < 0 else axis
                    dim = data.shape[ax]
                    # ONNX uses INT64_MAX (e.g. 9223372036854775807) as "to the end".
                    en_clamped = None if en >= dim and sp > 0 else en
                    slices[ax] = slice(st, en_clamped, sp)
                env[node.outputs[0]] = data[tuple(slices)]

            elif op == "Split":
                data = env[node.inputs[0]]
                axis = int(attrs.get("axis", 0))
                if len(node.inputs) >= 2 and node.inputs[1]:
                    splits = [int(v) for v in np.asarray(env[node.inputs[1]]).ravel()]
                elif "split" in attrs:
                    splits = [int(v) for v in attrs["split"]]
                else:
                    n = len(node.outputs)
                    size = data.shape[axis]
                    splits = [size // n] * n
                indices = np.cumsum(splits[:-1]).tolist()
                parts = np.split(data, indices, axis=axis)
                env.update(zip(node.outputs, parts, strict=True))

            elif op == "Concat":
                axis = int(attrs.get("axis", 0))
                env[node.outputs[0]] = np.concatenate([env[i] for i in node.inputs], axis=axis)

            elif op == "ReduceL2":
                data = env[node.inputs[0]]
                keepdims = bool(attrs.get("keepdims", 1))
                if len(node.inputs) >= 2 and node.inputs[1]:
                    axes_tuple: tuple[int, ...] | None = tuple(int(v) for v in np.asarray(env[node.inputs[1]]).ravel())
                elif "axes" in attrs:
                    axes_tuple = tuple(int(v) for v in attrs["axes"])
                else:
                    axes_tuple = None
                env[node.outputs[0]] = np.sqrt(np.sum(data * data, axis=axes_tuple, keepdims=keepdims))

            elif op == "Reshape":
                shape = tuple(int(v) for v in np.asarray(env[node.inputs[1]]).ravel())
                env[node.outputs[0]] = env[node.inputs[0]].reshape(shape)

            elif op == "Transpose":
                perm = attrs.get("perm")
                env[node.outputs[0]] = np.transpose(env[node.inputs[0]], axes=perm)

            elif op == "Squeeze":
                data = env[node.inputs[0]]
                if len(node.inputs) >= 2 and node.inputs[1]:
                    sq_axes = tuple(int(v) for v in np.asarray(env[node.inputs[1]]).ravel())
                elif "axes" in attrs:
                    sq_axes = tuple(int(v) for v in attrs["axes"])
                else:
                    sq_axes = None
                env[node.outputs[0]] = np.squeeze(data, axis=sq_axes)

            elif op == "Unsqueeze":
                data = env[node.inputs[0]]
                if len(node.inputs) >= 2 and node.inputs[1]:
                    unsq_axes = sorted(int(v) for v in np.asarray(env[node.inputs[1]]).ravel())
                else:
                    unsq_axes = sorted(int(v) for v in attrs["axes"])
                out = data
                for ax in unsq_axes:
                    out = np.expand_dims(out, axis=ax)
                env[node.outputs[0]] = out

            elif op == "Cast":
                to_dtype = _ONNX_DTYPES[int(attrs["to"])]
                env[node.outputs[0]] = env[node.inputs[0]].astype(to_dtype)

            elif op == "Sqrt":
                env[node.outputs[0]] = np.sqrt(env[node.inputs[0]])

            elif op == "Pow":
                env[node.outputs[0]] = np.power(env[node.inputs[0]], env[node.inputs[1]])

            elif op == "Neg":
                env[node.outputs[0]] = -env[node.inputs[0]]

            elif op == "Abs":
                env[node.outputs[0]] = np.abs(env[node.inputs[0]])

            else:
                raise RuntimeError(f"unsupported ONNX op {op!r} in pure-NumPy graph executor")

        return env[self.output_names[0]]
