"""
Minimal Caffe -> ONNX converter (no caffe / onnx packages needed).

Why: OpenCV 5 removed its Caffe importer, and the ImageNet-pretrained
MobileNet v1/v2 and SqueezeNet weights we use are published as .caffemodel
files. This script decodes the .caffemodel protobuf by hand, parses the
deploy.prototxt text file, and writes an ONNX model that both
cv2.dnn.readNetFromONNX and onnxruntime can run.

Supported layer types: Input, Convolution (incl. grouped/depthwise),
BatchNorm, Scale, ReLU, Eltwise(SUM), Pooling (MAX/AVE, global, Caffe ceil
rounding), Concat, Dropout (removed), Softmax, InnerProduct.

Usage:
    python caffe2onnx_min.py deploy.prototxt weights.caffemodel out.onnx \
        --extra-outputs pool6
"""
import argparse
import re
import struct

import numpy as np


# --------------------------------------------------------------------------
# 1. protobuf wire-format decoder (enough for caffemodel)
# --------------------------------------------------------------------------
def _read_varint(buf, pos):
    result, shift = 0, 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, pos
        shift += 7


def decode_message(buf):
    """Return {field_number: [(wire_type, value_bytes_or_int), ...]}."""
    fields, pos, n = {}, 0, len(buf)
    while pos < n:
        key, pos = _read_varint(buf, pos)
        field, wt = key >> 3, key & 7
        if wt == 0:
            val, pos = _read_varint(buf, pos)
        elif wt == 1:
            val = buf[pos:pos + 8]
            pos += 8
        elif wt == 2:
            ln, pos = _read_varint(buf, pos)
            val = buf[pos:pos + ln]
            pos += ln
        elif wt == 5:
            val = buf[pos:pos + 4]
            pos += 4
        else:
            raise ValueError(f"unsupported wire type {wt}")
        fields.setdefault(field, []).append((wt, val))
    return fields


def _floats(entries):
    out = []
    for wt, v in entries:
        if wt == 2:  # packed
            out.append(np.frombuffer(v, dtype="<f4"))
        else:  # wt == 5, single float
            out.append(np.frombuffer(v, dtype="<f4"))
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def _ints(entries):
    out = []
    for wt, v in entries:
        if wt == 2:
            p = 0
            while p < len(v):
                x, p = _read_varint(v, p)
                out.append(x)
        else:
            out.append(v)
    return out


def parse_blob(buf):
    f = decode_message(buf)
    data = _floats(f.get(5, []))
    if 7 in f:  # BlobShape
        shape = _ints(decode_message(f[7][0][1]).get(1, []))
    else:  # legacy num/channels/height/width
        shape = [f[k][0][1] if k in f else 1 for k in (1, 2, 3, 4)]
    return data.reshape(shape) if int(np.prod(shape)) == data.size else data


def load_caffemodel(path):
    buf = open(path, "rb").read()
    net = decode_message(buf)
    weights = {}
    for wt, lbuf in net.get(100, []):  # new-style LayerParameter
        lf = decode_message(lbuf)
        name = lf[1][0][1].decode()
        blobs = [parse_blob(b) for _, b in lf.get(7, [])]
        if blobs:
            weights[name] = blobs
    for wt, lbuf in net.get(2, []):  # V1LayerParameter (old caffe)
        lf = decode_message(lbuf)
        name = lf[4][0][1].decode()
        blobs = [parse_blob(b) for _, b in lf.get(6, [])]
        if blobs:
            weights[name] = blobs
    return weights


# --------------------------------------------------------------------------
# 2. prototxt text parser
# --------------------------------------------------------------------------
def parse_prototxt(path):
    txt = open(path).read()
    txt = re.sub(r"#.*", "", txt)
    tokens = re.findall(r'"[^"]*"|[{}]|[^\s{}:]+:?|:', txt)

    def parse_block(i):
        d = {}
        while i < len(tokens):
            t = tokens[i]
            if t == "}":
                return d, i + 1
            key = t.rstrip(":")
            if i + 1 < len(tokens) and tokens[i + 1] == "{":
                val, i = parse_block(i + 2)
            else:
                nxt = tokens[i + 1]
                if nxt == "{":
                    val, i = parse_block(i + 2)
                else:
                    val, i = nxt.strip('"'), i + 2
            d.setdefault(key, []).append(val)
        return d, i

    root, _ = parse_block(0)
    return root


def g(d, key, default=None, cast=str):
    if d is None or key not in d:
        return default
    return cast(d[key][0])


# --------------------------------------------------------------------------
# 3. protobuf encoder for ONNX
# --------------------------------------------------------------------------
def _varint(x):
    out = bytearray()
    if x < 0:
        x += 1 << 64
    while True:
        b = x & 0x7F
        x >>= 7
        if x:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def f_varint(field, x):
    return _varint(field << 3 | 0) + _varint(x)


def f_bytes(field, b):
    if isinstance(b, str):
        b = b.encode()
    return _varint(field << 3 | 2) + _varint(len(b)) + b


def f_float(field, x):
    return _varint(field << 3 | 5) + struct.pack("<f", x)


def tensor_proto(name, arr):
    arr = np.ascontiguousarray(arr)
    dtype = {np.dtype("float32"): 1, np.dtype("int64"): 7}[arr.dtype]
    out = b"".join(f_varint(1, d) for d in arr.shape)
    out += f_varint(2, dtype) + f_bytes(8, name) + f_bytes(9, arr.tobytes())
    return out


def attr(name, value):
    out = f_bytes(1, name)
    if isinstance(value, float):
        return out + f_float(2, value) + f_varint(20, 1)
    if isinstance(value, int):
        return out + f_varint(3, value) + f_varint(20, 2)
    if isinstance(value, (list, tuple)):
        return out + b"".join(f_varint(8, v) for v in value) + f_varint(20, 7)
    raise TypeError(value)


def node_proto(op, inputs, outputs, name, **attrs):
    out = b"".join(f_bytes(1, i) for i in inputs)
    out += b"".join(f_bytes(2, o) for o in outputs)
    out += f_bytes(3, name) + f_bytes(4, op)
    out += b"".join(f_bytes(5, attr(k, v)) for k, v in attrs.items())
    return out


def value_info(name, shape=None):
    tensor_type = f_varint(1, 1)  # elem_type FLOAT
    if shape is not None:
        dims = b"".join(
            f_bytes(1, f_varint(1, d) if isinstance(d, int) else f_bytes(2, d))
            for d in shape
        )
        tensor_type += f_bytes(2, dims)
    return f_bytes(1, name) + f_bytes(2, f_bytes(1, tensor_type))


# --------------------------------------------------------------------------
# 4. conversion
# --------------------------------------------------------------------------
def convert(prototxt, caffemodel, out_path, extra_outputs=()):
    net = parse_prototxt(prototxt)
    W = load_caffemodel(caffemodel)
    nodes, inits = [], []
    cur = {}  # caffe blob name -> current onnx tensor name

    if "input" in net:
        in_name = net["input"][0]
        dims = [int(x) for x in net.get("input_dim", [])] or [
            int(x) for x in net["input_shape"][0]["dim"]
        ]
    else:
        lay0 = [l for l in net["layer"] if l["type"][0] == "Input"][0]
        in_name = lay0["top"][0]
        dims = [int(x) for x in lay0["input_param"][0]["shape"][0]["dim"]]
    cur[in_name] = in_name
    C, H, Wd = dims[1:]

    def init(name, arr):
        inits.append(tensor_proto(name, np.asarray(arr, np.float32)))
        return name

    layers = net.get("layer", net.get("layers", []))
    pending_bn = {}
    for L in layers:
        name, typ = L["name"][0], L["type"][0]
        bottoms = [cur[b] for b in L.get("bottom", [])]
        tops = L.get("top", [])
        out = f"{name}__out"
        if typ == "Input":
            continue
        if typ == "Convolution":
            p = L.get("convolution_param", [{}])[0]
            k = g(p, "kernel_size", None, int)
            kh = g(p, "kernel_h", k, int)
            kw = g(p, "kernel_w", k, int)
            s = g(p, "stride", 1, int)
            pad = g(p, "pad", 0, int)
            ph, pw = g(p, "pad_h", pad, int), g(p, "pad_w", pad, int)
            group = g(p, "group", 1, int)
            dil = g(p, "dilation", 1, int)
            blobs = W[name]
            ins = bottoms + [init(name + "_W", blobs[0])]
            if len(blobs) > 1:
                ins.append(init(name + "_b", blobs[1].reshape(-1)))
            nodes.append(node_proto("Conv", ins, [out], name,
                                    kernel_shape=[kh, kw], strides=[s, s],
                                    pads=[ph, pw, ph, pw], group=group,
                                    dilations=[dil, dil]))
        elif typ == "BatchNorm":
            mean, var, sf = W[name][:3]
            f = 0.0 if sf.reshape(-1)[0] == 0 else 1.0 / sf.reshape(-1)[0]
            p = L.get("batch_norm_param", [{}])[0]
            eps = g(p, "eps", 1e-5, float)
            c = mean.size
            ins = bottoms + [init(name + "_g", np.ones(c)), init(name + "_beta", np.zeros(c)),
                             init(name + "_m", mean.reshape(-1) * f),
                             init(name + "_v", var.reshape(-1) * f)]
            nodes.append(node_proto("BatchNormalization", ins, [out], name, epsilon=float(eps)))
        elif typ == "Scale":
            blobs = W[name]
            c = blobs[0].size
            gamma = init(name + "_s", blobs[0].reshape(c, 1, 1))
            nodes.append(node_proto("Mul", [bottoms[0], gamma], [out + "_mul"], name + "_mul"))
            if len(blobs) > 1:
                beta = init(name + "_bias", blobs[1].reshape(c, 1, 1))
                nodes.append(node_proto("Add", [out + "_mul", beta], [out], name + "_add"))
            else:
                out = out + "_mul"
        elif typ == "ReLU":
            nodes.append(node_proto("Relu", bottoms, [out], name))
        elif typ == "Eltwise":
            p = L.get("eltwise_param", [{}])[0]
            op = g(p, "operation", "SUM")
            assert op == "SUM", op
            nodes.append(node_proto("Sum", bottoms, [out], name))
        elif typ == "Concat":
            p = L.get("concat_param", [{}])[0]
            nodes.append(node_proto("Concat", bottoms, [out], name, axis=g(p, "axis", 1, int)))
        elif typ == "Pooling":
            p = L.get("pooling_param", [{}])[0]
            pool = g(p, "pool", "MAX")
            if g(p, "global_pooling", "false") == "true":
                op = "GlobalAveragePool" if pool == "AVE" else "GlobalMaxPool"
                nodes.append(node_proto(op, bottoms, [out], name))
            else:
                k = g(p, "kernel_size", 1, int)
                s = g(p, "stride", 1, int)
                pad = g(p, "pad", 0, int)
                op = "AveragePool" if pool == "AVE" else "MaxPool"
                extra = {"count_include_pad": 1} if op == "AveragePool" else {}
                nodes.append(node_proto(op, bottoms, [out], name, kernel_shape=[k, k],
                                        strides=[s, s], pads=[pad, pad, pad, pad],
                                        ceil_mode=1, **extra))  # Caffe rounds up
        elif typ == "Dropout":
            out = bottoms[0]
        elif typ == "Softmax":
            nodes.append(node_proto("Softmax", bottoms, [out], name, axis=1))
        elif typ == "InnerProduct":
            blobs = W[name]
            w = blobs[0].reshape(blobs[0].shape[0], -1)
            nodes.append(node_proto("Flatten", bottoms, [out + "_flat"], name + "_flat", axis=1))
            ins = [out + "_flat", init(name + "_W", w)]
            if len(blobs) > 1:
                ins.append(init(name + "_b", blobs[1].reshape(-1)))
            nodes.append(node_proto("Gemm", ins, [out], name, transB=1))
        else:
            raise NotImplementedError(f"layer type {typ} ({name})")
        for t in tops:
            cur[t] = out

    final = cur[layers[-1]["top"][0]]
    outputs = [(final, "prob")] + [(cur[e], e) for e in extra_outputs]
    # rename graph outputs with Identity nodes so they get readable names
    for src, dst in outputs:
        nodes.append(node_proto("Identity", [src], ["out_" + dst.replace("/", "_")], "id_" + dst))

    graph = b"".join(f_bytes(1, n) for n in nodes)
    graph += f_bytes(2, "converted")
    graph += b"".join(f_bytes(5, t) for t in inits)
    graph += f_bytes(11, value_info(in_name, ["N", C, H, Wd]))
    for _, dst in outputs:
        graph += f_bytes(12, value_info("out_" + dst.replace("/", "_"), ["N", "c_" + dst.replace("/", "_"), "h_" + dst.replace("/", "_"), "w_" + dst.replace("/", "_")]))
    opset = f_bytes(1, "") + f_varint(2, 13)
    model = f_varint(1, 7) + f_bytes(2, "caffe2onnx_min") + f_bytes(8, opset) + f_bytes(7, graph)
    open(out_path, "wb").write(model)
    return in_name, [("out_" + d.replace("/", "_")) for _, d in outputs]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("prototxt")
    ap.add_argument("caffemodel")
    ap.add_argument("out")
    ap.add_argument("--extra-outputs", nargs="*", default=[])
    a = ap.parse_args()
    print(convert(a.prototxt, a.caffemodel, a.out, a.extra_outputs))
