"""Halve the size of the exported text tower without changing its arithmetic: store the large
float32 weights as float16 and cast them back to float32 when the model loads. All computation
stays in float32, so the model runs on the plain WASM backend of onnxruntime-web."""
import json, os, sys
import numpy as np, onnx
from onnx import numpy_helper, helper, TensorProto
src, dst = sys.argv[1], sys.argv[2]
m = onnx.load(src); g = m.graph
new_nodes = []; n_conv = 0
for init in list(g.initializer):
    if init.data_type == TensorProto.FLOAT and np.prod(init.dims) >= 4096:
        a = numpy_helper.to_array(init)
        h = numpy_helper.from_array(a.astype(np.float16), init.name + "_fp16")
        g.initializer.remove(init); g.initializer.append(h)
        new_nodes.append(helper.make_node("Cast", [h.name], [init.name], to=TensorProto.FLOAT, name="cast_" + init.name.replace("/", "_")))
        n_conv += 1
nodes = new_nodes + list(g.node); del g.node[:]; g.node.extend(nodes)
onnx.save(m, dst); print("converted", n_conv, "tensors;", os.path.getsize(dst) >> 20, "MB")
if len(sys.argv) > 3:   # compare with the PyTorch fp32 embeddings of the vocabulary
    import onnxruntime as ort
    from tokenizers import Tokenizer
    out, vocab = sys.argv[3], sys.argv[4]
    phrases = json.load(open(os.path.join(vocab, "vocab.json"))); E = np.fromfile(os.path.join(vocab, "vocab.bin"), dtype=np.float32).reshape(len(phrases), -1)
    tok = Tokenizer.from_file(os.path.join(out, "tokenizer.json")); tok.enable_padding(length=77, pad_id=49407); tok.enable_truncation(77)
    enc = tok.encode_batch(phrases[:300]); ids = np.array([e.ids for e in enc], dtype=np.int64); am = np.array([e.attention_mask for e in enc], dtype=np.int64)
    o = ort.InferenceSession(dst, providers=["CPUExecutionProvider"]).run(None, {"input_ids": ids, "attention_mask": am})[0]
    o /= np.linalg.norm(o, axis=1, keepdims=True); c = (o * E[:300]).sum(1)
    print("cosine vs PyTorch fp32: mean %.5f min %.5f" % (c.mean(), c.min()))
    np.save(os.path.join(vocab, "_fp16w_first300.npy"), o)
