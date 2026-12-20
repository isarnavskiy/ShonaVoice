"""Convert an Optimum ONNX export of NLLB-200 into the layout the app's translator reads.

The app (Nllb.kt) expects, in one folder:
  encoder.onnx              input_ids, attention_mask -> last_hidden_state
  decoder.onnx              merged decoder (use_cache_branch) with next_token, beam_logprobs, beam_tokens
  config.json               language tokens and the SentencePiece size
  sentencepiece.bpe.model   the shared NLLB tokenizer

Weights are quantized to INT8 like the built-in 600M model. The output layer multiplies the INT8
vocabulary matrix directly (MatMulInteger) instead of dequantizing it on every step.

With --bits 4 the matrices of every layer are stored in 4 bits (MatMulNBits, blocks of 32 values with
their own scale, INT8 arithmetic on the phone). The embeddings and the output layer stay INT8: they
decide which words come out, and 4 bits there costs the most quality for the least space.

    optimum-cli export onnx --model facebook/nllb-200-distilled-1.3B --task text2text-generation-with-past \
        --no-post-process export/
    python tools/variants/build_nllb_large.py export/ out/nllb-1.3b
    python tools/variants/build_nllb_large.py --bits 4 export/ out/nllb-1.3b-int4
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import QuantType, quantize_dynamic

CONFIG = {"rus": 256147, "sna": 256157, "piece_count": 256000}
BEAM_K = 4  # The built-in decoder returns four candidates per step; Nllb.kt keeps the best three.


def quantize(source: Path, target: Path):
    quantize_dynamic(
        str(source), str(target),
        weight_type=QuantType.QInt8,
        per_channel=False,
        reduce_range=False,
        extra_options={"EnableSubgraph": True},
    )


def quantize4(source: Path, target: Path, work: Path):
    """INT4 MatMulNBits for the layers, then INT8 for the embeddings (Gather). The output layer is left
    in float here; int8_output_layer turns it into MatMulInteger after merging."""
    from onnxruntime.quantization import QuantFormat
    from onnxruntime.quantization.matmul_nbits_quantizer import DefaultWeightOnlyQuantConfig, MatMulNBitsQuantizer

    model = onnx.load(str(source))
    exclude = [n.name for n in model.graph.node if "lm_head" in n.name]
    config = DefaultWeightOnlyQuantConfig(block_size=32, is_symmetric=True, accuracy_level=4,
                                          quant_format=QuantFormat.QOperator, op_types_to_quantize=("MatMul",))
    quantizer = MatMulNBitsQuantizer(model, nodes_to_exclude=exclude, algo_config=config)
    quantizer.process()
    nbits = work / (target.stem + "-nbits.onnx")
    # The float embeddings and output layer can still exceed protobuf's 2 GB limit at this point.
    quantizer.model.save_model_to_file(str(nbits), use_external_data_format=True)
    del model, quantizer
    count = sum(1 for n in onnx.load(str(nbits), load_external_data=False).graph.node if n.op_type == "MatMulNBits")
    print(f"{source.name}: {count} MatMulNBits", flush=True)
    quantize_dynamic(
        str(nbits), str(target),
        op_types_to_quantize=["Gather"],
        weight_type=QuantType.QInt8,
        per_channel=False,
        reduce_range=False,
        extra_options={"EnableSubgraph": True},
    )
    for f in list(work.iterdir()):
        if f.name.startswith(nbits.name):
            f.unlink()


def initializers(graph):
    return {t.name: t for t in graph.initializer}


def int8_output_layer(model):
    """Make every lm_head MatMul an INT8 MatMulInteger. Returns how many were changed."""
    main = model.graph
    shared_inits = initializers(main)
    added = {}
    changed = 0

    def ensure_transposed_int8(weight_name, weight_tensor, scale_name, zero_name):
        """A [hidden, vocab] INT8 matrix in the main graph, created once for both branches."""
        key = (weight_name, "T")
        if key in added:
            return added[key]
        name = weight_name + "_nikita_transposed"
        main.node.insert(0, helper.make_node("Transpose", [weight_name], [name], name=name + "/op"))
        added[key] = (name, scale_name, zero_name)
        return added[key]

    def quantize_float(weight, transpose):
        # Both branches of the merged decoder share one output matrix: quantize it once.
        key = (weight.name, transpose)
        if key in added:
            return added[key]
        array = numpy_helper.to_array(weight).astype(np.float32)
        if transpose:
            array = array.T
        scale = float(np.abs(array).max() / 127.0) or 1.0
        q = np.clip(np.round(array / scale), -127, 127).astype(np.int8)
        base = weight.name + "_nikita_int8"
        main.initializer.extend([
            numpy_helper.from_array(q, base),
            numpy_helper.from_array(np.array(scale, dtype=np.float32), base + "_scale"),
            numpy_helper.from_array(np.array(0, dtype=np.int8), base + "_zero"),
        ])
        added[key] = (base, base + "_scale", base + "_zero")
        return added[key]

    graphs = [main] + [a.g for n in main.node for a in n.attribute if a.type == onnx.AttributeProto.GRAPH]
    for graph in graphs:
        nodes = list(graph.node)
        producers = {out: n for n in nodes for out in n.output}
        local = initializers(graph)
        for matmul in nodes:
            if matmul.op_type != "MatMul" or "lm_head" not in matmul.name:
                continue
            removed = []
            b = matmul.input[1]
            weight = scale = zero = None
            producer = producers.get(b)
            if producer is not None and producer.op_type == "DequantizeLinear":
                # B = DequantizeLinear(Wq) where Wq is already [hidden, vocab].
                weight, scale, zero = producer.input
                removed.append(producer)
            elif producer is not None and producer.op_type == "Transpose":
                inner = producers.get(producer.input[0])
                removed.append(producer)
                if inner is not None and inner.op_type == "DequantizeLinear":
                    removed.append(inner)
                    wq, scale, zero = inner.input
                    weight, scale, zero = ensure_transposed_int8(wq, None, scale, zero)
                else:
                    source = producer.input[0]
                    tensor = local.get(source, shared_inits.get(source))
                    if tensor is None:
                        raise SystemExit(f"Unexpected lm_head input in {matmul.name}.")
                    weight, scale, zero = quantize_float(tensor, transpose=True)
            else:
                tensor = local.get(b, shared_inits.get(b))
                if tensor is None:
                    raise SystemExit(f"Unexpected lm_head input in {matmul.name}.")
                weight, scale, zero = quantize_float(tensor, transpose=False)
            # Other consumers may still need the removed nodes' outputs.
            users = {i for n in nodes if n is not matmul for i in n.input}
            removed = [n for n in removed if not any(o in users for o in n.output)]
            p = matmul.name + "_int8"
            replacement = [
                helper.make_node("DynamicQuantizeLinear", [matmul.input[0]], [p + "/x", p + "/x_scale", p + "/x_zero"], name=p + "/quantize"),
                helper.make_node("MatMulInteger", [p + "/x", weight, p + "/x_zero", zero], [p + "/acc"], name=p + "/matmul"),
                helper.make_node("Cast", [p + "/acc"], [p + "/acc_float"], name=p + "/cast", to=TensorProto.FLOAT),
                helper.make_node("Mul", [p + "/x_scale", scale], [p + "/scale"], name=p + "/scale"),
                helper.make_node("Mul", [p + "/acc_float", p + "/scale"], list(matmul.output), name=p + "/rescale"),
            ]
            kept = []
            for n in graph.node:
                if n is matmul:
                    kept.extend(replacement)
                elif not any(n is r for r in removed):
                    kept.append(n)
            del graph.node[:]
            graph.node.extend(kept)
            changed += 1
    return changed


def local_nbits_weights(model):
    """Give every MatMulNBits inside a branch of the merged decoder its own copy of its weights.

    merge_decoders moves weights shared by both branches into the main graph. ONNX Runtime on ARM64
    (accuracy_level 4, KleidiAI) prepacks MatMulNBits weights when the session is created and does not
    see initializers of the enclosing graph there: the phone crashes with a null pointer while loading
    the model (microsoft/onnxruntime#31141). Weights local to the branch are seen. The copy costs the
    size of the 4-bit layers once more (about 100 MB for 600M, 200 MB for 1.3B). Returns the count.
    """
    main = model.graph
    outer = {t.name: t for t in main.initializer}
    copied = 0
    for node in main.node:
        for attribute in node.attribute:
            if attribute.type != onnx.AttributeProto.GRAPH:
                continue
            branch = attribute.g
            local = {t.name for t in branch.initializer}
            for n in branch.node:
                if n.op_type != "MatMulNBits":
                    continue
                for name in n.input[1:]:
                    if name and name in outer and name not in local:
                        tensor = onnx.TensorProto()
                        tensor.CopyFrom(outer[name])
                        branch.initializer.append(tensor)
                        local.add(name)
                        copied += 1
    return copied


def drop_unused_initializers(model):
    """Remove weights no node reads any more, such as the float output layer replaced by INT8."""
    graph = model.graph
    used = {o.name for o in graph.output}
    stack = [(graph, set())]
    while stack:
        g, shadowed = stack.pop()
        # A branch's own initializer hides the main graph's tensor of the same name.
        hidden = shadowed | ({t.name for t in g.initializer} if g is not graph else set())
        for n in g.node:
            used.update(i for i in n.input if i not in hidden)
            stack.extend((a.g, hidden) for a in n.attribute if a.type == onnx.AttributeProto.GRAPH)
    kept = [t for t in graph.initializer if t.name in used]
    dropped = len(graph.initializer) - len(kept)
    del graph.initializer[:]
    graph.initializer.extend(kept)
    return dropped


def beam_outputs(model):
    """Add next_token and the top-4 log-probabilities of the last position, as Nllb.kt reads them."""
    g = model.graph
    if not any(o.name == "logits" for o in g.output):
        raise SystemExit("The merged decoder has no logits output.")
    g.initializer.extend([
        numpy_helper.from_array(np.array(-1, dtype=np.int64), "nikita_last_index"),
        numpy_helper.from_array(np.array([BEAM_K], dtype=np.int64), "beam_k"),
    ])
    g.node.extend([
        helper.make_node("Gather", ["logits", "nikita_last_index"], ["nikita_last_logits"], axis=1),
        helper.make_node("ArgMax", ["nikita_last_logits"], ["next_token"], axis=-1, keepdims=0),
        helper.make_node("LogSoftmax", ["nikita_last_logits"], ["beam_log_probs"], axis=-1),
        helper.make_node("TopK", ["beam_log_probs", "beam_k"], ["beam_logprobs", "beam_tokens"], axis=-1),
    ])
    kept = [o for o in g.output if o.name != "logits"]
    del g.output[:]
    g.output.extend(kept)
    g.output.extend([
        helper.make_tensor_value_info("next_token", TensorProto.INT64, ["batch_size"]),
        helper.make_tensor_value_info("beam_logprobs", TensorProto.FLOAT, ["batch_size", BEAM_K]),
        helper.make_tensor_value_info("beam_tokens", TensorProto.INT64, ["batch_size", BEAM_K]),
    ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bits", type=int, choices=(8, 4), default=8)
    parser.add_argument("--fix-decoder", action="store_true",
                        help="only rewrite an already built decoder.onnx (EXPORT) into OUT with branch-local 4-bit weights")
    parser.add_argument("export")
    parser.add_argument("out")
    args = parser.parse_args()
    export, out = Path(args.export), Path(args.out)
    if args.fix_decoder:
        model = onnx.load(str(export))
        print(f"Copied {local_nbits_weights(model)} 4-bit weight(s) into the decoder branches", flush=True)
        print(f"Dropped {drop_unused_initializers(model)} unused weight(s)", flush=True)
        onnx.checker.check_model(model, full_check=False)
        onnx.save(model, str(out))
        print(out, out.stat().st_size, flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    work = out.parent / (out.name + "-work")
    work.mkdir(exist_ok=True)

    if args.bits == 4:
        print("INT4: quantizing the encoder", flush=True)
        quantize4(export / "encoder_model.onnx", out / "encoder.onnx", work)
        print("INT4: quantizing the decoders", flush=True)
        from optimum.onnx import merge_decoders
        quantize4(export / "decoder_model.onnx", work / "decoder-first.onnx", work)
        quantize4(export / "decoder_with_past_model.onnx", work / "decoder-past.onnx", work)
        print("Merging the INT4 decoders", flush=True)
        merge_decoders(str(work / "decoder-first.onnx"), str(work / "decoder-past.onnx"),
                       save_path=str(work / "decoder-int8.onnx"), strict=False)
        finish(export, out, work)
        return

    print("Quantizing the encoder", flush=True)
    quantize(export / "encoder_model.onnx", out / "encoder.onnx")

    merged = export / "decoder_model_merged.onnx"
    if merged.is_file():
        print("Quantizing the merged decoder", flush=True)
        quantize(merged, work / "decoder-int8.onnx")
    else:
        # The 1.3B decoders exceed protobuf's 2 GB limit together, so Optimum cannot merge them
        # (export with --no-post-process). Quantize each one first, then merge the INT8 graphs.
        from optimum.onnx import merge_decoders
        print("Quantizing the decoders", flush=True)
        quantize(export / "decoder_model.onnx", work / "decoder-first-int8.onnx")
        quantize(export / "decoder_with_past_model.onnx", work / "decoder-past-int8.onnx")
        print("Merging the INT8 decoders", flush=True)
        merge_decoders(str(work / "decoder-first-int8.onnx"), str(work / "decoder-past-int8.onnx"),
                       save_path=str(work / "decoder-int8.onnx"), strict=False)
    finish(export, out, work)


def finish(export: Path, out: Path, work: Path):
    """INT8 output layer and beam outputs on the merged decoder, then the tokenizer and config."""
    model = onnx.load(str(work / "decoder-int8.onnx"))
    changed = int8_output_layer(model)
    print(f"INT8 output layer in {changed} graph(s)", flush=True)
    print(f"Copied {local_nbits_weights(model)} 4-bit weight(s) into the decoder branches", flush=True)
    print(f"Dropped {drop_unused_initializers(model)} unused weight(s)", flush=True)
    beam_outputs(model)
    onnx.checker.check_model(model, full_check=False)
    onnx.save(model, str(out / "decoder.onnx"))
    shutil.rmtree(work)

    # Same tokenizer and language tokens as the built-in 600M model (or pruned app_config.json if present).
    shutil.copy(export / "sentencepiece.bpe.model", out / "sentencepiece.bpe.model")
    app_cfg = export / "app_config.json"
    cfg = json.loads(app_cfg.read_text(encoding="utf-8")) if app_cfg.is_file() else CONFIG
    (out / "config.json").write_text(json.dumps(cfg))
    for name in sorted(p.name for p in out.iterdir()):
        print(name, (out / name).stat().st_size, flush=True)


if __name__ == "__main__":
    main()
