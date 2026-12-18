"""Compress the fine-tuned transformer for deployment: a new servable version models/transformer/v<N>.

    python src/compress.py                     # from models/checkpoints/transformer, int8 except 12 layers
    python src/compress.py --quantize all      # everything in int8 (smaller, but below the success criterion)

Production constraint: the free hosting has 512 MB of RAM, the PyTorch model alone needs ~860 MB.
So the model is exported to ONNX (run by onnxruntime, no PyTorch) and its weights are quantized to int8,
except (by default) the second linear layer of each feed-forward block: quantizing those too costs ~3 points of
precision@1 (68 % on test, below the 70 % criterion). Variants were compared on validation only.
The threshold is re-tuned on validation; the test set only measures the result, next to the original.
"""
import argparse
import inspect
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from tokenizers import Tokenizer

from checks import PROBES, require
from models import CHECKPOINTS_DIR, MODELS_DIR, OnnxTagModel, next_version_dir
from tagging import evaluate, load_posts, split, tune_threshold
from train import DATA_PATH, N_TAGS
from transformer import TransformerTagModel


def export_onnx(model: TransformerTagModel, path: Path) -> None:
    """The PyTorch model as an ONNX graph (float32), batch size and sequence length left free."""
    encoded = model.tokenizer(["How to merge two dictionaries in Python?"], return_tensors="pt")
    # in the order of forward(): the exporter names the inputs by position, and BERT's tokenizer uses another order
    sample = {name: encoded[name] for name in inspect.signature(model.model.forward).parameters if name in encoded}
    dynamic = {**{name: {0: "batch", 1: "sequence"} for name in sample}, "logits": {0: "batch"}}
    torch.onnx.export(model.model.cpu().eval(), (sample,), str(path),
                      input_names=list(sample), output_names=["logits"],
                      dynamic_axes=dynamic, opset_version=17, dynamo=False)


def sensitive_layers(path: Path, n_layers: int) -> list[str]:
    """The second linear layer of each feed-forward block: large activations, too much rounding error in int8."""
    names = [node.name for node in onnx.load(str(path)).graph.node
             if node.op_type == "MatMul" and "output/dense" in node.name and "attention" not in node.name]
    if len(names) != n_layers:
        raise RuntimeError(f"Expected {n_layers} feed-forward output layers in the ONNX graph, found {len(names)}")
    return names


def check_export(original: TransformerTagModel, path: Path, tokenizer: Tokenizer) -> None:
    """Before quantization, the ONNX graph must give the same scores as PyTorch."""
    # read into memory: an open session would lock the file on Windows
    session = ort.InferenceSession(path.read_bytes(), providers=["CPUExecutionProvider"])
    exported = OnnxTagModel(session, tokenizer, original.tags, original.threshold)
    gap = float(np.abs(exported.scores(PROBES) - original.scores(PROBES)).max())
    require(gap < 1e-3, f"the ONNX export differs from the PyTorch model (scores up to {gap:.3f} apart)")


def convert(original: TransformerTagModel, out: Path, quantize: str = "partial") -> None:
    """Write model.onnx (+ model.onnx.data) and tokenizer.json, all that the API needs, in `out`."""
    # Tokenizer without transformers: padding and truncation are saved inside tokenizer.json
    tokenizer = Tokenizer.from_str(original.tokenizer.backend_tokenizer.to_str())
    tokenizer.enable_truncation(TransformerTagModel.MAX_LENGTH)
    tokenizer.enable_padding(pad_id=original.tokenizer.pad_token_id, pad_token=original.tokenizer.pad_token)
    tokenizer.save(str(out / "tokenizer.json"))

    with tempfile.TemporaryDirectory() as tmp:
        full = Path(tmp) / "model.onnx"
        export_onnx(original, full)
        check_export(original, full, tokenizer)
        quantized = Path(tmp) / "model.int8.onnx"
        if quantize == "partial":
            excluded = sensitive_layers(full, original.model.config.num_hidden_layers)
            quantize_dynamic(full, quantized, weight_type=QuantType.QInt8,
                             op_types_to_quantize=["MatMul"], nodes_to_exclude=excluded)
        else:
            quantize_dynamic(full, quantized, weight_type=QuantType.QInt8)
        # Weights in a separate file (model.onnx.data): onnxruntime then loads them without an extra copy,
        # which halves the RAM peak at startup (~420 -> ~240 MB). Same weights, same predictions.
        onnx.save_model(onnx.load(str(quantized)), str(out / "model.onnx"), save_as_external_data=True,
                        all_tensors_to_one_file=True, location="model.onnx.data", size_threshold=1024)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=CHECKPOINTS_DIR / "transformer")
    parser.add_argument("--quantize", choices=["partial", "all"], default="partial")
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    args = parser.parse_args()

    titles, Y, tags = load_posts(args.data, N_TAGS)
    _, (X_val, Y_val), (X_test, Y_test) = split(titles, Y)
    X_val, X_test = [str(t) for t in X_val], [str(t) for t in X_test]

    original = TransformerTagModel.load(args.source, device="cpu")
    out = next_version_dir("transformer", args.models_dir)
    out.mkdir(parents=True)
    convert(original, out, args.quantize)

    how = ("int8 sauf les 12 couches sensibles" if args.quantize == "partial" else "tout en int8")
    compressed = OnnxTagModel(*OnnxTagModel.open_files(out), original.tags, threshold=0.5,
                              description=f"MPNet fine-tuné, compressé ONNX ({how}), sans PyTorch")
    val_scores = compressed.scores(X_val)
    compressed.threshold = round(float(tune_threshold(Y_val, val_scores)), 4)
    val = evaluate(Y_val, val_scores, compressed.threshold)
    test = evaluate(Y_test, compressed.scores(X_test), compressed.threshold)
    compressed.metrics = {"val_precision@1": round(float(val["precision@1"]), 4),
                          **{f"test_{k}": round(float(v), 4) for k, v in test.items()}}
    compressed._write_meta(out)

    size = lambda p: p.stat().st_size / 2**20
    print(f"original  : {size(args.source / 'model.safetensors'):.0f} MB | test {original.metrics}")
    print(f"compressed: {size(out / 'model.onnx.data'):.0f} MB | test {compressed.metrics} -> {out}")


if __name__ == "__main__":
    main()
