"""Turn a trained model, whatever its format, into a servable version models/<name>/v<N>.

    python scripts/import_model.py path/to/model --name my-model --label "My model"

- .joblib, .pkl, .pickle (scikit-learn interface): copied
- .onnx (+ tokenizer.json next to it if the model reads token ids): copied
- folder of a Hugging Face PyTorch classifier (config.json + weights): converted to ONNX int8
- folder with a model.py adapter and files of any format: copied (see CustomTagModel in src/models.py)

TensorFlow/Keras, XGBoost, LightGBM...: export to ONNX first (tf2onnx, onnxmltools), or write a model.py.
The cut-off is tuned on validation, the metrics are measured, and the inference test must pass. Then publish with
scripts/upload_models.py: neither the API nor the interface changes.
"""
import argparse
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from checks import smoke_test  # noqa: E402
from models import MODELS_DIR, TfidfTagModel, find_file, load_model, next_version_dir  # noqa: E402
from quality import align, write_measures  # noqa: E402
from tagging import evaluate, load_posts, split, tune_threshold  # noqa: E402

PICKLES = {pattern.removeprefix("*") for pattern in TfidfTagModel.FILES}


def copy_files(source: Path, out: Path) -> list[str] | None:
    """Put the servable files in `out`; return the tags if the model itself knows them."""
    if source.is_dir() and (source / "model.py").exists():
        shutil.copytree(source, out, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "meta.json"))
        return None
    if source.is_dir() and (source / "config.json").exists() and find_file(source, "*.safetensors", "*.bin"):
        from compress import convert
        from transformer import TransformerTagModel

        original = TransformerTagModel.load(source, device="cpu")
        try:
            convert(original, out)
        except RuntimeError as e:  # sensitive_layers: not the layer names of MPNet/BERT
            print(f"{e}: every layer is quantized instead")
            convert(original, out, quantize="all")
        return None if re.fullmatch(r"LABEL_\d+", original.tags[0]) else original.tags

    file = find_file(source, "*.onnx", *TfidfTagModel.FILES) if source.is_dir() else source
    if file is not None and file.suffix in PICKLES:
        shutil.copy(file, out / f"model{file.suffix}")
    elif file is not None and file.suffix == ".onnx":
        shutil.copy(file, out / "model.onnx")
        for extra in [*file.parent.glob(f"{file.name}*data"), file.parent / "tokenizer.json"]:
            if extra.exists():  # external weights keep their name: the .onnx file refers to it
                shutil.copy(extra, out)
    else:
        raise ValueError(f"Unknown format: {source}. Export the model to ONNX, or put it in a folder with a "
                         "model.py adapter")
    return None


def read_tags(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    return json.loads(text) if path.suffix == ".json" else [t.strip() for t in text.splitlines() if t.strip()]


def import_model(source: Path, name: str, models_dir: Path = MODELS_DIR, tags: list[str] | None = None,
                 description: str = "", **extra) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][\w-]*", name) or name == "checkpoints":
        raise ValueError(f"Invalid model name '{name}': letters, digits, - and _ only")
    if not source.exists():
        raise ValueError(f"{source} does not exist")
    titles, Y, dataset_tags = load_posts(ROOT / "data" / "stackoverflow_posts.csv", 50)
    _, (X_val, Y_val), (X_test, Y_test) = split(titles, Y)
    X_val, X_test = [str(t) for t in X_val], [str(t) for t in X_test]

    out = next_version_dir(name, models_dir)
    out.mkdir(parents=True)
    try:
        found = copy_files(source, out)
        meta = {"model": name, "description": description or f"Importé de {source.name}", "threshold": 0.5,
                "tags": tags or found or dataset_tags, **{k: v for k, v in extra.items() if v}}
        (out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        model = load_model(out)
        model.name = name
        smoke_test(model)
        Y_val, Y_test = (align(y, dataset_tags, model.tags) for y in (Y_val, Y_test))
        val_scores = model.scores(X_val)
        model.threshold = round(tune_threshold(Y_val, val_scores), 4)
        val = evaluate(Y_val, val_scores, model.threshold)
        test = evaluate(Y_test, model.scores(X_test), model.threshold)
        model.metrics = {"val_precision@1": round(float(val["precision@1"]), 4),
                         **{f"test_{k}": round(float(v), 4) for k, v in test.items()}}
        model._write_meta(out)
        write_measures(out, model, (X_val, Y_val), model.tags)
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)  # the folder created above: no half-imported version
        if not any(out.parent.iterdir()):
            out.parent.rmdir()
        raise
    print(f"{name} {out.name}: cut-off {model.threshold}, {model.metrics} -> {out}")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("--name", required=True, help="model name; an existing one gets a new version")
    parser.add_argument("--label", help="name shown in the interface")
    parser.add_argument("--summary", help="one sentence shown in the interface")
    parser.add_argument("--description", default="")
    parser.add_argument("--tags", type=Path, help="the model's tags in output order, .json or .txt (default: those "
                                                  "of the model, else the 50 tags of load_posts)")
    parser.add_argument("--activation", choices=["sigmoid", "softmax", "none"], help="ONNX outputs -> scores")
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    args = parser.parse_args()
    try:
        import_model(args.source, args.name, args.models_dir, read_tags(args.tags) if args.tags else None,
                     args.description, label=args.label, summary=args.summary, activation=args.activation)
    except Exception as e:
        sys.exit(f"Not imported. {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
