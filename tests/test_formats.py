"""A model of any format becomes a version that the unchanged API serves."""
import json
import pickle
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import TAGS, TITLES
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from api import create_app
from models import ModelRegistry, OnnxTagModel, load_model
from quality import align

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import upload_models  # noqa: E402
from import_model import import_model  # noqa: E402

X = [t for tag in TAGS for t in TITLES[tag]]
Y = np.array([[int(tag == col) for col in TAGS] for tag in TAGS for _ in TITLES[tag]])
KEYWORD_ADAPTER = """
import json

def load(directory):
    words = json.loads((directory / "weights" / "words.myformat").read_text())
    return lambda titles: [[0.9 if w in t.lower() else 0.1 for w in words] for t in titles]
"""


def served_prediction(models_dir, name, tmp_path):
    with TestClient(create_app(ModelRegistry(models_dir), feedback_path=tmp_path / "f.jsonl")) as client:
        r = client.post("/v1/predict", params={"model": name}, json={"title": "sql join two tables"})
        assert r.status_code == 200, r.text
        return r.json()


@pytest.mark.parametrize("classifier", [RandomForestClassifier(n_estimators=20, random_state=0),
                                        OneVsRestClassifier(LinearSVC())], ids=["forest", "svm"])
def test_any_scikit_learn_classifier(classifier, tmp_path):
    source = tmp_path / "export.pkl"
    source.write_bytes(pickle.dumps(make_pipeline(TfidfVectorizer(), classifier).fit(X, Y)))
    out = import_model(source, "other", tmp_path / "models", TAGS, label="Autre modèle")
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert len(json.loads((out / "cutoffs.json").read_text())["rows"]) == 99
    assert meta["label"] == "Autre modèle" and "val_precision@1" in meta["metrics"]
    assert served_prediction(tmp_path / "models", "other", tmp_path)["tags"][0] == "sql"


def test_unknown_format_with_an_adapter(tmp_path):
    source = tmp_path / "source"
    (source / "weights").mkdir(parents=True)
    (source / "weights" / "words.myformat").write_text(json.dumps(TAGS))
    (source / "model.py").write_text(KEYWORD_ADAPTER)
    import_model(source, "keywords", tmp_path / "models", TAGS)
    assert served_prediction(tmp_path / "models", "keywords", tmp_path)["tags"] == ["sql"]


def test_unknown_format_without_adapter_is_refused_and_leaves_nothing(tmp_path):
    source = tmp_path / "model.xyz"
    source.write_bytes(b"?")
    with pytest.raises(ValueError, match="Unknown format"):
        import_model(source, "other", tmp_path / "models", TAGS)
    assert not list((tmp_path / "models").iterdir())


def test_adapter_needing_a_missing_library_is_rejected_with_the_reason(tmp_path, tiny_model):
    tiny_model.save(tmp_path / "tfidf" / "v1")
    bad = tmp_path / "other" / "v1"
    bad.mkdir(parents=True)
    (bad / "model.py").write_text("import a_library_we_do_not_have\n")
    tiny_model._write_meta(bad)
    registry = ModelRegistry(tmp_path)
    registry.load_production()
    assert list(registry.production) == ["tfidf"]
    assert "a_library_we_do_not_have" in registry.status()["rejected"]["other/v1"]


def test_a_model_needing_pytorch_online_is_not_published(tmp_path, tiny_model, monkeypatch, capsys):
    bad = tmp_path / "other" / "v1"
    bad.mkdir(parents=True)
    (bad / "model.py").write_text("import spacy\n")
    tiny_model._write_meta(bad)
    monkeypatch.setattr(sys, "meta_path", [upload_models.LikeOnline(), *sys.meta_path])
    assert upload_models.test_versions([bad]) is False
    assert "convert the model to ONNX" in capsys.readouterr().out


def test_onnx_model_that_reads_the_titles():
    """Export of a whole pipeline: text in, predicted classes and probabilities out."""
    class Session:
        def get_inputs(self):
            return [SimpleNamespace(name="text", shape=[None, 1])]

        def run(self, outputs, feeds):
            assert feeds["text"].shape == (2, 1)
            return [np.ones((2, 3), dtype=np.int64), np.full((2, 3), 0.25, dtype=np.float32)]

    assert (OnnxTagModel(Session(), None, TAGS, 0.5).scores(["a", "b"]) == 0.25).all()


def test_tags_in_another_order_are_aligned():
    truth = np.array([[1, 0], [0, 1]])
    assert align(truth, ["a", "b"], ["b", "new", "a"]).tolist() == [[0, 0, 1], [1, 0, 0]]


def test_memory_budget_holds_across_models(tmp_path, tiny_model):
    """Several models in production: the ones not in use leave the memory, and come back on demand."""
    for name in ("a", "b"):
        tiny_model.save(tmp_path / name / "v1")
    size = sum(f.stat().st_size for f in (tmp_path / "a" / "v1").iterdir()) / 2**20
    registry = ModelRegistry(tmp_path, max_mb=1.5 * size)
    registry.load_production()
    for name in ("a", "b", "a"):
        registry.get(name)
        assert [n for n, info in registry.describe().items() if info["versions"]["v1"]["loaded"]] == [name]
    too_small = ModelRegistry(tmp_path, max_mb=size / 2)
    too_small.load_production()
    assert too_small.production == {} and "MB" in too_small.status()["rejected"]["a/v1"]


def test_pytorch_bert_is_converted(tmp_path):
    """A real (tiny, untrained) Hugging Face BERT: converted to ONNX, then served without PyTorch."""
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    vocab = {w: i for i, w in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "sql", "join", "python", "file"])}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.post_processor = processors.BertProcessing(("[SEP]", 3), ("[CLS]", 2))
    source = tmp_path / "bert"
    transformers.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="[PAD]", unk_token="[UNK]",
        model_input_names=["input_ids", "token_type_ids", "attention_mask"]).save_pretrained(source)
    config = transformers.BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                                     intermediate_size=64, initializer_range=0.5, id2label=dict(enumerate(TAGS)),
                                     label2id={t: i for i, t in enumerate(TAGS)})
    pytest.importorskip("torch").manual_seed(0)
    transformers.BertForSequenceClassification(config).save_pretrained(source)

    out = import_model(source, "bert", tmp_path / "models")
    assert load_model(out).tags == TAGS  # read from the model itself
    code = ("import sys; from pathlib import Path; from models import load_model\n"
            "assert load_model(Path(sys.argv[1])).predict(['sql join'])[0]['tags']\n"
            "assert not {'torch', 'transformers'} & set(sys.modules)")
    result = subprocess.run([sys.executable, "-c", code, str(out)], cwd=ROOT / "src", capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-800:]
