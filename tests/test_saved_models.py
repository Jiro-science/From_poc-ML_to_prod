"""Technical tests of the real saved versions (models/<name>/v<N>/): each one found on disk is tested, so a new
version is covered without changing this file. Skipped when there is no model."""
import pytest

from checks import smoke_test
from models import MODELS_DIR, SUCCESS_CRITERION, ModelRegistry, OnnxTagModel, load_model
from quality import quality_test
from tagging import load_posts, split

DATA = MODELS_DIR.parent / "data" / "stackoverflow_posts.csv"
VERSIONS = sorted(p.parent for p in MODELS_DIR.glob("*/v*/meta.json"))
pytestmark = pytest.mark.skipif(not VERSIONS, reason="run src/train.py (and src/compress.py) first")


@pytest.fixture(scope="module")
def held_out():
    titles, Y, tags = load_posts(DATA, 50)
    _, validation, test = split(titles, Y)
    return validation, test, tags


@pytest.mark.parametrize("directory", VERSIONS, ids=lambda p: f"{p.parent.name}-{p.name}")
def test_inference_and_accuracy(directory, held_out):
    model = load_model(directory)
    smoke_test(model)
    print(directory, quality_test(model, *held_out))


def test_default_model_is_light_and_meets_the_success_criterion():
    registry = ModelRegistry()
    production = registry.get(registry.default)
    assert isinstance(production, OnnxTagModel)  # no PyTorch online
    assert production.metrics["test_precision@1"] >= SUCCESS_CRITERION
    assert production.predict(["How to merge two dictionaries in Python?"])[0]["tags"][0] == "python"
