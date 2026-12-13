"""Headless checks of the Streamlit apps (skipped when models or audio are missing)."""
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

HAS_MODELS = (ROOT / "results/models/models.json").exists()
HAS_EXAMPLES = any((ROOT / "app/examples").glob("*.wav"))


@pytest.mark.skipif(not (HAS_MODELS and HAS_EXAMPLES), reason="trained models or examples missing")
def test_demo_runs_on_example_and_compares_models():
    app = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=120)
    app.run()
    app.radio[0].set_value("Use an example").run()
    example_box = next(b for b in app.selectbox if b.label == "Example")
    target = next(o for o in example_box.options if "constructed sequence" in o)
    example_box.select(target).run()
    assert not app.exception
    assert any("Overall prediction" in s.value for s in app.subheader)
    assert len(app.dataframe) >= 1
    app.multiselect[0].set_value(["english4_cnn"]).run()
    assert not app.exception
    assert any("agreement" in m.value for m in app.markdown)


@pytest.mark.skipif(not any((ROOT / "data/processed/azerbaijani/annotation_batches").glob("*.csv")),
                    reason="no annotation batches")
def test_annotation_app_starts_and_asks_for_annotator():
    app = AppTest.from_file(str(ROOT / "app/annotate_app.py"), default_timeout=60)
    app.run()
    assert not app.exception
    assert any("annotator ID" in i.value for i in app.info)
