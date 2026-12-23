from __future__ import annotations

import io

import pandas as pd
import pytest

from app import MAX_UPLOAD_BYTES, dataset_summary, demo_dataset, read_uploaded_csv, session_registry_path


class FakeUpload:
    def __init__(self, content: bytes):
        self.content = content

    def getvalue(self):
        return self.content


def test_demo_dataset_is_reproducible_and_summary_is_accurate():
    first, second = demo_dataset(), demo_dataset()
    pd.testing.assert_frame_equal(first, second)
    summary = dataset_summary(first)
    assert len(first) == 200
    assert summary.loc[summary.column == "target", "missing"].item() == 0


def test_upload_reader_parses_csv_and_rejects_large_or_invalid_files():
    frame = read_uploaded_csv(FakeUpload(b"x,target\n1,a\n2,b\n"))
    assert frame.shape == (2, 2)
    with pytest.raises(ValueError, match="10 MB"):
        read_uploaded_csv(FakeUpload(b"x" * (MAX_UPLOAD_BYTES + 1)))
    with pytest.raises(ValueError, match="Could not read CSV"):
        read_uploaded_csv(FakeUpload(b"\xff\xfe"))


def test_registry_paths_are_session_isolated():
    assert session_registry_path("first") != session_registry_path("second")
    assert session_registry_path("first").is_absolute()


def test_navigation_buttons_switch_sections_across_reruns():
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run(timeout=30)
    for section, label in (
        ("Dataset & training", "Dataset & Training"),
        ("Registry & predictions", "Registry & Predictions"),
        ("Monitoring & retraining", "Monitoring & Retraining"),
        ("Overview", "Overview"),
    ):
        next(widget for widget in app.button if widget.label == label).click().run(timeout=30)
        assert not app.exception
        assert app.session_state["section"] == section


def test_overview_get_started_opens_training_section():
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run(timeout=30)
    next(widget for widget in app.button if widget.label.startswith("Get Started")).click().run(timeout=30)
    assert not app.exception
    assert app.session_state["section"] == "Dataset & training"
    assert any(widget.label == "Labeled dataset" for widget in app.radio)
