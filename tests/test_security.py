import io

import pandas as pd
import pytest

from automl.csv_export import safe_csv_bytes
from automl.models.registry import list_model_versions, load_model_version
from automl.exceptions import DataValidationError


def test_csv_export_escapes_formula_cells_without_changing_source():
    source = pd.DataFrame({"text": ["=1+1", "  @SUM(1)", "\t-HYPERLINK(x)", "ordinary"], "number": [1, 2, 3, 4]})
    exported = pd.read_csv(io.BytesIO(safe_csv_bytes(source)))
    assert exported["text"].tolist()[:3] == ["'=1+1", "'  @SUM(1)", "'\t-HYPERLINK(x)"]
    assert exported["number"].tolist() == [1, 2, 3, 4]
    assert source.loc[0, "text"] == "=1+1"


def test_registry_rejects_traversal_and_ignores_symlink(tmp_path):
    root = tmp_path / "registry"
    root.mkdir()
    with pytest.raises(DataValidationError):
        load_model_version(root, "..")
    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        (root / "linked").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Symlink creation unavailable")
    assert list_model_versions(root) == []
