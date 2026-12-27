"""Caso UT-49 di S8 file_utils."""

import pytest


@pytest.mark.whitebox
def test_ut49_crea_cartella_feature_anche_se_esiste(importa, tmp_path):
    create = importa("utils.file_utils").create_feature_directory_structure
    attesa = tmp_path / "feature_age_20260101_000000"
    assert create(tmp_path, "age", "20260101_000000") == str(attesa)
    assert attesa.is_dir()
    assert create(tmp_path, "age", "20260101_000000") == str(attesa)
