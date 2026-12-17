"""Casi di unità di S5 load_dataset (src/data/loader.py): UT-01…UT-03.

Rami di riferimento (documento interno §3.1): R01 L14 vero, R02 L14 falso con
lettura riuscita, R03 except di L21.
"""

import pandas as pd
import pytest


@pytest.fixture
def load_dataset(importa):
    return importa("data.loader").load_dataset


@pytest.mark.whitebox
def test_ut01_load_dataset_percorso_inesistente(load_dataset, tmp_path):
    """UT-01, R01: il percorso non esiste."""
    percorso = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError, match="does not exist"):
        load_dataset(str(percorso))


@pytest.mark.whitebox
def test_ut02_load_dataset_file_vuoto(load_dataset, tmp_path):
    """UT-02, R03: pd.read_csv fallisce su un file di 0 byte."""
    percorso = tmp_path / "empty.csv"
    percorso.write_bytes(b"")

    with pytest.raises(ValueError, match="Error while loading the CSV file"):
        load_dataset(str(percorso))


@pytest.mark.whitebox
def test_ut03_load_dataset_csv_valido(load_dataset, tmp_path):
    """UT-03, R02: CSV valido 3 × 2."""
    percorso = tmp_path / "valido.csv"
    percorso.write_text("a,b\n1,x\n2,y\n3,z\n", encoding="utf-8")

    df = load_dataset(str(percorso))

    assert isinstance(df, pd.DataFrame)
    assert df.shape == (3, 2)
    assert list(df.columns) == ["a", "b"]
