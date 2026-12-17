"""Casi di unità di S9 aggregate_results (src/statistical_analysis/run_analysis_rq1.py): UT-50.

Rami di riferimento (documento interno §3.1): R33 e R34. RESULTS_DIR punta a
una cartella temporanea, così il caso non tocca results/ della copia isolata.
"""

import pandas as pd
import pytest


@pytest.fixture
def run_analysis_rq1(importa):
    return importa("statistical_analysis.run_analysis_rq1")


@pytest.mark.whitebox
def test_ut50_aggregate_results(run_analysis_rq1, tmp_path, monkeypatch):
    """UT-50, R33, R34: RESULTS_DIR vuota; poi results_x_1.csv (1 riga),
    results_y_1.csv (2 righe) e un results.csv già presente, che non entra
    nell'aggregato e viene riscritto."""
    monkeypatch.setattr(run_analysis_rq1, "RESULTS_DIR", tmp_path)

    senza_file = run_analysis_rq1.aggregate_results()

    pd.DataFrame({"v": [1]}).to_csv(tmp_path / "results_x_1.csv", index=False)
    pd.DataFrame({"v": [2, 3]}).to_csv(tmp_path / "results_y_1.csv", index=False)
    pd.DataFrame({"v": [99]}).to_csv(tmp_path / "results.csv", index=False)

    aggregati = run_analysis_rq1.aggregate_results()

    assert senza_file is None
    assert len(aggregati) == 3
    assert sorted(aggregati["v"]) == [1, 2, 3]  # la riga di results.csv non entra
    assert pd.read_csv(tmp_path / "results.csv").equals(aggregati)
