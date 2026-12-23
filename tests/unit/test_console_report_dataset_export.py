"""Casi dei moduli usati dalla pipeline per la console e per i dataset mutati
(src/utils/console_report.py e src/utils/dataset_export.py, CR-01): UT-66, UT-67."""

import pandas as pd
import pytest


@pytest.mark.blackbox
def test_ut66_soglie_delle_variazioni_stampate(importa, capsys):
    """UT-66: come nella baseline, si stampano solo le variazioni oltre 0,01 e
    si segnalano quelle oltre 0,1; un sintomo mai calcolabile non si stampa."""
    pre = {"nulla": 1.0, "piccola": 1.0, "media": 1.0, "grande": 1.0, "assente": None}
    post = {"nulla": 1.0, "piccola": 1.005, "media": 1.05, "grande": 0.5, "assente": None}

    importa("utils.console_report").print_symptom_changes("eta", pre, post)

    assert capsys.readouterr().out.splitlines() == [
        "    Impact on sensitive feature 'eta':",
        "      - media: 1.000 -> 1.050 (Δ+0.050)",
        "      - grande: 1.000 -> 0.500 (Δ-0.500)",
        "        ⚠️  SIGNIFICANT CHANGE detected!",
    ]


@pytest.mark.blackbox
def test_ut67_export_dei_dataset_mutati_nella_cartella_indicata(importa, tmp_path):
    """UT-67: un CSV per dataset mutato, in una cartella per feature, dentro la
    cartella ricevuta come argomento."""
    dati = {("eta", "scale_values"): [1, 2], ("eta", "add_noise"): [3, 4], ("colore", "add_noise"): [5, 6]}
    mutati = [{"column": colonna, "mutation": operatore, "data": pd.DataFrame({colonna: valori})}
              for (colonna, operatore), valori in dati.items()]

    importa("utils.dataset_export").export_transformed_datasets(mutati, "d.csv", str(tmp_path))

    assert len([c for c in tmp_path.iterdir() if c.is_dir()]) == 2
    for (colonna, operatore), valori in dati.items():
        [file] = tmp_path.glob(f"feature_{colonna}_*/transformed_d_{colonna}_{operatore}.csv")
        assert pd.read_csv(file)[colonna].tolist() == valori
    assert len(list(tmp_path.rglob("*.csv"))) == 3
