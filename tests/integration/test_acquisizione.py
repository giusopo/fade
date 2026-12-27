"""Caso di integrazione dell'acquisizione: IT-01 (S5 → S6, con S10).

Ripete la sequenza di chiamate di main.py (L28-L36) su mini.csv della copia
isolata, dove dataset_config.json ha la voce «mini.csv» che esclude id.
"""


def test_it01_acquisizione_mini_csv(importa, copia_isolata):
    """IT-01: load_dataset → DataPreprocessor.clean_data_only con la voce «mini.csv»."""
    load_dataset = importa("data.loader").load_dataset
    DataPreprocessor = importa("data.preprocessor").DataPreprocessor
    nome_file = "mini.csv"

    df_raw = load_dataset(str(copia_isolata / "data" / nome_file))
    df_pulito, info = DataPreprocessor().clean_data_only(df_raw, dataset_name=nome_file)

    # mini.csv: 60 righe complete più 4 righe con un mancante ciascuna.
    assert df_raw.shape == (64, 6)
    assert df_pulito.shape == (60, 5)
    assert "id" not in df_pulito.columns
    assert list(df_pulito.columns) == ["age", "grade", "color", "job", "y"]
    assert info["features_ignored"] == 1
