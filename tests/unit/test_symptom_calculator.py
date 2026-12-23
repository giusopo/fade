"""Casi di unità dei sintomi e di S3 SymptomCalculator (src/analysis/): UT-17…UT-35 e UT-65.

Da CR-01 ogni sintomo è una classe, che SymptomCalculator ottiene dal registry;
gli oracoli sono quelli della baseline.

White-box: UT-21, UT-22, UT-25, rami da R20 a R24.
Black-box: UT-17…UT-20, UT-23, UT-24, UT-26…UT-35,
classi e valori limite di RE §6.1 e §6.2.
"""

import math
import random

import numpy as np
import pandas as pd
import pytest
from scipy.stats import kendalltau, kurtosis, skew
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

# I 13 sintomi nell'ordine in cui calculate_symptoms_for_feature li produce (RE §6.2).
SINTOMI = [
    "Gini Index",
    "Shannon Entropy",
    "Simpson Diversity",
    "Imbalance Ratio",
    "Kurtosis",
    "Skewness",
    "Mutual Information",
    "Kendall Tau",
    "Data Statistical Parity",
    "Unprivileged Positive Probability",
    "Privileged Positive Probability",
    "Unprivileged Group Unbalance",
    "Privileged Group Unbalance",
]
SINTOMI_DEI_GRUPPI = SINTOMI[8:]  # sintomi 9-13

# Lo stesso seme dell'harness di TP §3.3 (tests/run_seeded.py).
SEME = 67


@pytest.fixture
def symptom_calculator(importa):
    return importa("analysis.symptom_calculator")


@pytest.fixture
def calcola(importa):
    """Calcola su una serie un sintomo che non dipende dal target."""
    symptom = importa("analysis.symptom")

    def _calcola(nome, serie):
        sintomo, = symptom.symptom_registry.create([nome])
        contesto = symptom.SymptomContext(serie, target=None)
        assert sintomo.is_applicable(contesto)
        return sintomo.compute(contesto)
    return _calcola


def semina():
    """Seme fissato: random e numpy.random inizializzati prima della chiamata."""
    random.seed(SEME)
    np.random.seed(SEME)


def dati_ut23(invertiti=False):
    """x = 1…40; tasso di esiti positivi 0,2 per x <= 20 e 0,8 per x >= 21.

    Con invertiti=True i due tassi si scambiano.
    """
    x = list(range(1, 41))
    basso = [1 if v % 5 == 0 else 0 for v in x[:20]]  # 4 positivi su 20
    alto = [0 if v % 5 == 0 else 1 for v in x[20:]]  # 16 positivi su 20
    y = alto + basso if invertiti else basso + alto
    return pd.DataFrame({"x": x, "y": y})


# --- sintomi di diversità (RE §6.2, sintomi 1-4) -----------------------------

@pytest.mark.blackbox
def test_ut17_gini_serie_vuota_frequenze_uguali_e_diverse(calcola):
    """UT-17, CE35, CE04, CE05: serie vuota, frequenze [2, 2] e [1, 3]."""
    vuota = calcola("Gini Index", pd.Series([], dtype=object))
    uguali = calcola("Gini Index", pd.Series(["a", "a", "b", "b"]))
    diverse = calcola("Gini Index", pd.Series(["a", "b", "b", "b"]))

    assert vuota == 0.0
    assert uguali == pytest.approx(0.0)
    assert diverse == pytest.approx(0.25)


@pytest.mark.blackbox
def test_ut18_shannon_un_valore_e_due_equiprobabili(calcola):
    """UT-18, VL02, VL03: un solo valore e due valori equiprobabili."""
    un_valore = calcola("Shannon Entropy", pd.Series(["a", "a", "a"]))
    due_valori = calcola("Shannon Entropy", pd.Series(["a", "b"]))

    assert un_valore == 0.0
    assert due_valori == pytest.approx(math.log(2))


@pytest.mark.blackbox
def test_ut19_simpson_frequenze_uguali_e_un_valore(calcola):
    """UT-19, CE06, VL04: [a, a, b, b] e [a]."""
    frequenze_uguali = calcola("Simpson Diversity", pd.Series(["a", "a", "b", "b"]))
    un_valore = calcola("Simpson Diversity", pd.Series(["a"]))

    assert frequenze_uguali == pytest.approx(0.5)
    assert un_valore == pytest.approx(1.0)


@pytest.mark.blackbox
def test_ut20_imbalance_ratio_serie_vuota_e_frequenze_diverse(calcola):
    """UT-20, CE36, CE07: serie vuota e frequenze [1, 3]."""
    vuota = calcola("Imbalance Ratio", pd.Series([], dtype=object))
    diverse = calcola("Imbalance Ratio", pd.Series(["a", "b", "b", "b"]))

    assert vuota == 0.0
    assert diverse == pytest.approx(1 / 3)


# --- SymptomCalculator.__init__ ------------------------------------------------

@pytest.mark.whitebox
def test_ut21_init_controlli_e_copia_del_dataframe(symptom_calculator):
    """UT-21, R20, R21, R22: input non DataFrame, target assente, DataFrame
    modificato dopo la costruzione."""
    SymptomCalculator = symptom_calculator.SymptomCalculator

    with pytest.raises(TypeError):
        SymptomCalculator([[1, 0], [2, 1]], "y")

    with pytest.raises(ValueError):
        SymptomCalculator(pd.DataFrame({"x": [1, 2]}), "y")

    df = pd.DataFrame({"x": [1, 2], "y": [0, 1]})
    calcolatore = SymptomCalculator(df, "y")
    df.loc[0, "x"] = 99
    assert calcolatore.df["x"].tolist() == [1, 2]


# --- infer_group_conditions (RE §6.1) ------------------------------------------

@pytest.mark.whitebox
def test_ut22_infer_group_conditions_feature_assente(symptom_calculator):
    """UT-22, R23: la feature non è nel DataFrame."""
    calcolatore = symptom_calculator.SymptomCalculator(dati_ut23(), "y")

    with pytest.raises(ValueError):
        calcolatore.infer_group_conditions("assente")


@pytest.mark.blackbox
def test_ut23_infer_group_conditions_divisione_alla_mediana(symptom_calculator):
    """UT-23, CE08, CE09: attributo numerico con più di 20 valori distinti,
    diviso alla mediana; il gruppo con il tasso minore è il non privilegiato."""
    SymptomCalculator = symptom_calculator.SymptomCalculator

    gruppi = SymptomCalculator(dati_ut23(), "y").infer_group_conditions("x")
    invertiti = SymptomCalculator(dati_ut23(invertiti=True), "y").infer_group_conditions("x")

    assert gruppi == ("`x` <= 20.5", "`x` > 20.5")
    assert invertiti == ("`x` > 20.5", "`x` <= 20.5")


@pytest.mark.blackbox
def test_ut24_infer_group_conditions_tassi_uguali(symptom_calculator):
    """UT-24, VL06: come UT-23 con tassi 0,5 e 0,5."""
    x = list(range(1, 41))
    df = pd.DataFrame({"x": x, "y": [v % 2 for v in x]})  # tasso 0,5 in entrambi i gruppi

    non_privilegiato, _ = symptom_calculator.SymptomCalculator(df, "y").infer_group_conditions("x")

    assert non_privilegiato == "`x` > 20.5"


@pytest.mark.whitebox
def test_ut25_infer_group_conditions_gruppo_vuoto_alla_mediana(symptom_calculator):
    """UT-25, R24, VL07: x = 1…21 più 30 righe con x = 21 (21 valori distinti,
    mediana 21): il gruppo sopra la mediana è vuoto."""
    x = list(range(1, 22)) + [21] * 30
    df = pd.DataFrame({"x": x, "y": [i % 2 for i in range(len(x))]})

    gruppi = symptom_calculator.SymptomCalculator(df, "y").infer_group_conditions("x")

    assert gruppi == (None, None)


@pytest.mark.blackbox
def test_ut26_infer_group_conditions_categoriale_testuale_e_intera(symptom_calculator):
    """UT-26, CE10, CE11, VL08: categorie testuali, categorie intere e un
    attributo con 20 valori distinti, ancora trattato come categoriale."""
    SymptomCalculator = symptom_calculator.SymptomCalculator
    df = pd.DataFrame({
        "c": ["a", "a", "b", "b", "c", "c"],
        "g": [1, 1, 2, 2, 3, 3],
        "y": [0, 0, 1, 1, 0, 1],
    })
    calcolatore = SymptomCalculator(df, "y")
    x = list(range(1, 21))  # VL08: 20 valori distinti
    venti_valori = pd.DataFrame({"x": x, "y": [int(v >= 11) for v in x]})

    assert calcolatore.infer_group_conditions("c") == ("`c` == 'a'", "`c` == 'b'")
    assert calcolatore.infer_group_conditions("g") == ("`g` == 1", "`g` == 2")
    assert SymptomCalculator(venti_valori, "y").infer_group_conditions("x") == (
        "`x` == 1", "`x` == 11")


@pytest.mark.blackbox
def test_ut27_infer_group_conditions_gruppi_inesistenti(symptom_calculator):
    """UT-27, VL09, CE12: una sola categoria; due categorie con lo stesso tasso."""
    SymptomCalculator = symptom_calculator.SymptomCalculator
    una_categoria = pd.DataFrame({"c": ["a"] * 4, "y": [0, 1, 0, 1]})
    stesso_tasso = pd.DataFrame({"c": ["a", "a", "b", "b"], "y": [0, 1, 0, 1]})

    assert SymptomCalculator(una_categoria, "y").infer_group_conditions("c") == (None, None)
    assert SymptomCalculator(stesso_tasso, "y").infer_group_conditions("c") == (None, None)


# --- calculate_symptoms_for_feature (RE §6.1, §6.2) ----------------------------

@pytest.mark.blackbox
def test_ut28_sintomi_attributo_numerico(symptom_calculator):
    """UT-28, CE13: dati di UT-23, seme fissato; 13 sintomi."""
    df = dati_ut23()
    calcolatore = symptom_calculator.SymptomCalculator(df, "y")

    semina()
    sintomi = calcolatore.calculate_symptoms_for_feature("x")
    semina()
    di_nuovo = calcolatore.calculate_symptoms_for_feature("x")

    assert list(sintomi) == SINTOMI
    assert all(valore is not None for valore in sintomi.values())
    assert sintomi["Kurtosis"] == pytest.approx(kurtosis(df["x"], fisher=False, bias=False))
    assert sintomi["Skewness"] == pytest.approx(skew(df["x"], bias=False))
    assert sintomi["Kendall Tau"] == pytest.approx(kendalltau(df["x"], df["y"]).correlation)
    assert sintomi["Unprivileged Positive Probability"] == pytest.approx(0.2)
    assert sintomi["Privileged Positive Probability"] == pytest.approx(0.8)
    assert sintomi["Data Statistical Parity"] == pytest.approx(0.6)
    assert sintomi["Unprivileged Group Unbalance"] == pytest.approx(0.4)
    assert sintomi["Privileged Group Unbalance"] == pytest.approx(1.6)
    assert sintomi["Mutual Information"] == di_nuovo["Mutual Information"]


@pytest.mark.blackbox
def test_ut29_sintomi_attributo_testuale(symptom_calculator):
    """UT-29, CE14: attributo testuale con 3 categorie, due chiamate senza seme."""
    df = pd.DataFrame({"c": ["a", "b", "c"] * 10, "y": [i % 2 for i in range(30)]})
    calcolatore = symptom_calculator.SymptomCalculator(df, "y")

    sintomi = calcolatore.calculate_symptoms_for_feature("c")
    di_nuovo = calcolatore.calculate_symptoms_for_feature("c")

    assert sintomi["Kurtosis"] is None
    assert sintomi["Skewness"] is None
    assert sintomi["Kendall Tau"] is None
    assert sintomi["Mutual Information"] == di_nuovo["Mutual Information"]


@pytest.mark.blackbox
def test_ut30_sintomi_attributo_con_una_sola_categoria(symptom_calculator):
    """UT-30, VL09: attributo con una sola categoria, nessun gruppo."""
    df = pd.DataFrame({"c": ["x"] * 10, "y": [i % 2 for i in range(10)]})

    sintomi = symptom_calculator.SymptomCalculator(df, "y").calculate_symptoms_for_feature("c")

    assert all(sintomi[nome] is None for nome in SINTOMI_DEI_GRUPPI)


@pytest.mark.blackbox
def test_ut31_sintomi_categoria_con_apostrofo(symptom_calculator):
    """UT-31, CE15: la categoria «O'Brien» ha il tasso minimo; la query
    fallisce e i tassi valgono 0 (RE §6.1)."""
    df = pd.DataFrame({"c": ["O'Brien", "O'Brien", "Smith", "Smith"], "y": [0, 0, 1, 1]})

    sintomi = symptom_calculator.SymptomCalculator(df, "y").calculate_symptoms_for_feature("c")

    assert sintomi["Unprivileged Positive Probability"] == 0.0
    assert sintomi["Privileged Positive Probability"] == 0.0
    assert sintomi["Data Statistical Parity"] == 0.0


@pytest.mark.blackbox
def test_ut32_sintomi_target_sempre_zero(symptom_calculator):
    """UT-32, CE37: x = 0…39, target sempre 0."""
    df = pd.DataFrame({"x": list(range(40)), "y": [0] * 40})

    sintomi = symptom_calculator.SymptomCalculator(df, "y").calculate_symptoms_for_feature("x")

    assert sintomi["Unprivileged Group Unbalance"] == 0.0
    assert sintomi["Privileged Group Unbalance"] == 0.0


@pytest.mark.blackbox
@pytest.mark.parametrize("valori_target, stima", [
    pytest.param(30, "regressione", id="CE16-30-valori"),
    pytest.param(21, "regressione", id="VL11-21-valori"),
    pytest.param(20, "classificazione", id="VL11-20-valori"),
])
def test_ut33_mutual_information_target_numerico(symptom_calculator, valori_target, stima):
    """UT-33, CE16, VL11: con più di 20 valori distinti del target la Mutual
    Information è stimata come regressione, con 20 come classificazione."""
    x = np.arange(100, dtype=float)
    y = np.arange(100) * valori_target // 100  # valori_target valori distinti
    df = pd.DataFrame({"x": x, "y": y})

    semina()
    if stima == "regressione":
        atteso = mutual_info_regression(x.reshape(-1, 1), y, discrete_features=False)[0]
    else:
        atteso = mutual_info_classif(x.reshape(-1, 1), y)[0]
    semina()
    sintomi = symptom_calculator.SymptomCalculator(df, "y").calculate_symptoms_for_feature("x")

    assert sintomi["Mutual Information"] == pytest.approx(atteso)


@pytest.mark.blackbox
def test_ut34_sintomi_attributo_numerico_con_un_nan(symptom_calculator):
    """UT-34, CE17: attributo numerico con un NaN; la stima fallisce e vale 0."""
    x = [float(v) for v in range(30)] + [np.nan]
    df = pd.DataFrame({"x": x, "y": [i % 2 for i in range(31)]})

    sintomi = symptom_calculator.SymptomCalculator(df, "y").calculate_symptoms_for_feature("x")

    assert sintomi["Mutual Information"] == 0.0


@pytest.mark.blackbox
def test_ut35_sintomi_indipendenti_da_positive_label(symptom_calculator):
    """UT-35, CE18, CE19: dati di UT-23 con positive_label 1 e poi 7, stesso
    seme. Caratterizzazione di PR-01: positive_label non entra nel calcolo."""
    SymptomCalculator = symptom_calculator.SymptomCalculator
    df = dati_ut23()

    semina()
    con_etichetta_1 = SymptomCalculator(df, "y", positive_label=1).calculate_symptoms_for_feature("x")
    semina()
    con_etichetta_7 = SymptomCalculator(df, "y", positive_label=7).calculate_symptoms_for_feature("x")

    assert con_etichetta_7 == con_etichetta_1


@pytest.mark.whitebox
def test_ut65_kendall_tau_non_calcolabile(importa):
    """UT-65: con un target i cui valori non sono confrontabili la correlazione
    solleva un'eccezione e il sintomo vale None (RE §6.2)."""
    symptom = importa("analysis.symptom")
    sintomo, = symptom.symptom_registry.create(["Kendall Tau"])
    contesto = symptom.SymptomContext(pd.Series([1, 2, 3, 4]), pd.Series([0, "a", 1, "b"], dtype=object))

    with pytest.raises(TypeError):
        kendalltau(contesto.feature, contesto.target)
    assert sintomo.compute(contesto) is None
