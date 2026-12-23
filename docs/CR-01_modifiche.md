# CR-01: cosa è cambiato nel codice

Guida per chi lavora sulle CR successive. Branch: `cr/CR-01-registry`.

## In breve

- Ogni operatore di mutazione e ogni sintomo ora è una classe in un file suo.
- La pipeline li trova da sola tramite un registry: per aggiungerne uno basta un file nuovo.
- Si possono scegliere operatori e sintomi da usare e cambiare i parametri degli operatori.
- I risultati non cambiano: a parità di input e seme, i file prodotti sono identici a quelli di prima della CR.

## Dov'è finito il codice

| Prima | Adesso |
|---|---|
| `main.py`: faceva tutto (S1) | [main.py](../src/main.py): domande all'utente, caricamento e pulizia dei dati<br>[pipeline.py](../src/pipeline.py): esperimenti ed export (`FadePipeline`)<br>[console_report.py](../src/utils/console_report.py): stampe dei risultati<br>[dataset_export.py](../src/utils/dataset_export.py): salvataggio dei dataset mutati |
| `mutation_operator.py`: una classe con 5 metodi (S2) | [mutation_operator.py](../src/mutation/mutation_operator.py): interfaccia comune<br>[mutation/operators/](../src/mutation/operators/): un file per operatore |
| `symptom_calculator.py`: calcolava i 13 sintomi (S3) | [symptom_calculator.py](../src/analysis/symptom_calculator.py): individua i gruppi e fa calcolare i sintomi<br>[symptom.py](../src/analysis/symptom.py): interfaccia comune<br>[analysis/symptoms/](../src/analysis/symptoms/): un file per sintomo |
| `analysis_helpers.py`: `get_applicable_operators` (S4) | Rimossa: ogni operatore dichiara i tipi di colonna che accetta. Resta [get_column_type](../src/utils/analysis_helpers.py), che distingue colonne numeriche e categoriche |
| (non c'era) | [registry.py](../src/registry.py): elenco dei componenti, usato per operatori e sintomi |

Non sono cambiati: caricamento e pulizia dei dati, `result_handlers.py`, `file_utils.py`, analisi statistica, formato dei risultati, dipendenze.

## Come funziona

1. `main.py` crea `FadePipeline()` e, dopo le domande all'utente, chiama `run(...)`.
2. `FadePipeline` chiede ai due registry gli operatori e i sintomi. Il registry importa tutti i file della cartella e ogni classe si registra con il decoratore `@operator_registry.register` o `@symptom_registry.register`.
3. Per ogni feature la pipeline applica gli operatori adatti con `apply(df, column)`, ricalcola i sintomi e li confronta con quelli iniziali.

Per usare solo alcuni componenti o cambiare i parametri:

```python
FadePipeline(
    operators=["scale_values", "add_noise"],
    symptoms=["Gini Index"],
    operator_params={"scale_values": {"percentage": 30}},
)
```

Un nome o un parametro sbagliato dà subito un `ValueError`, prima di iniziare gli esperimenti.

## Aggiungere un operatore o un sintomo

Esempi completi nel [README](../README.md#extending-fade).

| | Operatore | Sintomo |
|---|---|---|
| Dove | nuovo file in `src/mutation/operators/` | nuovo file in `src/analysis/symptoms/` |
| Classe base | `NumericOperator` per colonne numeriche, altrimenti `MutationOperator` indicando `column_types` | `NumericSymptom` per feature numeriche, `GroupSymptom` se servono i due gruppi, altrimenti `Symptom` |
| Da definire | `name`, `default_params`, `_mutate` (modifica `df` e restituisce le righe scelte) | `name`, `compute` (restituisce un numero, o `None` se non calcolabile) |
| Già pronto | `_select_rows` sceglie le righe a caso, `_check_percentage` e `_check_number` controllano i parametri | `context` contiene feature, target e tassi dei due gruppi (`group_rates`) |

## A cosa fare attenzione

- **Non cambiare i valori di `order`.** Operatori e sintomi usano gli stessi generatori casuali, quindi cambiare l'ordine di esecuzione cambia i risultati. I componenti senza `order` vanno in fondo.
- **Non cambiare i `name`.** Finiscono nei CSV e li legge l'analisi statistica.
- **Le colonne booleane contano come numeriche**, ma gli operatori numerici le rifiutano e la pipeline stampa un errore e prosegue. Era così anche prima.

## Per le prossime CR

**CR-02 (riga di comando, configurazione, seed)**
- Operatori, sintomi e parametri letti dal file di configurazione si passano direttamente a `FadePipeline`.
- La casualità è nei file di `mutation/operators/`, in `_select_rows` e in `mutual_information.py`. Oggi usa i generatori globali `random` e `np.random`.
- Conviene un generatore per ogni esperimento, ricavato da seed, feature e operatore: così aggiungere o togliere un operatore non cambia i risultati degli altri.
- La cartella di output è fissata in due punti: `RESULTS_PATH` in `pipeline.py` e `export_streamlined_results` in `result_handlers.py`.

**CR-03 (outlier e Disparate Impact)**
- Bastano due file nuovi in `src/`: un `NumericOperator` e un `GroupSymptom`.
- Conviene farla dopo CR-02, altrimenti CR-02 dovrà modificare anche il nuovo operatore.
- Vanno aggiornati i test che elencano o contano i componenti (per esempio UT-55 e UT-60) e gli output di riferimento della regressione.

**CR-04 (verifica sui modelli)**
- `FadePipeline.run_experiments(...)` restituisce risultati e dataset mutati senza scrivere file.

## Impatto sui test

I test erano 103 e ora sono 136: 84 sono rimasti uguali, 19 sono stati adattati e 33 sono nuovi. Passano tutti su Windows e Linux. La copertura passa dal 98% al 99%.

### Rimasti uguali (84)

- Tutti i 42 test di sistema e regressione che c'erano già, compresi gli output di riferimento in `tests/baseline/`. Lanciano FADE dall'esterno, quindi dimostrano che il comportamento non è cambiato.
- I test di unità su caricamento, pulizia, export e analisi statistica, e quelli di `SymptomCalculator` (UT-21…35).
- IT-01: corretto solo un commento.

### Adattati (19)

Chiamavano codice spostato o rimosso. I risultati attesi sono quelli della baseline.

| Casi | Test | Perché | Cosa è cambiato |
|---|---|---|---|
| UT-16 | 3 | `get_applicable_operators` non esiste più | Gli stessi operatori, nello stesso ordine, si chiedono al registry |
| UT-17…20 | 4 | Le 4 funzioni di diversità ora sono classi | Solo la chiamata |
| UT-36…45 | 10 | Gli operatori ora sono classi | La chiamata: da `op.scale_values("f", 20)` a `crea("scale_values", percentage=20).apply(df, "f")` |
| IT-02, IT-03 | 2 | Ricopiavano il ciclo di `main.py` | Usano `FadePipeline`, quindi controllano il codice reale |

Unica differenza: in UT-36 una percentuale non valida dà sempre `ValueError`, ma quando si crea l'operatore e non più quando lo si applica. Il test ora controlla anche i messaggi di errore.

### Nuovi (33)

| Casi | Test | File | Cosa controllano |
|---|---|---|---|
| UT-51…55 | 5 | `tests/unit/test_registry.py` | registry |
| UT-56…59 | 15 | `tests/unit/test_mutation_operator.py` | parametri degli operatori |
| UT-60…64 | 9 | `tests/unit/test_pipeline.py` | pipeline |
| UT-65 | 1 | `tests/unit/test_symptom_calculator.py` | errore nel calcolo di Kendall Tau |
| UT-66, UT-67 | 2 | `tests/unit/test_console_report_dataset_export.py` | stampe e salvataggio dei dataset mutati |
| TC-S30 | 1 | `tests/system/test_cr01_estendibilita.py` | aggiunta di un operatore e di un sintomo con soli file nuovi |

Test plan e specifica dei casi di test descrivono la baseline e non cambiano: i casi nuovi sono descritti qui e nel codice.

### Come lanciarli

```powershell
.\.venv\Scripts\python.exe -m pytest tests/unit tests/integration   # veloci, da lanciare spesso
.\.venv\Scripts\python.exe -m pytest                                # tutti, prima di chiudere una CR
```
