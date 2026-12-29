# CR-02: cosa è cambiato nel codice

Guida per chi lavora sulle CR successive. Branch: `cr/CR-02-cli-config-seed`.

## In breve

- FADE si può avviare senza domande interattive con `fade run`.
- I parametri della pipeline possono arrivare da un file JSON.
- I valori passati sulla riga di comando hanno precedenza su quelli del JSON e sui valori predefiniti.
- Il seed controlla la casualità delle mutazioni e dei sintomi, compresa la Mutual Information.
- La cartella dei risultati si può scegliere con `--output`.
- `fade analyze` esegue l'analisi statistica sui risultati di una cartella.
- Alla fine di un'esecuzione viene salvata la configurazione effettiva, riutilizzabile per riprodurla.
- La modalità interattiva di [main.py](../src/main.py) resta disponibile e salva anch'essa la configurazione.
- `fade run` e `fade analyze` escono con codice 2 se non producono risultati.

## Dov'è finito il codice

| Prima | Adesso |
|---|---|
| `main.py` era l'unico punto di avvio e chiedeva sempre i parametri | [cli.py](../src/cli.py) gestisce `fade run` e `fade analyze`; [main.py](../src/main.py) conserva il flusso interattivo |
| I parametri degli operatori e dei sintomi si impostavano nel codice | [cli_config.py](../src/cli_config.py) carica e valida la configurazione JSON e applica la precedenza CLI > JSON > default |
| `FadePipeline` esportava sempre in `results/` | [pipeline.py](../src/pipeline.py), [result_handlers.py](../src/utils/result_handlers.py) e [dataset_export.py](../src/utils/dataset_export.py) ricevono la cartella di output |
| La casualità dipendeva dallo stato globale dei generatori | [randomness.py](../src/randomness.py) crea generatori NumPy indipendenti e deterministici per ogni esperimento |
| L'analisi statistica usava solo la costante del progetto | [run_analysis_rq1.py](../src/statistical_analysis/run_analysis_rq1.py) accetta una cartella di risultati, mantenendo l'avvio precedente senza argomenti |
| Non esisteva una configurazione dell'esecuzione conclusa | `save_effective_config` di [cli_config.py](../src/cli_config.py), usata da `cli.py` e `main.py`, salva `fade_config_<dataset>_<timestamp>.json` con seed, componenti e parametri effettivi |
| I messaggi usavano la codifica dell'output, che su Windows può non contenere alcuni simboli | `use_utf8_output` di [console_report.py](../src/utils/console_report.py) imposta UTF-8 all'avvio di `fade` e di `main.py` |

Il registry di [registry.py](../src/registry.py), gli operatori, i sintomi, il preprocessing, gli schemi CSV e gli algoritmi scientifici non sono stati sostituiti. La pipeline continua a usare `FadePipeline`, i registry della CR-01 e i parametri predefiniti dei componenti.

Le modifiche coprono gli SLO della CR-02 indicati nell'Impact Analysis: invocazione non interattiva, configurazione validata con precedenza esplicita, seed effettivo riproducibile, percorsi di output configurabili, analisi statistica richiamabile dalla CLI e conservazione della configurazione usata.

## Come funziona

1. `fade run` raccoglie gli argomenti e, se presente, carica il file JSON.
2. `cli_config.py` controlla tipi, nomi, valori non negativi del seed, liste e parametri degli operatori. Se il dataset o il target non sono specificati, o se il dataset è indicato con un percorso invece che con il nome del file in `data/`, l'esecuzione si ferma prima della pipeline.
3. I valori espliciti della CLI sovrascrivono quelli del JSON; i valori non presenti usano i default dell'applicazione.
4. `cli.py` carica il CSV e usa `DataPreprocessor.clean_data_only`, mantenendo le feature ignorate configurate.
5. `FadePipeline` crea gli operatori e i sintomi dal registry, propaga il seed e calcola baseline e risultati post-mutazione.
6. La pipeline esporta i risultati e i dataset trasformati nella cartella scelta, creandola se necessario.
7. Se nessun esperimento è riuscito, `fade run` termina con un errore. Altrimenti salva la configurazione effettiva, compresi i parametri predefiniti e il seed realmente usato.
8. `fade analyze` richiama la stessa logica di [run_analysis_rq1.py](../src/statistical_analysis/run_analysis_rq1.py) sulla cartella indicata.

## Come utilizzare FADE

La modalità interattiva precedente continua a funzionare:

```bash
python src/main.py
```

Per un'esecuzione non interattiva, `adult.csv` usa `income` come target e i valori `0` e `1` come etichette:

```bash
fade run --dataset adult.csv --target income --positive-label 1 \
  --seed 67 --output results \
  --operators scale_values add_noise --symptoms "Gini Index"
```

Si può usare direttamente il file di esempio:

```bash
fade run --config config.example.json
```

Un parametro esplicito sostituisce quello nel JSON. Per esempio, questo comando usa gli operatori e i sintomi del JSON ma salva in una cartella diversa e usa il seed 0:

```bash
fade run --config config.example.json --seed 0 --output results/reprova
```

L'analisi statistica non richiede input interattivi:

```bash
fade analyze --output results/reprova
```

`--output` accetta percorsi relativi e assoluti. Se non viene specificato, resta la cartella predefinita `results/` del progetto.

La configurazione JSON ha questa forma:

```json
{
  "dataset": "adult.csv",
  "target": "income",
  "positive_label": 1,
  "seed": 67,
  "output": "results",
  "operators": ["scale_values", "add_noise"],
  "symptoms": ["Gini Index"],
  "operator_params": {
    "scale_values": {"percentage": 30}
  },
  "ignore_features": ["fnlwgt", "education.num"]
}
```

Il file [config.example.json](../config.example.json) contiene lo stesso schema. Al termine della pipeline viene scritto un JSON effettivo nella cartella dei risultati; contiene anche i valori predefiniti dei parametri e può essere passato nuovamente a `fade run --config`.

## Seed e riproducibilità

Con `--seed 67` la pipeline conserva il valore ricevuto e lo usa per derivare generatori `numpy.random.Generator` separati per baseline, feature, operatore e calcolo post-mutazione. I generatori derivano da una rappresentazione stabile del seed e del contesto, non da `hash()` di Python. Per questo aggiungere o rimuovere un operatore non cambia inutilmente gli esperimenti comuni.

Se il seed è omesso, FADE genera un seed effettivo e lo stampa; la configurazione salvata lo registra. Il seed `0` è valido. La Mutual Information passa a scikit-learn uno stato intero derivato dal generatore dell'esperimento, invece di affidarsi allo stato globale.

La riproducibilità richiede lo stesso dataset, la stessa configurazione, lo stesso seed e versioni compatibili delle librerie. L'ambiente di riferimento è CPython 3.12 con le versioni di `requirements-lock.txt`; `pyproject.toml` richiede almeno Python 3.12, perché con versioni precedenti il lockfile non si installa.

La baseline è stata aggiornata con il seed 67 perché la gestione dei generatori è cambiata. Sono rimasti invariati gli algoritmi scientifici e gli schemi CSV; cambiano solo i valori dipendenti dalla sequenza casuale.

## A cosa fare attenzione

- Non cambiare i nomi di operatori e sintomi: compaiono nei CSV, nel JSON effettivo e nell'analisi statistica.
- Non usare `hash()` per derivare seed persistenti tra processi.
- I generatori devono restare indipendenti per esperimento; non reintrodurre casualità globale negli operatori o nei sintomi.
- Un operatore prende la casualità da `self._rng`; `_select_rows` lo usa già se non riceve un altro generatore.
- Un nuovo modulo di primo livello in `src/` va aggiunto a `py-modules` in `pyproject.toml` (lo controlla UT-84).
- La baseline si rigenera solo con Python 3.12 e `requirements-lock.txt`: con altre versioni di scikit-learn cambia la Mutual Information.
- Una cartella di output può contenere risultati di più esecuzioni: i nomi con timestamp e microsecondi evitano sovrascritture immediate.
- WordNet è necessario per `replace_synonyms`; i test che simulano l'assenza del corpus verificano invece l'errore previsto.

## Per le prossime CR

**CR-03 (outlier e Disparate Impact)**

- Aggiungere i nuovi componenti nei rispettivi registry, senza duplicare la selezione già gestita da `FadePipeline`.
- Riutilizzare la configurazione di operatori e sintomi e i generatori per esperimento introdotti qui.
- Aggiornare i test che contano o elencano componenti e aggiungere i casi alla regressione se cambiano gli output.

**CR-04 (verifica sui modelli)**

- Usare `FadePipeline.run_experiments(...)` per ottenere risultati e dataset in memoria senza dipendere dai percorsi di export.
- Conservare il seed effettivo e la configurazione per collegare la verifica del modello all'esperimento di dataset.
- Lasciare invariati gli schemi dei CSV prodotti dalla pipeline, salvo requisiti espliciti della CR.

## Impatto sui test

Le 173 esecuzioni sono state tutte superate: 0 fallimenti. La copertura di `src/`, statement e rami, è del 98%, misurata senza i quattro casi di regressione.

Prima della CR-02 erano presenti 136 esecuzioni pytest. La suite finale ne contiene 173: l'incremento netto è 37. La distinzione seguente separa i casi logici dalle esecuzioni generate da `parametrize`.

### Rimasti uguali (136 esecuzioni)

I casi esistenti di caricamento, preprocessing, registry, operatori, sintomi, pipeline, export, analisi statistica e sistema sono rimasti invariati, compresi gli invarianti strutturali della regressione.

Sono stati adattati solo gli strumenti di supporto, non conteggiati come casi: [run_seeded.py](../tests/run_seeded.py) controlla il seed effettivo generato dall'entry point interattivo e [conftest.py](../tests/system/conftest.py) legge i timestamp con microsecondi. Gli RG-01…RG-04 hanno mantenuto la logica dei test; i loro artefatti di riferimento sono stati rigenerati.

### Nuovi (37 esecuzioni, 26 casi logici)

| Casi | Esecuzioni | File | Cosa controllano |
|---|---:|---|---|
| UT-68…UT-73 | 9 | [test_cli_cr02.py](../tests/unit/test_cli_cr02.py) | parsing CLI, precedenza della configurazione, seed deterministico, configurazione effettiva e output personalizzato |
| UT-74…UT-79 | 11 | [test_cli_cr02.py](../tests/unit/test_cli_cr02.py) | JSON malformato, campi incompatibili, errori di `run` e `analyze`, export senza risultati |
| UT-80…UT-81 | 2 | [test_mutation_operator.py](../tests/unit/test_mutation_operator.py) | operatori che non passano un generatore e `apply` senza generatore |
| UT-82…UT-85 | 7 | [test_cli_cr02.py](../tests/unit/test_cli_cr02.py) | errore se non ci sono risultati, dataset con percorso, moduli e versione in `pyproject.toml`, configurazione di esempio |
| UT-86 | 1 | [test_preprocessor.py](../tests/unit/test_preprocessor.py) | riconoscimento dei tipi senza funzioni deprecate |
| IT-04…IT-05 | 2 | [test_cli_cr02.py](../tests/integration/test_cli_cr02.py) | pipeline CLI, analisi statistica e riesecuzione dal JSON effettivo |
| TC-CLI01…TC-CLI02 | 2 | [test_cr02_cli.py](../tests/system/test_cr02_cli.py) | comando installato, precedenza di `--output` e gestione di una cartella inesistente |
| TC-CLI03…TC-CLI04 | 2 | [test_cr02_cli.py](../tests/system/test_cr02_cli.py) | esecuzione completa con la codifica cp1252, da CLI e interattiva |
| TC-CLI05 | 1 | [test_cr02_cli.py](../tests/system/test_cr02_cli.py) | configurazione salvata dalla modalità interattiva e risultati riprodotti con `fade run --config` |

### Regressione e baseline

La regressione usa il seed 67. La baseline aggiornata conserva gli schemi e le dimensioni: 23.605 righe aggregate, 146 esperimenti e 146 dataset trasformati rappresentati da nome, forma e impronta SHA-256. Sono cambiati i valori dipendenti dalla nuova gestione della casualità, non gli algoritmi scientifici. RG-01, RG-02, RG-03 e RG-04 sono superati.

La baseline è stata generata con Python 3.12 e le librerie di `requirements-lock.txt` su Linux x86_64 ([ambiente.json](../tests/baseline/ambiente.json)). Una prima versione, generata con Python 3.9 e librerie precedenti, faceva fallire RG-03 e RG-04 nell'ambiente di riferimento: cambiava la Mutual Information di `duration` in `bank.csv`.

La copertura si misura con `--cov`, senza `=src`: [.coveragerc](../.coveragerc) include le copie isolate di `src/` e i processi figli dei test di sistema, che `--cov=src` escluderebbe. TC-CLI03 e TC-CLI04 riproducono su ogni sistema la codifica cp1252 di Windows; la suite completa va comunque rieseguita su Windows, l'ambiente di riferimento del test plan. I test di sistema della CLI richiedono il comando `fade`, installato con `pip install -e .`.

### Come lanciarli

```bash
.venv/bin/python -m pytest tests/unit tests/integration
.venv/bin/python -m pytest
.venv/bin/python -m pytest --cov --cov-report=term-missing -q
```

Su Windows si usa l'equivalente `.\.venv\Scripts\python.exe -m pytest --cov --cov-report=term-missing -q`. Per rigenerare la baseline, solo quando necessario:

```bash
FADE_GENERA_BASELINE=1 .venv/bin/python -m pytest tests/system/test_regressione.py
```

La suite completa va eseguita con WordNet disponibile e con l'ambiente descritto dal lockfile quando si deve confrontare la baseline ufficiale.

## Coerenza con la documentazione di progetto

Restano da aggiornare, in una revisione documentale separata, i casi UC-01 e UC-02 per mostrare l'avvio tramite CLI e la cartella di output parametrica. Anche l'activity diagram e il DFD dovranno rappresentare il passaggio dalla CLI/configurazione a `FadePipeline` e il nuovo flusso di `fade analyze`. Questa CR non modifica i documenti storici.
