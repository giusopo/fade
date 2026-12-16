# tools/re: reverse engineering della baseline

Script usati per `docs/FADE_Reverse_Engineering_v1.1` (Appendice A).
Servono a rigenerare figure, metriche e code smell prima e dopo ogni CR, così da poterli confrontare.

| File | Che cosa fa |
|---|---|
| `genera_diagrammi.py` | Genera package diagram, class diagram e call graph leggendo `src/` a ogni esecuzione. Usa `modello_codice.py`, `percorsi.py`, `diagrammi_struttura.py`, `stratificato.py` e `disegno.py` (dettagli nella sua docstring) |
| `metriche_codice.py` | Analizza `src/` con il modulo `ast` e scrive in `out/` inventario, unità (righe, complessità di McCabe, fan-in/fan-out, raggiungibilità) e chiamate: sono i dati delle tabelle del documento |
| `sonar-project.properties` | Configurazione dell'analisi SonarQube |
| `sonar_export.py` | Esporta issue, hotspot e misure dal server SonarQube in CSV (solo libreria standard) |
| `out/` | CSV generati. Non vanno modificati a mano |

Servono Python 3.12 (il `.venv` del progetto) e, per SonarQube, Docker. Tutti i comandi si lanciano in PowerShell dalla radice del repository.

## 0. Checkout della baseline

Il documento descrive il commit `33a9dd3`. Per analizzarlo senza toccare il working tree:

```powershell
git worktree add ..\fade-baseline 33a9dd3
```

Per analizzare il codice corrente dopo una CR, usa il repository stesso al posto di `..\fade-baseline`.

## 1. Figure

`genera_diagrammi.py` richiede matplotlib. Va installato solo per questi script e non fa parte delle dipendenze di FADE (`requirements.txt`):

```powershell
.\.venv\Scripts\python.exe -m pip install matplotlib
```

Lo script analizza la cartella `src/` del repository in cui si trova. Per le figure del codice corrente:

```powershell
.\.venv\Scripts\python.exe -X utf8 tools/re/genera_diagrammi.py --out <cartella>
```

Senza `--out` scrive in `docs/reverse_engineering/diagrammi/`. Il documento usa le figure della baseline: per ottenerle, copia gli script nel worktree ed eseguili lì.

```powershell
New-Item -ItemType Directory -Force ..\fade-baseline\tools\re | Out-Null
Copy-Item tools\re\*.py ..\fade-baseline\tools\re\
.\.venv\Scripts\python.exe -X utf8 ..\fade-baseline\tools\re\genera_diagrammi.py --out <cartella>
```

Activity diagram e DFD non sono generati: il documento usa quelli della versione 1.0, disegnati a partire dalla lettura del codice. Se una CR cambia il flusso di controllo o dei dati, vanno aggiornati a mano.

## 2. Metriche e tabelle

```powershell
.\.venv\Scripts\python.exe -X utf8 tools/re/metriche_codice.py --src ..\fade-baseline\src --out tools/re/out
```

Scrive `inventario.csv`, `unita.csv` e `chiamate.csv`.

## 3. Code smell con SonarQube

1. Avvia il server (SonarQube Community Build) e attendi che <http://localhost:9000> risponda:
   ```powershell
   docker network create fade-re
   docker run -d --name fade-sonarqube --network fade-re -p 9000:9000 -e SONAR_ES_BOOTSTRAP_CHECKS_DISABLE=true sonarqube:community
   ```
2. Al primo accesso (`admin`/`admin`) cambia la password. Poi, da *My Account → Security*, genera un token di tipo *User*: serve sia all'analisi sia all'esportazione.
3. Crea il progetto `fade` (*Create project → Local project*). In *Project Settings → Quality Profiles* assegna a Python il profilo **Sonar way comprehensive**: il profilo predefinito segnala solo 3 issue.
4. Lancia l'analisi:
   ```powershell
   $env:SONAR_TOKEN = "<token>"
   docker run --rm --network fade-re -e SONAR_HOST_URL=http://fade-sonarqube:9000 -e SONAR_TOKEN=$env:SONAR_TOKEN `
     -v "${PWD}\..\fade-baseline:/usr/src" -v "${PWD}\tools\re:/re:ro" `
     sonarsource/sonar-scanner-cli -Dproject.settings=/re/sonar-project.properties
   ```
5. Quando l'analisi risulta completata nella pagina del progetto, esporta i risultati:
   ```powershell
   .\.venv\Scripts\python.exe -X utf8 tools/re/sonar_export.py --out tools/re/out
   ```
   Lo script scrive `sonar_issues.csv`, `sonar_regole.csv`, `sonar_misure.csv` e `sonar_hotspots.csv`.
6. Alla fine, rimuovi il server: `docker rm -f fade-sonarqube`, poi `docker network rm fade-re`.

## Note

- Se Docker Hub rifiuta il pull con «authentication required», scarica le stesse immagini dal mirror di Google. I nomi diventano:
  - `mirror.gcr.io/library/sonarqube:community`
  - `mirror.gcr.io/sonarsource/sonar-scanner-cli`
- I risultati del documento v1.1 sono stati ottenuti con SonarQube Community Build 26.12. Una versione diversa può attivare regole diverse.
- Gli script leggono soltanto il codice: non eseguono FADE e non scrivono in `results/`.
