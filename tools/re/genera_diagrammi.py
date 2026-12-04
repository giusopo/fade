"""Genera le figure del documento "FADE - Reverse engineering" leggendo il codice in src/.

Uso, dalla radice del progetto:

    .venv\\Scripts\\python.exe tools\\re\\genera_diagrammi.py [--out <cartella>]

--out: dove scrivere le figure (default: DOCS\\reverse_engineering\\diagrammi).
Richiede solo matplotlib (disegno e font DejaVu Sans); la disposizione la calcolano gli script.

Ogni figura e' ricavata dal codice di src/ a ogni esecuzione (nessun nome di modulo, classe, file
o istruzione e' scritto negli script): se il codice cambia, basta rieseguire lo script.

| File                     | Figura                                         | Funzione                                    |
|--------------------------|------------------------------------------------|---------------------------------------------|
| f2_package.png           | package diagram                                | diagrammi_struttura.draw_package()          |
| f3_classi.png            | class diagram                                  | diagrammi_struttura.draw_classi()           |
| f4a_call_graph_main.png  | call graph dell'entry point principale         | diagrammi_struttura.draw_call_graph_main()  |
| f4b_call_graph_altri.png | altri entry point e unita' non raggiungibili   | diagrammi_struttura.draw_call_graph_altri() |
| f5_attivita.png          | activity diagram dell'entry point principale   | attivita.draw_attivita()                    |
| f5b_attivita_rq1.png     | activity diagram del secondo entry point       | attivita.draw_attivita()                    |
| f6_dfd.png               | data flow diagram di livello 1                 | dfd.draw_dfd()                              |

L'entry point principale e' il modulo con il blocco `if __name__ == '__main__'` che raggiunge piu'
unita' (in FADE: main.py); il secondo e' l'altro (run_analysis_rq1.py).

Script in tools/re/:
- modello_codice.py      legge src/ con `ast`: moduli, import, classi, unita', chiamate, entry point;
- percorsi.py            file letti/scritti e input dell'utente, con i percorsi ricostruiti dal codice;
- diagrammi_struttura.py package diagram, class diagram, call graph;
- attivita.py            activity diagram dal flusso di controllo degli entry point;
- dfd.py                 data flow diagram dai flussi di variabili tra le chiamate;
- stratificato.py        disposizione a strati (nodi, archi ad angolo retto, etichette sugli archi);
- disegno.py             stile comune ed elementi UML/DFD disegnati con matplotlib.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # nessuna cartella __pycache__ accanto agli script
sys.path.insert(0, str(Path(__file__).resolve().parent))

import attivita  # noqa: E402
import dfd  # noqa: E402
import diagrammi_struttura  # noqa: E402
import modello_codice  # noqa: E402
import percorsi  # noqa: E402

REPO = Path(__file__).resolve().parent.parent.parent


def main():
    ap = argparse.ArgumentParser(description="Genera le figure del reverse engineering di FADE dal codice in src/.")
    ap.add_argument("--out", type=Path, default=REPO / "DOCS" / "reverse_engineering" / "diagrammi")
    out = ap.parse_args().out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    modello = modello_codice.analizza(REPO)       # moduli, classi, funzioni, chiamate (ast)
    analisi = percorsi.Analisi(modello)           # file letti/scritti e input dell'utente

    diagrammi_struttura.draw_package(out, modello, analisi)
    diagrammi_struttura.draw_classi(out, modello)
    diagrammi_struttura.draw_call_graph_main(out, modello)
    diagrammi_struttura.draw_call_graph_altri(out, modello)
    nomi = ["f5_attivita.png", "f5b_attivita_rq1.png"]
    for nome, entry in zip(nomi, modello.entry):
        attivita.draw_attivita(out, nome, modello, analisi, modello_codice.corpo_entry(modello, entry))
    dfd.draw_dfd(out, modello, analisi)
    print("Figure generate in", out)


if __name__ == "__main__":
    main()
