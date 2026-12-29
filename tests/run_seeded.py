"""Harness dei test di sistema (TP §3.3, §4).

Inizializza random e numpy.random con il seme 67 ed esegue un entry point di
FADE con runpy, come se fosse lanciato con «python <script>». Operatori,
df.sample e Mutual Information usano questi generatori globali, quindi
l'esecuzione è ripetibile senza modificare FADE.

Uso: python tests/run_seeded.py <percorso dello script> [argomenti...]

Versione minima, scritta per i casi della parte A (TC-S12 confronta due
esecuzioni con lo stesso seme).
"""

import runpy
import sys
import os
from pathlib import Path

import numpy as np

SEME = int(os.environ.get("FADE_TEST_SEED", "67"))


def main():
    if len(sys.argv) < 2:
        sys.exit("uso: python tests/run_seeded.py <script> [argomenti...]")
    script = Path(sys.argv[1]).resolve()
    sys.argv = [str(script), *sys.argv[2:]]
    # Come «python script»: in testa a sys.path c'è la cartella dello script,
    # non quella dell'harness (che conterrebbe tests/data).
    sys.path[0] = str(script.parent)
    # The pipeline derives an effective seed once when no explicit seed is
    # supplied (the interactive entry point).  Seeding NumPy here makes that
    # generated value deterministic for the legacy interactive system cases;
    # mutations and symptoms themselves use the independent Generators created
    # by FadePipeline, not this global state.
    np.random.seed(SEME)
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
