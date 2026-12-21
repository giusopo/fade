"""Genera i dataset sintetici di UC-01 (TCS §2.1) in questa cartella.

Lo script è deterministico: ogni esecuzione riscrive gli stessi file, byte per
byte. Le 60 righe di base si ricavano per i = 1…60 con queste regole:

- age = 20 + (7i mod 41)
- grade = 1 + (i mod 5)
- color = red, green, blue secondo i mod 3
- job = teacher, nurse, farmer, doctor secondo i mod 4
- y = 1 se (age > 40) è diverso da (i mod 3 = 0), altrimenti 0

Genera anche mini_one.csv, mini_y12.csv e only_y.csv, usati dalla parte C, e
i file dei frame normali di UC-01 (da TC-S15 a TC-S29): il suffisso _na indica
le righe con un valore mancante (RW1), _id la colonna id che la voce di
configurazione esclude (CF1).

Uso: python tests/data/genera_dataset.py
"""

import csv
from pathlib import Path

CARTELLA = Path(__file__).resolve().parent

COLORI = ("red", "green", "blue")
LAVORI = ("teacher", "nurse", "farmer", "doctor")


def riga(i):
    """Valori della riga i secondo le regole di TCS §2.1."""
    age = 20 + (7 * i) % 41
    grade = 1 + i % 5
    color = COLORI[i % 3]
    job = LAVORI[i % 4]
    y = 1 if (age > 40) != (i % 3 == 0) else 0
    return {"id": i, "age": age, "grade": grade, "color": color, "job": job, "y": y}


def scrivi(nome, colonne, righe):
    with open(CARTELLA / nome, "w", newline="", encoding="utf-8") as f:
        scrittore = csv.writer(f, lineterminator="\n")
        scrittore.writerow(colonne)
        for r in righe:
            scrittore.writerow([r[c] for c in colonne])


def righe_base():
    return [riga(i) for i in range(1, 61)]


def righe_con_un_mancante():
    """Le 4 righe in più di mini.csv, una per tipo di valore mancante."""
    mancanti = [("job", "?"), ("color", "?"), ("color", ""), ("job", "")]
    righe = []
    for i, (colonna, valore) in zip(range(61, 65), mancanti):
        r = riga(i)
        r[colonna] = valore
        righe.append(r)
    return righe


def righe_con_un_numerico_mancante():
    """Le 2 righe in più dei file solo numerici con valori mancanti: age vuota,
    poi grade vuota. Si usa la cella vuota e non «?», che pandas leggerebbe
    come testo rendendo la colonna non numerica."""
    righe = []
    for i, colonna in zip(range(61, 63), ("age", "grade")):
        r = riga(i)
        r[colonna] = ""
        righe.append(r)
    return righe


def genera():
    base = righe_base()
    scrivi("mini.csv", ["id", "age", "grade", "color", "job", "y"],
           base + righe_con_un_mancante())
    scrivi("mini_num.csv", ["age", "grade", "y"], base)
    scrivi("mini_cat.csv", ["color", "job", "y"], base)
    scrivi("mini_one.csv", ["color", "const", "y"],
           [{"color": r["color"], "const": "x", "y": r["y"]} for r in base])
    scrivi("mini_y12.csv", ["age", "color", "y"],
           [{**r, "y": r["y"] + 1} for r in base])
    scrivi("only_y.csv", ["y"], [{"y": r["y"]} for r in base])
    scrivi("header_only.csv", ["age", "color", "y"], [])
    scrivi("all_missing.csv", ["age", "color", "y"],
           [{**riga(i), "color": "?"} for i in range(1, 11)])
    (CARTELLA / "empty.csv").write_bytes(b"")

    # Frame normali di UC-01 (TCS §3.1): le combinazioni di CF, RW e FT.
    mista = ["age", "grade", "color", "job", "y"]
    numeriche = ["age", "grade", "y"]
    categoriche = ["color", "job", "y"]
    con_mancanti = base + righe_con_un_mancante()
    con_numerico_mancante = base + righe_con_un_numerico_mancante()
    scrivi("mini_na.csv", mista, con_mancanti)
    scrivi("mini_mix.csv", mista, base)
    scrivi("mini_mix_id.csv", ["id"] + mista, base)
    scrivi("mini_num_na.csv", numeriche, con_numerico_mancante)
    scrivi("mini_num_na_id.csv", ["id"] + numeriche, con_numerico_mancante)
    scrivi("mini_num_id.csv", ["id"] + numeriche, base)
    scrivi("mini_cat_na.csv", categoriche, con_mancanti)
    scrivi("mini_cat_na_id.csv", ["id"] + categoriche, con_mancanti)
    scrivi("mini_cat_id.csv", ["id"] + categoriche, base)


if __name__ == "__main__":
    genera()
    print(f"Dataset sintetici generati in {CARTELLA}")
