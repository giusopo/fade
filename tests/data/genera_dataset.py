"""Genera i dataset sintetici di UC-01 (TCS §2.1) in questa cartella.

Lo script è deterministico: ogni esecuzione riscrive gli stessi file, byte per
byte. Le 60 righe di base si ricavano per i = 1…60 con queste regole:

- age = 20 + (7i mod 41)
- grade = 1 + (i mod 5)
- color = red, green, blue secondo i mod 3
- job = teacher, nurse, farmer, doctor secondo i mod 4
- y = 1 se (age > 40) è diverso da (i mod 3 = 0), altrimenti 0

Genera anche mini_one.csv, mini_y12.csv e only_y.csv, usati dalla parte C.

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


def genera():
    base = righe_base()
    scrivi("mini.csv", ["id", "age", "grade", "color", "job", "y"],
           base + righe_con_un_mancante())
    scrivi("mini_num.csv", ["age", "grade", "y"], base)
    scrivi("mini_cat.csv", ["color", "job", "y"], base)
    scrivi("mini_one.csv", ["color", "const", "y"],
           [{"color": r["color"], "const": "x", "y": r["y"]} for r in base])
    scrivi("mini_y12.csv", ["age", "grade", "color", "job", "y"],
           [{**r, "y": r["y"] + 1} for r in base])
    scrivi("only_y.csv", ["y"], [{"y": r["y"]} for r in base])
    scrivi("header_only.csv", ["age", "color", "y"], [])
    scrivi("all_missing.csv", ["age", "color", "y"],
           [{**riga(i), "color": "?"} for i in range(1, 11)])
    (CARTELLA / "empty.csv").write_bytes(b"")


if __name__ == "__main__":
    genera()
    print(f"Dataset sintetici generati in {CARTELLA}")
