"""Disposizione a strati di un grafo orientato, con archi ortogonali ed etichette sulle linee.

Usata per package diagram, class diagram e DFD. E' il metodo classico di Sugiyama, nella forma
piu' semplice:
1. i cicli si rompono invertendo gli archi che tornano indietro in una visita in profondita';
2. ogni nodo va nello strato dato dal cammino piu' lungo che lo raggiunge; tra due strati di nodi
   c'e' sempre uno strato per le etichette, e un arco che salta strati passa per nodi fittizi;
3. l'ordine dei nodi in ogni strato si sceglie col baricentro dei vicini, tenendo l'ordine con
   meno incroci;
4. la posizione orizzontale di ogni nodo e' la media dei vicini, entro i vincoli di distanza
   (regressione isotonica): i nodi si allineano ai vicini e gli archi lunghi restano dritti;
5. gli archi scendono in verticale e cambiano colonna in orizzontale nel corridoio tra due strati,
   su binari diversi quando si sovrappongono; l'etichetta sta sulla linea, nello strato delle
   etichette, nello spazio riservato dal suo nodo fittizio.
Il calcolo e' fatto dall'alto in basso; per "LR" si scambiano le coordinate.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class _Fittizio:
    """Nodo fittizio dell'arco `arco` nello strato `strato` (anche quello dell'etichetta)."""
    arco: int
    strato: int


@dataclass
class Disposizione:
    centri: dict        # nodo -> (cx, cy), in pollici, y verso il basso
    percorsi: list      # per ogni arco, nell'ordine dato: punti della spezzata (punta sull'ultimo)
    etichette: list     # per ogni arco: centro dell'etichetta, o None
    larghezza: float
    altezza: float


SEP_FITTIZI = 0.14     # distanza minima tra un nodo fittizio e i vicini
PASSO_BINARI = 0.11    # distanza tra binari orizzontali nello stesso corridoio


def disponi(nodi: dict, archi: list, verso: str = "TB", sep_nodi: float = 0.4, sep_strati: float = 0.32,
            allinea: str = "centro", ultimi=(), compatta: bool = False) -> Disposizione:
    """nodi: {id: (w, h)} nell'ordine preferito; archi: [(a, b, (w, h) dell'etichetta o None)].
    allinea: "centro" o "alto" (i nodi di uno strato allineati in alto); ultimi: nodi da mettere
    nell'ultimo strato; compatta: i nodi finali raggiunti da archi dritti salgono sotto la coda."""
    lr = verso == "LR"
    dim = {n: ((h, w) if lr else (w, h)) for n, (w, h) in nodi.items()}
    archi = [(a, b, ((e[1], e[0]) if lr and e else e)) for a, b, e in archi]
    ordine_in = {n: i for i, n in enumerate(nodi)}

    # 1. cicli: archi all'indietro in una visita in profondita'
    succ = {n: [] for n in nodi}
    for i, (a, b, _) in enumerate(archi):
        if a != b:
            succ[a].append((b, i))
    visita, invertiti = {}, set()

    def dfs(u):
        visita[u] = 0
        for v, i in succ[u]:
            if visita.get(v) == 0:
                invertiti.add(i)
            elif v not in visita:
                dfs(v)
        visita[u] = 1
    for n in nodi:
        if n not in visita:
            dfs(n)
    orientati = [(b, a, e) if i in invertiti else (a, b, e) for i, (a, b, e) in enumerate(archi)]

    # 2. strati: cammino piu' lungo; poi strati doppi (quelli dispari per etichette e nodi fittizi)
    livello = {n: 0 for n in nodi}
    cambiato = True
    while cambiato:
        cambiato = False
        for a, b, _ in orientati:
            if a != b and livello[b] < livello[a] + 1:
                livello[b] = livello[a] + 1
                cambiato = True
    if ultimi:
        massimo = max(livello.values())
        for n in ultimi:
            livello[n] = massimo
    rango = {n: 2 * livello[n] for n in nodi}
    catene = []                                   # per ogni arco: nodi dalla coda alla testa
    for i, (a, b, e) in enumerate(orientati):
        if a == b:
            catene.append(None)
            continue
        r_et = rango[b] - 1                       # l'etichetta sta subito prima della testa
        catena = [a]
        for r in range(rango[a] + 1, rango[b]):
            v = _Fittizio(i, r)
            rango[v] = r
            dim[v] = e if (e and r == r_et) else (0.0, 0.0)
            catena.append(v)
        catena.append(b)
        catene.append(catena)
    n_strati = max(rango.values()) + 1
    su = {n: [] for n in rango}                   # vicini nello strato sopra / sotto (con ripetizioni)
    giu = {n: [] for n in rango}
    for c in catene:
        for x, y in zip(c or [], (c or [])[1:]):
            giu[x].append(y)
            su[y].append(x)

    # 3. ordine negli strati
    strati = [[] for _ in range(n_strati)]
    for n in sorted(rango, key=lambda n: (rango[n], _chiave(n, ordine_in))):
        strati[rango[n]].append(n)
    for r in range(1, n_strati):                  # primo ordine: baricentro dei vicini sopra
        pos = {n: i for i, n in enumerate(strati[r - 1])}
        strati[r].sort(key=lambda n: (_media([pos[x] for x in su[n]], -1), _chiave(n, ordine_in)))
    migliore, incroci_min = [list(s) for s in strati], _incroci(strati, giu)
    for giro in range(16):
        giu_verso = giro % 2 == 0
        indici = range(1, n_strati) if giu_verso else range(n_strati - 2, -1, -1)
        for r in indici:
            rif = strati[r - 1] if giu_verso else strati[r + 1]
            vicini = su if giu_verso else giu
            pos = {n: i for i, n in enumerate(rif)}
            attuale = {n: i for i, n in enumerate(strati[r])}
            strati[r].sort(key=lambda n: (_media([pos[x] for x in vicini[n]], attuale[n]), attuale[n]))
        _scambi(strati, su, giu)
        c = _incroci(strati, giu)
        if c < incroci_min:
            migliore, incroci_min = [list(s) for s in strati], c
    strati = migliore

    # 4. posizioni orizzontali
    def distanza(a, b):
        fittizio = isinstance(a, _Fittizio) or isinstance(b, _Fittizio)
        return (dim[a][0] + dim[b][0]) / 2 + (SEP_FITTIZI if fittizio else sep_nodi)
    x = {}
    for s in strati:
        cur = 0.0
        for i, n in enumerate(s):
            cur = cur + (distanza(s[i - 1], n) if i else 0)
            x[n] = cur

    def peso(a, b):
        fa, fb = isinstance(a, _Fittizio), isinstance(b, _Fittizio)
        return 8.0 if fa and fb else (2.0 if fa or fb else 1.0)
    for giro in range(24):
        direzioni = ["su"] if giro % 3 == 0 else (["giu"] if giro % 3 == 1 else ["su", "giu"])
        ordine_strati = range(n_strati) if giro % 2 == 0 else range(n_strati - 1, -1, -1)
        for r in ordine_strati:
            s = strati[r]
            desiderati, pesi = [], []
            for n in s:
                vic = [(v, peso(n, v)) for d in direzioni for v in (su[n] if d == "su" else giu[n])]
                tot = sum(p for _, p in vic)
                desiderati.append(sum(x[v] * p for v, p in vic) / tot if tot else x[n])
                pesi.append(tot if tot else 0.05)
            minimi = [distanza(s[i], s[i + 1]) for i in range(len(s) - 1)]
            for n, v in zip(s, _isotonica(desiderati, pesi, minimi)):
                x[n] = v
    # 5. porte (punti di attacco sui lati, ordinati come i vicini) e archi dritti: i nodi fittizi
    # di un arco si allineano alla porta della testa (o della coda) se c'e' posto, cosi' l'arco
    # cambia colonna una volta sola, subito dopo la coda (o subito prima della testa)
    uscite, entrate = {}, {}
    for i, c in enumerate(catene):
        if c:
            uscite.setdefault(c[0], []).append((c[1], i))
            entrate.setdefault(c[-1], []).append((c[-2], i))
    posto = {n: (r, k) for r, s in enumerate(strati) for k, n in enumerate(s)}

    def calcola_porte():
        giu_, su_ = {}, {}
        for n, lista in uscite.items():
            for k, (_, i) in enumerate(sorted(lista, key=lambda t: (x[t[0]], t[1]))):
                giu_[(n, i)] = _porta(x[n], dim[n][0], k, len(lista))
        for n, lista in entrate.items():
            for k, (_, i) in enumerate(sorted(lista, key=lambda t: (x[t[0]], t[1]))):
                su_[(n, i)] = _porta(x[n], dim[n][0], k, len(lista))
        return giu_, su_

    def intervallo(v):
        """Posizioni possibili di v senza spostare i vicini nello strato."""
        r, k = posto[v]
        s = strati[r]
        lo = x[s[k - 1]] + distanza(s[k - 1], v) if k > 0 else -math.inf
        hi = x[s[k + 1]] - distanza(v, s[k + 1]) if k < len(s) - 1 else math.inf
        return min(lo, x[v]), max(hi, x[v])

    def raddrizza(c, x_coda, x_testa):
        """Nodi fittizi di una catena in tratti verticali, con il minimo numero di cambi di
        colonna: ogni tratto prende i nodi finche' hanno una posizione possibile in comune."""
        interni, tratti = c[1:-1], []
        inizio, lo, hi = 0, -math.inf, math.inf
        for j, v in enumerate(interni):
            a, b = intervallo(v)
            if max(lo, a) > min(hi, b) + 1e-9:
                tratti.append((inizio, j, lo, hi))
                inizio, lo, hi = j, a, b
            else:
                lo, hi = max(lo, a), min(hi, b)
        tratti.append((inizio, len(interni), lo, hi))
        prec = x_coda
        for k, (i0, i1, lo, hi) in enumerate(tratti):
            if len(tratti) == 1:
                preferiti = [x_testa, x_coda]
            elif k == 0:
                preferiti = [x_coda]
            elif k == len(tratti) - 1:
                preferiti = [x_testa, prec]
            else:
                preferiti = [prec]
            dentro = [p for p in preferiti if lo - 1e-9 <= p <= hi + 1e-9]
            xv = dentro[0] if dentro else min(max(preferiti[0], lo), hi)
            for v in interni[i0:i1]:
                x[v] = xv
            prec = xv
    for _ in range(3):
        porta_giu, porta_su = calcola_porte()
        for i, c in sorted(enumerate(catene), key=lambda ic: -len(ic[1] or [])):
            if c and len(c) >= 3:
                raddrizza(c, porta_giu[(c[0], i)], porta_su[(c[-1], i)])
    sinistra = min(x[n] - dim[n][0] / 2 for n in x)
    for n in x:
        x[n] -= sinistra
    porta_giu, porta_su = calcola_porte()

    def px_giu(n, i):
        return porta_giu.get((n, i), x[n])

    def px_su(n, i):
        return porta_su.get((n, i), x[n])
    # binari: ogni tratto orizzontale di un corridoio ha il suo; i tratti verso sinistra prendono i
    # binari piu' in alto partendo da quello che parte piu' a sinistra, quelli verso destra partendo
    # da quello che parte piu' a destra: cosi' i tratti che escono dallo stesso nodo non si incrociano
    tratti = {r: [] for r in range(n_strati)}      # corridoio sotto lo strato r: (x1, x2, arco, passo)
    for i, c in enumerate(catene):
        for j in range(len(c or []) - 1):
            x1, x2 = px_giu(c[j], i), px_su(c[j + 1], i)
            if abs(x1 - x2) > 1e-6:
                tratti[rango[c[j]]].append((x1, x2, i, j))
    binario, n_binari = {}, {}
    for r, lista in tratti.items():
        sinistra_ = sorted((t for t in lista if t[1] < t[0]), key=lambda t: (t[0], t[2]))
        destra_ = sorted((t for t in lista if t[1] > t[0]), key=lambda t: (-t[0], t[2]))
        for b, (_, _, i, j) in enumerate(sinistra_ + destra_):
            binario[(i, j)] = b
        n_binari[r] = len(lista)
    alto, basso, y = {}, {}, 0.0
    for r in range(n_strati):
        h = max((dim[n][1] for n in strati[r]), default=0.0)
        alto[r], basso[r] = y, y + h
        minimo = sep_strati / 2 if (r % 2 == 1 or (r + 1) % 2 == 1) else sep_strati
        y = basso[r] + max(minimo, (n_binari.get(r, 0) + 1) * PASSO_BINARI)
    altezza = basso[n_strati - 1]
    cy = {n: (alto[rango[n]] + dim[n][1] / 2 if allinea == "alto" else (alto[rango[n]] + basso[rango[n]]) / 2)
          for n in rango}

    # nodi finali raggiunti solo da archi dritti: salgono subito sotto la coda (se non urtano altri
    # nodi), invece di restare in fondo allo strato del nodo piu' alto
    if compatta:
        for n in nodi:
            lista = entrate.get(n, [])
            if rango[n] < 2 or n in uscite or not lista:
                continue
            ca = [catene[i] for _, i in lista]
            if any(len(c) != 3 or (i, 0) in binario or (i, 1) in binario for c, (_, i) in zip(ca, lista)):
                continue
            fondo_code = max(cy[c[0]] + dim[c[0]][1] / 2 for c in ca)
            h_et = max(dim[c[1]][1] for c in ca)
            nuovo_alto = fondo_code + sep_strati + h_et
            vecchio_alto = cy[n] - dim[n][1] / 2
            x0, x1 = x[n] - dim[n][0] / 2 - sep_nodi / 2, x[n] + dim[n][0] / 2 + sep_nodi / 2
            urta = any(m != n and x[m] + dim[m][0] / 2 > x0 and x[m] - dim[m][0] / 2 < x1
                       and cy[m] + dim[m][1] / 2 > nuovo_alto and cy[m] - dim[m][1] / 2 < vecchio_alto + dim[n][1]
                       for m in nodi if m not in [c[0] for c in ca])
            if nuovo_alto < vecchio_alto and not urta:
                cy[n] = nuovo_alto + dim[n][1] / 2
                for c in ca:
                    cy[c[1]] = fondo_code + sep_strati / 2 + h_et / 2
        altezza = max(cy[n] + dim[n][1] / 2 for n in nodi)

    def y_binario(r, b):
        inizio, fine = basso[r], alto[r + 1]
        return inizio + (fine - inizio) * (b + 1) / (n_binari[r] + 1)

    percorsi, etichette = [], []
    for i, c in enumerate(catene):
        a, b, e = orientati[i]
        if not c:
            percorsi.append([])
            etichette.append(None)
            continue
        punti = [(px_giu(c[0], i), cy[c[0]] + dim[c[0]][1] / 2)]
        for j in range(len(c) - 1):
            x1, x2 = px_giu(c[j], i), px_su(c[j + 1], i)
            if (i, j) in binario:
                yb = y_binario(rango[c[j]], binario[(i, j)])
                punti += [(x1, yb), (x2, yb)]
        punti.append((px_su(c[-1], i), cy[c[-1]] - dim[c[-1]][1] / 2))
        et = next(((x[v], cy[v]) for v in c[1:-1] if e and dim[v] == e and dim[v] != (0.0, 0.0)), None)
        punti, et = _senza_scalini(_semplifica(punti), et)
        if i in invertiti:
            punti = punti[::-1]
        percorsi.append(punti)
        etichette.append(et)

    centri = {n: (x[n], cy[n]) for n in nodi}
    larghezza = max(x[n] + dim[n][0] / 2 for n in x)
    if lr:
        centri = {n: (v, u) for n, (u, v) in centri.items()}
        percorsi = [[(v, u) for u, v in p] for p in percorsi]
        etichette = [(e[1], e[0]) if e else None for e in etichette]
        larghezza, altezza = altezza, larghezza
    return Disposizione(centri, percorsi, etichette, larghezza, altezza)


# ---------------------------------------------------------------------------------------------
# Funzioni di servizio
# ---------------------------------------------------------------------------------------------
def _chiave(n, ordine_in):
    if isinstance(n, _Fittizio):
        return (1, n.arco, n.strato)
    return (0, ordine_in[n], 0)


def _media(valori, altrimenti):
    return sum(valori) / len(valori) if valori else altrimenti


def _incroci(strati, giu) -> int:
    tot = 0
    for r in range(len(strati) - 1):
        pos = {n: i for i, n in enumerate(strati[r + 1])}
        coppie = [(i, pos[v]) for i, n in enumerate(strati[r]) for v in giu[n]]
        for k, (a1, b1) in enumerate(coppie):
            for a2, b2 in coppie[k + 1:]:
                if (a1 - a2) * (b1 - b2) < 0:
                    tot += 1
    return tot


def _scambi(strati, su, giu):
    """Scambia nodi vicini nello stesso strato finche' gli incroci diminuiscono."""
    def incroci_coppia(r, a, b):
        tot = 0
        for vicini, altro in ((su, r - 1), (giu, r + 1)):
            if 0 <= altro < len(strati):
                pos = {n: i for i, n in enumerate(strati[altro])}
                for pa in (pos[v] for v in vicini[a]):
                    for pb in (pos[v] for v in vicini[b]):
                        tot += pa > pb
        return tot
    migliorato = True
    while migliorato:
        migliorato = False
        for r, s in enumerate(strati):
            for i in range(len(s) - 1):
                if incroci_coppia(r, s[i + 1], s[i]) < incroci_coppia(r, s[i], s[i + 1]):
                    s[i], s[i + 1] = s[i + 1], s[i]
                    migliorato = True


def _isotonica(desiderati, pesi, minimi):
    """Posizioni piu' vicine possibile (minimi quadrati pesati) a `desiderati`, con
    x[i+1] - x[i] >= minimi[i]: regressione isotonica (pool adjacent violators)."""
    scarti = [0.0]
    for m in minimi:
        scarti.append(scarti[-1] + m)
    blocchi = []                                     # [valore, peso, quanti]
    for d, p, s in zip(desiderati, pesi, scarti):
        blocchi.append([d - s, p, 1])
        while len(blocchi) > 1 and blocchi[-2][0] > blocchi[-1][0]:
            v2, p2, n2 = blocchi.pop()
            v1, p1, n1 = blocchi.pop()
            blocchi.append([(v1 * p1 + v2 * p2) / (p1 + p2), p1 + p2, n1 + n2])
    out = []
    for v, _, n in blocchi:
        out += [v] * n
    return [v + s for v, s in zip(out, scarti)]


def _porta(cx, w, k, n):
    """Punto di attacco dell'arco k di n sul lato di un nodo largo w (centrato se n = 1)."""
    if n == 1 or w == 0:
        return cx
    usabile = min(w * 0.7, 0.22 * (n - 1))
    return cx - usabile / 2 + usabile * k / (n - 1)


def _senza_scalini(punti, et, eps=0.08):
    """Toglie gli scalini quasi invisibili (tratti orizzontali piu' corti di eps): il tratto
    verticale che segue si sposta sulla colonna di quello che precede; se e' l'ultimo, la punta
    scivola di poco lungo il lato del nodo. L'etichetta che stava sul tratto spostato lo segue."""
    p = [list(q) for q in punti]
    for i in range(len(p) - 2):
        (xa, ya), (xb, yb), (xc, yc) = p[i], p[i + 1], p[i + 2]
        if abs(ya - yb) < 1e-9 and 1e-9 < abs(xa - xb) < eps and abs(xb - xc) < 1e-9:
            if et and abs(et[0] - xb) < 1e-9 and min(yb, yc) - 1e-9 <= et[1] <= max(yb, yc) + 1e-9:
                et = (xa, et[1])
            p[i + 1][0] = p[i + 2][0] = xa
    return _semplifica([tuple(q) for q in p]), et


def _semplifica(punti):
    """Toglie i punti ripetuti e quelli in mezzo a un tratto dritto."""
    out = []
    for p in punti:
        if out and abs(p[0] - out[-1][0]) < 1e-6 and abs(p[1] - out[-1][1]) < 1e-6:
            continue
        out.append(p)
    i = 1
    while i < len(out) - 1:
        (x0, y0), (x1, y1), (x2, y2) = out[i - 1], out[i], out[i + 1]
        if (abs(x0 - x1) < 1e-6 and abs(x1 - x2) < 1e-6) or (abs(y0 - y1) < 1e-6 and abs(y1 - y2) < 1e-6):
            out.pop(i)
        else:
            i += 1
    return out
