"""Figure della struttura statica di FADE (Fig. 2, 3, 4a, 4b).

Tutto il contenuto viene dal modello del codice (modello_codice, basato su `ast`) e dall'analisi
dei file letti e scritti (percorsi): nessun nome di modulo, classe o file e' scritto nello script.
Package e class diagram sono disposti da stratificato.py; i call graph hanno una disposizione
propria a colonne (una colonna per profondita' di chiamata, riquadri allineati a sinistra).
"""
from __future__ import annotations

from pathlib import Path

import disegno as d
from modello_codice import Modello, chiamati, contenitore
from percorsi import Analisi, raggruppa
from stratificato import disponi

SEP_ETICHETTA = 0.06   # spazio tra l'etichetta e i nodi vicini


def _archi(t: d.Tela, disp, archi, tratteggio=True, punta="aperta"):
    for (a, b, testo), punti, et in zip(archi, disp.percorsi, disp.etichette):
        t.freccia(punti, punta=punta, tratteggio=tratteggio)
        if testo and et:
            d.etichetta(t, et[0], et[1], testo)


def _misura_et(testo):
    if not testo:
        return None
    w, h = d.misura_etichetta(testo)
    return w + SEP_ETICHETTA, h + SEP_ETICHETTA


# ---------------------------------------------------------------------------------------------
# Fig. 2 - package diagram
# ---------------------------------------------------------------------------------------------
def draw_package(out: Path, m: Modello, an: Analisi):
    """Package di src/ (cartelle) con i moduli, moduli alla radice di src/, import tra package e
    file letti, scritti o creati dal codice raggiungibile."""
    entry_mod = [m.unita[e].modulo for e in m.entry]
    per_cont = {}
    for mod in sorted(m.moduli):
        per_cont.setdefault(contenitore(m, mod), []).append(mod)

    # import tra contenitori diversi, nell'ordine delle istruzioni import
    importi = []
    for mod in entry_mod + sorted(m.moduli):
        for x in m.moduli[mod]["importa"]:
            a, b = contenitore(m, mod), contenitore(m, x)
            if a != b and (a, b) not in importi:
                importi.append((a, b))
    importati = {b for _, b in importi}
    radici = list(dict.fromkeys([contenitore(m, x) for x in entry_mod] + [c for c in per_cont if c not in importati]))
    contenitori = radici + list(dict.fromkeys(b for _, b in importi)) + [c for c in per_cont]
    contenitori = list(dict.fromkeys(contenitori))

    # file: un artefatto per gruppo di percorsi che possono indicare lo stesso file; i file della
    # stessa cartella usati dagli stessi contenitori nello stesso modo diventano un solo artefatto
    file_acc = [x for x in an.accessi if x.modo != "create"]
    rappr = raggruppa(x.percorso for x in file_acc)
    usi = {}                                        # file -> {(contenitore, modo)}
    for x in an.accessi:
        cont = contenitore(m, m.unita[x.uid].modulo)
        if x.modo == "create":                      # cartella creata: verso i file che contiene
            dentro = [q for q in dict.fromkeys(rappr.values()) if q.startswith(x.percorso + "/")]
            for q in dentro or [x.percorso + "/"]:
                usi.setdefault(q, set()).add((cont, "create"))
        else:
            usi.setdefault(rappr[x.percorso], set()).add((cont, x.modo))
    in_src, gruppi = {}, {}                        # cartelle di src/ senza codice; gruppi di file
    for p, u in usi.items():
        pezzi = p.split("/")
        if pezzi[0] == "src" and len(pezzi) == 3 and pezzi[1] not in per_cont:
            in_src.setdefault("src::" + pezzi[1], []).append((pezzi[2], u))
            continue
        cartella = p.rsplit("/", 1)[0] if "/" in p.rstrip("/") else ""
        gruppi.setdefault((cartella, frozenset(u)), []).append(p)

    nodi, disegna_nodo, archi = {}, {}, []
    for c in contenitori:
        if m.moduli.get(c, {}).get("package") == "":          # modulo alla radice di src/
            righe = [("«module»", "normal"), (f"src::{c}", "bold")] + \
                    ([("{entry point}", "normal")] if c in entry_mod else [])
            nodi[c] = d.misura_modulo(righe)
            disegna_nodo[c] = lambda t, x, y, w, h, r=righe: d.modulo(t, x, y, w, h, r)
        else:
            righe = [f"«module» {x}" + (" {entry point}" if x in entry_mod else "") for x in per_cont[c]]
            nodi[c] = d.misura_package(f"src::{c}", righe)
            disegna_nodo[c] = lambda t, x, y, w, h, n=f"src::{c}", r=righe: d.package(t, x, y, w, h, n, r)
    file_nodo = {}
    for nome, files in in_src.items():
        righe = [f"«artifact» {f}" for f, _ in files]
        nodi[nome] = d.misura_package(nome, righe)
        disegna_nodo[nome] = lambda t, x, y, w, h, n=nome, r=righe: d.package(t, x, y, w, h, n, r)
        for f, u in files:
            file_nodo[f"{nome}/{f}"] = (nome, u)
    for (cartella, u), files in gruppi.items():
        if len(files) == 1:
            righe = [files[0]]
        else:
            testo = f"{cartella}/" + ", ".join(f[len(cartella) + 1:] for f in files)
            righe = d.a_capo(testo, 52)
        if {modo for _, modo in u} == {"read"} and any("*" in f for f in files):
            trovati = sorted({q.name for f in files for q in m.radice.glob(f) if q.is_file()})
            if 0 < len(trovati) <= 6:
                righe += d.a_capo("(" + ", ".join(trovati) + ")", 52)
        nome = "file:" + "|".join(files)
        nodi[nome] = d.misura_artefatto(righe)
        disegna_nodo[nome] = lambda t, x, y, w, h, r=righe: d.artefatto(t, x, y, w, h, r)
        file_nodo[nome] = (nome, u)

    for a, b in importi:
        archi.append((a, b, "«import»"))
    per_coppia = {}
    for nome, u in file_nodo.values():
        for cont, modo in u:
            per_coppia.setdefault((cont, nome), set()).add(modo)
    ordine_modi = ["read", "write", "create"]
    for (cont, nome), modi in per_coppia.items():
        archi.append((cont, nome, " ".join(f"«{x}»" for x in ordine_modi if x in modi)))

    ultimi = [n for n in nodi if n not in contenitori]
    disp = disponi(nodi, [(a, b, _misura_et(e)) for a, b, e in archi], verso="LR", sep_nodi=0.32,
                   sep_strati=0.5, ultimi=ultimi)
    t = d.Tela(disp.larghezza, disp.altezza)
    for n, (x, y) in disp.centri.items():
        disegna_nodo[n](t, x, y, *nodi[n])
    _archi(t, disp, archi)
    t.salva(out / "f2_package.png")


# ---------------------------------------------------------------------------------------------
# Fig. 3 - class diagram
# ---------------------------------------------------------------------------------------------
def _firma(nome, parametri, classe_nome=None, larghezza_max=48):
    """Righe di un'operazione UML: "+ nome(a, b)"; "-" per i nomi privati (_x); __init__ col nome
    della classe. Le firme lunghe vanno a capo dopo una virgola, con rientro."""
    visibilita = "-" if nome.startswith("_") and not nome.startswith("__") else "+"
    mostrato = classe_nome if nome == "__init__" and classe_nome else nome
    righe, corrente = [], f"{visibilita} {mostrato}("
    for i, p in enumerate(parametri):
        pezzo = p + (", " if i < len(parametri) - 1 else "")
        if len(corrente) + len(pezzo) > larghezza_max and not corrente.endswith("("):
            righe.append(corrente.rstrip())
            corrente = "      "
        corrente += pezzo
    return righe + [corrente + ")"]


def draw_classi(out: Path, m: Modello):
    """Tutte le classi, con attributi e operazioni, e i moduli che le creano o che i loro metodi
    chiamano (con le funzioni di modulo). In grigio le operazioni non raggiungibili."""
    def nodo_di(uid):
        u = m.unita[uid]
        return ("classe", u.classe) if u.classe else ("modulo", u.modulo)

    archi = {}                                      # (da, a) -> (prima riga di chiamata, tipi)
    for (a, b), righe in sorted(m.chiamate.items(), key=lambda kv: min(kv[1])):
        na, nb = nodo_di(a), nodo_di(b)
        if na == nb or "classe" not in (na[0], nb[0]):
            continue
        tipo = "«create»" if m.unita[b].nome == "__init__" else "«call»"
        riga, tipi = archi.get((na, nb), (min(righe), set()))
        archi[(na, nb)] = (min(riga, min(righe)), tipi | {tipo})
    ordinati = sorted(archi, key=lambda k: archi[k][0])
    moduli = list(dict.fromkeys(n[1] for arco in ordinati for n in arco if n[0] == "modulo"))
    chiamanti = [n for n in dict.fromkeys(a for a, _ in ordinati)]
    ordine = list(dict.fromkeys(chiamanti + [b for _, b in ordinati]
                                + [("classe", c) for c in m.classi] + [("modulo", x) for x in moduli]))

    nodi, contenuto = {}, {}
    for n in ordine:
        if n[0] == "classe":
            c = m.classi[n[1]]
            ops = [(r, f"{c.modulo}.{c.nome}.{nome}" in m.raggiungibili) for nome, p in c.metodi
                   for r in _firma(nome, p, c.nome)]
            contenuto[n] = (c.nome, [f"+ {a}" for a in c.attributi], ops, None, False)
        else:
            funz = [u for u in m.unita.values() if u.modulo == n[1] and u.tipo == "funzione"]
            ops = [(r, u.uid in m.raggiungibili) for u in funz for r in _firma(u.nome, [a.arg for a in u.nodo.args.args])]
            if not ops and f"{n[1]}.__main__" in m.unita:
                ops = [("(nessuna operazione: logica nel blocco __main__)", True)]
            contenuto[n] = (n[1], [], ops, "«utility»", bool(funz))
        nome, attr, ops, stereo, _ = contenuto[n]
        nodi[n] = d.misura_classe(nome, attr, ops, stereo)
    lista = []
    for k in ordinati:
        tipi = archi[k][1]
        lista.append((k[0], k[1], "«create»" if "«create»" in tipi else "«call»"))
    disp = disponi(nodi, [(a, b, _misura_et(e)) for a, b, e in lista], verso="TB", sep_nodi=0.45,
                   sep_strati=0.45, allinea="alto", compatta=True)
    t = d.Tela(disp.larghezza, disp.altezza)
    for n, (x, y) in disp.centri.items():
        nome, attr, ops, stereo, sott = contenuto[n]
        d.classe(t, x, y, *nodi[n], nome, attr, ops, stereo, sottolinea=sott)
    _archi(t, disp, lista)
    t.salva(out / "f3_classi.png")


# ---------------------------------------------------------------------------------------------
# Call graph: colonne per profondita', riquadri allineati a sinistra
# ---------------------------------------------------------------------------------------------
PASSO = 0.37          # distanza verticale tra due nodi della stessa colonna
GAP_COLONNE = 0.75    # spazio tra una colonna e la successiva


def _profondita(m: Modello, radice: str, dentro=None) -> dict:
    """Unita' raggiungibili da `radice` (entro `dentro`, se dato) -> cammino piu' lungo dalla radice."""
    prof = {radice: 0}
    cambiato = True
    while cambiato:
        cambiato = False
        for (a, b) in m.chiamate:
            if a in prof and a != b and (dentro is None or b in dentro) and prof.get(b, -1) < prof[a] + 1 \
                    and prof[a] + 1 <= len(m.unita):
                prof[b] = prof[a] + 1
                cambiato = True
    return prof


def _separa(ys, minimo):
    """Sposta in basso i valori (gia' ordinati dall'alto) che distano meno di `minimo`."""
    out = []
    for y in ys:
        out.append(max(y, out[-1] + minimo) if out else y)
    return out


def _arco_canale(t: d.Tela, a, b, x_canale):
    """Arco da destra di `a` a sinistra di `b`: esce in orizzontale fino a x_canale (oltre il
    riquadro piu' largo della colonna di `a`) e da li' va dritto a `b`; cosi' non attraversa mai i
    riquadri della colonna di partenza. a, b = (cx, cy, w, h)."""
    p1 = (a[0] + a[2] / 2, a[1])
    p2 = (b[0] - b[2] / 2, b[1])
    punti = [p1, (x_canale, p1[1]), p2] if x_canale > p1[0] + 1e-6 else [p1, p2]
    t.freccia(punti, lw=0.9)


def draw_call_graph_main(out: Path, m: Modello):
    """Unita' raggiungibili dall'entry point principale: la colonna 1 nell'ordine delle righe di
    chiamata, le successive vicino alla media dei chiamanti."""
    radice = m.entry[0]
    prof = _profondita(m, radice)
    primo = [u for u in chiamati(m, radice) if prof.get(u) == 1]
    y = {u: i * PASSO for i, u in enumerate(primo)}
    y[radice] = (y[primo[0]] + y[primo[-1]]) / 2 if primo else 0.0
    for livello in range(2, max(prof.values()) + 1):
        desiderati = []
        for u in (u for u in prof if prof[u] == livello):
            padri = [(y[a], min(r)) for (a, b), r in m.chiamate.items() if b == u and a in y and a != b]
            desiderati.append((sum(p for p, _ in padri) / len(padri), min(r for _, r in padri), u))
        desiderati.sort()
        for (_, _, u), v in zip(desiderati, _separa([p for p, _, _ in desiderati], PASSO)):
            y[u] = v
    _disegna_colonne(out / "f4a_call_graph_main.png", m, prof, y, {u: m.unita[u].etichetta for u in prof},
                     {u: "entry" if u == radice else "normale" for u in prof}, {u: None for u in prof}, {})


def _disegna_colonne(png, m, colonna, y, etichetta, stile, gruppo_di, riquadri):
    """Disegna nodi in colonne allineate a sinistra (colonna[u], y[u]) con gli archi di chiamata.
    Ogni gruppo (gruppo_di[u]) ha colonne proprie; riquadri: gruppo -> (titolo, y0, y1), riquadro
    tratteggiato dietro ai nodi del gruppo, largo fino alla sua ultima colonna."""
    dim = {u: d.misura_nodo(etichetta[u], stile[u]) for u in colonna}
    margine = 0.25 if riquadri else 0.0
    sinistra, fine = {}, {}
    for g in dict.fromkeys(gruppo_di.values()):
        x = margine
        membri = [u for u in colonna if gruppo_di[u] == g]
        for c in range(max(colonna[u] for u in membri) + 1):
            sinistra[(g, c)] = x
            larga = max((dim[u][0] for u in membri if colonna[u] == c), default=0.0)
            fine[(g, c)] = x + larga
            x += larga + GAP_COLONNE
        fine[g] = x - GAP_COLONNE + margine
    larghezza = max(fine[g] for g in dict.fromkeys(gruppo_di.values()))
    ymin = min(y.values()) - (0.55 if riquadri else 0.2)
    altezza = max(y.values()) - ymin + 0.3
    t = d.Tela(larghezza, altezza)
    box = {u: (sinistra[(gruppo_di[u], colonna[u])] + dim[u][0] / 2, y[u] - ymin, *dim[u]) for u in colonna}
    for g, (testo, y0, y1) in riquadri.items():
        d.gruppo(t, 0.0, y0 - ymin, fine[g], y1 - ymin, testo)
    for u, (cx, cy, w, h) in box.items():
        d.nodo(t, cx, cy, w, h, etichetta[u], stile[u])
    for (a, b) in sorted(m.chiamate):
        if a in box and b in box:
            if a == b:                              # ricorsione: anello sopra il nodo
                cx, cy, w, h = box[a]
                xr = cx + w / 2 - 0.2
                t.freccia([(xr, cy - h / 2), (xr, cy - h / 2 - 0.12), (xr - 0.22, cy - h / 2 - 0.12),
                           (xr - 0.22, cy - h / 2)], lw=0.9)
            else:
                ga = gruppo_di[a]
                avanti = gruppo_di[b] == ga and colonna[b] > colonna[a]
                canale = fine[(ga, colonna[a])] + 0.15 if avanti else box[a][0] + box[a][2] / 2
                _arco_canale(t, box[a], box[b], canale)
    t.salva(png)


def draw_call_graph_altri(out: Path, m: Modello):
    """Unita' degli altri entry point e unita' non raggiungibili (tratteggiate), raggruppate per
    classe o file; in grigio le unita' dell'entry principale chiamate da queste."""
    principale = m.raggiungibili_da[m.entry[0]]
    altri = set().union(*(m.raggiungibili_da[e] for e in m.entry[1:])) - principale if m.entry[1:] else set()
    morte = {u for u in m.unita if u not in m.raggiungibili}
    mostrate = altri | morte
    mostrate |= {b for (a, b) in m.chiamate if a in mostrate}

    def gruppo_di(u):
        x = m.unita[u]
        return x.classe if x.classe else f"{x.modulo}.py"

    def stile(u):
        if u in m.entry:
            return "entry"
        if u in morte:
            return "morta"
        return "grigio" if u in principale else "normale"

    def etichetta(u):
        x = m.unita[u]
        return f"{x.padre.nome} › {x.nome}" if x.tipo == "annidata" else x.nome

    gruppi = {}
    for u in sorted(mostrate, key=lambda u: (m.unita[u].modulo, m.unita[u].nodo.lineno)):
        gruppi.setdefault(gruppo_di(u), []).append(u)
    ordine = sorted(gruppi, key=lambda g: (not any(u in altri or u in m.entry for u in gruppi[g]), g))

    # dentro ogni gruppo: colonne per profondita' (chiamanti a sinistra, chiamati a destra); in ogni
    # colonna i nodi sono ordinati per posizione media dei chiamanti, per ridurre gli incroci
    colonna, y, riquadri, y_top = {}, {}, {}, 0.0
    for g in ordine:
        membri = gruppi[g]
        prof = {u: 0 for u in membri}
        for _ in membri:
            for (a, b) in m.chiamate:
                if a in prof and b in prof and a != b:
                    prof[b] = max(prof[b], prof[a] + 1)
        # un nodo che nessuno chiama va nella colonna subito prima del suo chiamato piu' vicino:
        # cosi' nessun arco salta una colonna (passerebbe sopra i riquadri di quella intermedia)
        for u in membri:
            ha_chiamanti = any(b == u and a in prof and a != b for (a, b) in m.chiamate)
            chiamati_g = [prof[b] for (a, b) in m.chiamate if a == u and b in prof and a != b]
            if not ha_chiamanti and chiamati_g:
                prof[u] = min(chiamati_g) - 1
        base = min(prof.values())
        colonne, indice = {}, {}
        for c in sorted(set(prof.values())):
            membri_c = [u for u in membri if prof[u] == c]

            def baricentro(u):
                padri = [indice[a] for (a, b) in m.chiamate if b == u and a in indice]
                return sum(padri) / len(padri) if padri else m.unita[u].nodo.lineno
            membri_c.sort(key=baricentro)
            colonne[c] = membri_c
            indice.update({u: i for i, u in enumerate(membri_c)})
        righe = max(len(c) for c in colonne.values())
        for c, membri_c in colonne.items():
            scarto = (righe - len(membri_c)) * PASSO / 2          # colonne piu' corte centrate
            for i, u in enumerate(membri_c):
                colonna[u] = c - base
                y[u] = y_top + 0.5 + i * PASSO + scarto
        y_fondo = y_top + 0.5 + (righe - 1) * PASSO + 0.3
        riquadri[g] = (g, y_top, y_fondo)
        y_top = y_fondo + 0.2
    _disegna_colonne(out / "f4b_call_graph_altri.png", m, colonna, y, {u: etichetta(u) for u in colonna},
                     {u: stile(u) for u in colonna}, {u: gruppo_di(u) for u in colonna}, riquadri)
