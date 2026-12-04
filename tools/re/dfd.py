"""Data flow diagram di livello 1 (Fig. 6), ricavato dal codice.

- Processi: i package di src/ (e i moduli alla radice di src/) che gli entry point usano; ogni
  processo indica dove sta nel codice (file e righe delle funzioni usate). I numeri seguono l'ordine
  di lettura della figura.
- Entita' esterna "Utente": chi risponde agli input() del programma.
- Archivi: i file letti e scritti (percorsi.py), uniti quando due percorsi possono indicare lo stesso
  file; cosi' i risultati scritti da un entry point e letti dall'altro diventano lo stesso archivio.
- Flussi tra processi: si seguono le variabili nel corpo di ogni entry point (analisi delle
  definizioni che raggiungono ogni uso): se il valore restituito da una chiamata, o un dato derivato
  da esso, viene passato come argomento a un'altra chiamata, c'e' un flusso dal primo processo al
  secondo, con il nome della variabile in cui il dato e' nato. Le condizioni di if e while e le
  chiavi (x[k], chiavi di dict.items()) non sono flussi di dati; per i dizionari con chiavi costanti
  si segue il singolo campo (d['data'] porta solo il dato messo in 'data').
- Flussi con gli archivi: dall'operazione di lettura o scrittura, con la variabile letta o scritta.
"""
from __future__ import annotations

import ast
from pathlib import Path

import disegno as d
from modello_codice import Modello, contenitore, corpo_entry
from percorsi import Analisi, e_input, operazione_file, raggruppa
from stratificato import disponi

MUTATORI = {"append", "extend", "update", "add", "insert", "setdefault", "appendleft"}
UTENTE = ("utente", "Utente")


class _Flussi:
    """Interpretazione astratta del corpo di un entry point: variabile -> insieme di
    (origine, nome della variabile in cui il dato e' nato, campo del dizionario o None)."""

    def __init__(self, m: Modello, corpo_uid: str):
        self.m, self.uid = m, corpo_uid
        self.proc = ("proc", contenitore(m, m.unita[corpo_uid].modulo))
        self.flussi = []            # (origine, destinazione, etichetta)
        self.unita = {self.proc: [corpo_uid]}   # processo -> unita' di codice usate
        self.ordine = [self.proc]   # processi nell'ordine di prima chiamata
        self.esegui(m.unita[corpo_uid].nodo.body, {})

    # -- espressioni
    def origini(self, e, stato) -> set:
        if e is None:
            return set()
        if isinstance(e, ast.Name):
            return set(stato.get(e.id, ()))
        if isinstance(e, ast.Call):
            return self._chiamata(e, stato)
        if isinstance(e, ast.Subscript):
            o = self.origini(e.value, stato)
            k = e.slice.value if isinstance(e.slice, ast.Constant) else None
            if k is not None and any(c == k for _, _, c in o):   # campo noto di un dizionario
                return {(x, n, None) for x, n, c in o if c in (k, None)}
            return o                                              # elemento di un contenitore: tiene i campi
        if isinstance(e, (ast.Attribute, ast.Starred)):
            return self.origini(e.value, stato)
        if isinstance(e, ast.IfExp):
            return self.origini(e.body, stato) | self.origini(e.orelse, stato)
        if isinstance(e, ast.Dict):
            out = set()
            for k, v in zip(e.keys, e.values):
                campo = k.value if isinstance(k, ast.Constant) else None
                out |= {(x, n, c if c is not None or campo is None else campo) for x, n, c in self.origini(v, stato)}
            return out
        if isinstance(e, (ast.List, ast.Tuple, ast.Set)):
            return set().union(*(self.origini(v, stato) for v in e.elts)) if e.elts else set()
        if isinstance(e, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            locale = dict(stato)
            for g in e.generators:
                self._lega_ciclo(g.target, g.iter, locale)
            return self.origini(e.value if isinstance(e, ast.DictComp) else e.elt, locale)
        if isinstance(e, ast.JoinedStr):
            return set().union(*(self.origini(v.value, stato) for v in e.values
                                 if isinstance(v, ast.FormattedValue))) if e.values else set()
        if isinstance(e, (ast.BinOp, ast.BoolOp, ast.UnaryOp, ast.Compare)):
            figli = [c for c in ast.iter_child_nodes(e) if isinstance(c, ast.expr)]
            return set().union(*(self.origini(c, stato) for c in figli)) if figli else set()
        return set()

    def _chiamata(self, c, stato) -> set:
        if e_input(c):
            return {(UTENTE, None, None)}
        argomenti = list(c.args) + [k.value for k in c.keywords]
        op = operazione_file(c)
        if op:                                   # lettura/scrittura fatta dal corpo dell'entry point
            modo, percorso, dato = op
            if modo == "write" and dato is not None:
                self._consuma(self.proc, [dato], stato)
            return {(self.proc, None, None)}
        chiamato = self.m.risolte.get(id(c))
        if chiamato:
            u = self.m.unita[chiamato]
            dest = ("proc", contenitore(self.m, u.modulo))
            if dest != self.proc:
                if chiamato not in self.unita.setdefault(dest, []):
                    self.unita[dest].append(chiamato)
                if dest not in self.ordine:
                    self.ordine.append(dest)
                self._consuma(dest, argomenti, stato)
                return {(dest, None, None)}
            interne = [self.origini(a, stato) for a in argomenti]   # funzione dello stesso processo
            return set().union({(self.proc, None, None)}, *interne)
        # funzione di libreria: il risultato deriva dagli argomenti e dall'oggetto su cui e' chiamata
        base = [c.func.value] if isinstance(c.func, ast.Attribute) else []
        return set().union(*(self.origini(a, stato) for a in base + argomenti)) if base + argomenti else set()

    def _consuma(self, dest, argomenti, stato):
        for a in argomenti:
            for origine, nome, _ in self.origini(a, stato):
                if origine != dest:
                    self.flussi.append((origine, dest, nome))

    # -- istruzioni
    @staticmethod
    def _con_nome(origini, nome):
        return {(o, n if n is not None else nome, c) for o, n, c in origini}

    def _lega_ciclo(self, bersaglio, iterato, stato):
        """Variabili di un for: in `for k, v in d.items()` la chiave k non porta dati."""
        o = self.origini(iterato, stato)
        coppia = isinstance(bersaglio, ast.Tuple) and len(bersaglio.elts) == 2
        if (coppia and isinstance(iterato, ast.Call) and isinstance(iterato.func, ast.Attribute)
                and iterato.func.attr == "items"):
            chiave, valore = bersaglio.elts
            for n in ast.walk(chiave):
                if isinstance(n, ast.Name):
                    stato[n.id] = set()
            bersaglio = valore
        for n in ast.walk(bersaglio):
            if isinstance(n, ast.Name):
                stato[n.id] = o

    def esegui(self, stmts, stato):
        """Esegue la lista di istruzioni; restituisce lo stato finale o None se il ramo termina."""
        for s in stmts:
            stato = self.istruzione(s, stato)
            if stato is None:
                return None
        return stato

    def istruzione(self, s, stato):
        if isinstance(s, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            bersagli = s.targets if isinstance(s, ast.Assign) else [s.target]
            o = self.origini(s.value, stato) if s.value is not None else set()
            for t in bersagli:
                for n in (t.elts if isinstance(t, (ast.Tuple, ast.List)) else [t]):
                    base = n
                    while isinstance(base, (ast.Subscript, ast.Attribute, ast.Starred)):
                        base = base.value
                    if not isinstance(base, ast.Name):
                        continue
                    valore = self._con_nome(o, base.id)
                    if base is n and not isinstance(s, ast.AugAssign):
                        stato[base.id] = valore                       # x = ...
                    else:
                        stato[base.id] = set(stato.get(base.id, ())) | valore   # x[k] = ..., x += ...
            return stato
        if isinstance(s, ast.Expr):
            c = s.value
            o = self.origini(c, stato)
            if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr in MUTATORI:
                base = c.func.value                    # x.append(v), anche x[k].append(v)
                while isinstance(base, (ast.Subscript, ast.Attribute)):
                    base = base.value
                if isinstance(base, ast.Name):
                    stato[base.id] = set(stato.get(base.id, ())) | o
            if isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id in ("exit", "quit"):
                return None
            return stato
        if isinstance(s, ast.If):
            self.origini(s.test, stato)               # le chiamate nella condizione restano flussi
            uscite = [self.esegui(s.body, dict(stato)), self.esegui(s.orelse, dict(stato))]
            return self._unisci([u for u in uscite if u is not None])
        if isinstance(s, (ast.For, ast.AsyncFor, ast.While)):
            prima = dict(stato)
            if isinstance(s, ast.While):
                self.origini(s.test, stato)
            for _ in range(2):                         # due giri: i dati prodotti in un giro arrivano al successivo
                if not isinstance(s, ast.While):
                    self._lega_ciclo(s.target, s.iter, stato)
                dopo = self.esegui(s.body, dict(stato))
                stato = self._unisci([prima, dopo] if dopo is not None else [prima]) or prima
            return stato
        if isinstance(s, ast.Try):
            dopo = self.esegui(s.body, dict(stato))
            partenza = self._unisci([stato] + ([dopo] if dopo else []))
            uscite = [dopo] + [self.esegui(h.body, dict(partenza)) for h in s.handlers]
            fine = self._unisci([u for u in uscite if u is not None])
            return self.esegui(s.finalbody, fine) if fine is not None else None
        if isinstance(s, (ast.With, ast.AsyncWith)):
            for item in s.items:
                o = self.origini(item.context_expr, stato)
                if isinstance(item.optional_vars, ast.Name):
                    stato[item.optional_vars.id] = o
            return self.esegui(s.body, stato)
        if isinstance(s, (ast.Return, ast.Raise)):
            if isinstance(s, ast.Return):
                self.origini(s.value, stato)
            return None
        if isinstance(s, (ast.Continue, ast.Break)):   # il ramo non arriva alle istruzioni che seguono
            return None
        return stato

    @staticmethod
    def _unisci(stati):
        if not stati:
            return None
        out = {}
        for st in stati:
            for k, v in st.items():
                out[k] = set(out.get(k, ())) | set(v)
        return out


def _riferimenti(m: Modello, uids) -> list[str]:
    """Dove sta nel codice un processo: per ogni file, dalla prima all'ultima riga delle unita'
    usate (file.py:L24-L290)."""
    per_file = {}
    for uid in uids:
        u = m.unita[uid]
        per_file.setdefault(m.moduli[u.modulo]["path"].split("/")[-1], []).append(u.nodo)
    righe = []
    for f, nodi in per_file.items():
        a, b = min(n.lineno for n in nodi), max(n.end_lineno for n in nodi)
        righe.append(f"{f}:L{a}" + (f"–L{b}" if b != a else ""))
    return righe


def draw_dfd(out: Path, m: Modello, an: Analisi):
    flussi, unita, ordine = [], {}, []
    for e in m.entry:
        f = _Flussi(m, corpo_entry(m, e))
        flussi += f.flussi
        for p, uids in f.unita.items():
            unita.setdefault(p, [])
            unita[p] += [x for x in uids if x not in unita[p]]
        ordine += [p for p in f.ordine if p not in ordine]

    # archivi e flussi con gli archivi (dall'analisi dei file)
    file_acc = [a for a in an.accessi if a.modo != "create"]
    rappr = raggruppa(a.percorso for a in file_acc)
    archivi = list(dict.fromkeys(rappr[a.percorso] for a in file_acc))
    for a in file_acc:
        p = ("proc", contenitore(m, m.unita[a.uid].modulo))
        if p not in ordine:
            ordine.append(p)
        if a.uid not in unita.setdefault(p, []):
            unita[p].append(a.uid)
        s = ("store", rappr[a.percorso])
        flussi.append((s, p, a.dato) if a.modo == "read" else (p, s, a.dato))
    for i in an.input:                       # input chiesti fuori dagli entry point
        p = ("proc", contenitore(m, m.unita[i.uid].modulo))
        if i.catena and (UTENTE, p, None) not in flussi:
            flussi.append((UTENTE, p, None))

    # nodi: utente, processi nell'ordine di prima chiamata, archivi nell'ordine di accesso
    nodi, disegna_nodo = {}, {}
    if any(UTENTE in (a, b) for a, b, _ in flussi):
        nodi[UTENTE] = d.misura_entita(UTENTE[1])
        disegna_nodo[UTENTE] = lambda t, x, y, w, h, _n: d.entita(t, x, y, w, h, UTENTE[1])
    for p in ordine:
        titolo = p[1] + (".py" if m.moduli.get(p[1], {}).get("package") == "" else "")
        rif = _riferimenti(m, unita.get(p, []))
        nodi[p] = d.misura_processo(titolo, rif)
        disegna_nodo[p] = lambda t, x, y, w, h, n, ti=titolo, r=rif: d.processo(t, x, y, w, h, n, ti, r)
    for s in archivi:
        nodi[("store", s)] = d.misura_archivio("D1", s)
        disegna_nodo[("store", s)] = lambda t, x, y, w, h, n, s=s: d.archivio(t, x, y, w, h, n, s)

    # un flusso per coppia di nodi, con i nomi dei dati; ordine fisso (gli insiemi di Python non
    # hanno un ordine stabile tra un'esecuzione e l'altra)
    posizione = {n: i for i, n in enumerate(nodi)}
    etichette = {}
    for a, b, nome in sorted(set(flussi), key=lambda f: (posizione[f[0]], posizione[f[1]], f[2] or "")):
        if a != b:
            etichette.setdefault((a, b), [])
            if nome and nome not in etichette[(a, b)]:
                etichette[(a, b)].append(nome)
    archi = [(a, b, "\n".join(d.a_capo(", ".join(nomi), 28)) if nomi else "") for (a, b), nomi in etichette.items()]

    def misura(testo):
        if not testo:
            return None
        w, h = d.misura_etichetta(testo)
        return w + 0.06, h + 0.06

    disp = disponi(nodi, [(a, b, misura(e)) for a, b, e in archi], verso="TB", sep_nodi=0.45, sep_strati=0.3)
    # numeri in ordine di lettura: processi 1, 2, ... e archivi D1, D2, ... dall'alto a sinistra
    lettura = sorted(nodi, key=lambda n: (round(disp.centri[n][1], 2), disp.centri[n][0]))
    numero = {n: str(i + 1) for i, n in enumerate(x for x in lettura if x[0] == "proc")}
    numero |= {n: f"D{i + 1}" for i, n in enumerate(x for x in lettura if x[0] == "store")}
    t = d.Tela(disp.larghezza, disp.altezza)
    for n, (x, y) in disp.centri.items():
        disegna_nodo[n](t, x, y, *nodi[n], numero.get(n))
    for (a, b, testo), punti, et in zip(archi, disp.percorsi, disp.etichette):
        t.freccia(punti)
        if testo and et:
            d.etichetta(t, et[0], et[1], testo)
    t.salva(out / "f6_dfd.png")
