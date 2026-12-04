"""Activity diagram di un entry point, ricavato dal suo albero sintattico (Fig. 5a, 5b).

Il flusso di controllo viene dal codice: if/elif/else diventano nodi di decisione con le condizioni
come guardie, for e while diventano cicli, try/except un ramo per ogni eccezione gestita,
raise/return/exit() un nodo finale, continue e break archi verso l'inizio o l'uscita del ciclo.
Le azioni riportano le istruzioni del codice (stringhe lunghe accorciate), raggruppate in blocchi
consecutivi.

Per leggibilita' si tralasciano le istruzioni che non cambiano il risultato del programma:
- print e logging (solo messaggi a console);
- l'inizializzazione di contenitori vuoti (x = [], x = {});
- la costruzione dei percorsi dei file (os.path.join, Path / 'x', f-string con .csv ...): i file
  compaiono come nodi oggetto accanto all'azione che li legge o li scrive;
- gli assegnamenti di variabili usate solo da istruzioni tralasciate (es. calcoli stampati e basta).
Un ramo o un ciclo che resta vuoto sparisce. If, cicli e try che non contengono chiamate a unita' del
progetto, accessi ai file, input, uscite o continue/break (puro calcolo sui dati) diventano una sola
riga, con l'intestazione e, sotto, le variabili prodotte che servono dopo: `for d in xs: …` `# risultati`.
Rami if/elif che chiamano metodi diversi dello stesso oggetto (dispatch) diventano un'unica azione.
"""
from __future__ import annotations

import ast
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import disegno as d
from modello_codice import Modello, _figli_diretti
from percorsi import Analisi, e_input, operazione_file, raggruppa

MUTATORI = {"append", "extend", "update", "add", "insert", "setdefault", "appendleft"}
USCITE = {"exit", "sys.exit", "quit", "os._exit"}
LARGHEZZA = 56   # caratteri massimi per riga di codice in un'azione (poi va a capo)


# ---------------------------------------------------------------------------------------------
# Rappresentazione intermedia del flusso
# ---------------------------------------------------------------------------------------------
@dataclass
class Semplice:
    stmt: ast.stmt
    testo: list = None          # righe da mostrare (None: si ricavano dallo stmt)


@dataclass
class Se:
    rami: list                  # [(guardia, [elementi])]
    altrimenti: list | None
    nodo: ast.stmt = field(repr=False, default=None)


@dataclass
class Ciclo:
    intestazione: str
    corpo: list
    usi: ast.AST = field(repr=False, default=None)   # espressione iterata (o condizione del while)
    nodo: ast.stmt = field(repr=False, default=None)


@dataclass
class Prova:
    corpo: list
    gestori: list               # [(guardia, [elementi])]
    nodo: ast.stmt = field(repr=False, default=None)


@dataclass
class Fine:
    stmt: ast.stmt


@dataclass
class Salto:
    tipo: str                   # "continue" o "break"


def _nome(f) -> str:
    pezzi = []
    while isinstance(f, ast.Attribute):
        pezzi.append(f.attr)
        f = f.value
    if isinstance(f, ast.Name):
        pezzi.append(f.id)
    return ".".join(reversed(pezzi))


def _chiamate(nodo):
    return [n for n in _figli_diretti([nodo]) if isinstance(n, ast.Call)]


def _base(t):
    """Variabile di base di un bersaglio: x per x, x[k], x.a, x[k].a."""
    while isinstance(t, (ast.Subscript, ast.Attribute, ast.Starred)):
        t = t.value
    return t.id if isinstance(t, ast.Name) else None


def _usi(nodo) -> Counter:
    return Counter(n.id for n in ast.walk(nodo) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load))


# ---------------------------------------------------------------------------------------------
# Costruzione e semplificazione
# ---------------------------------------------------------------------------------------------
class Attivita:
    def __init__(self, m: Modello, an: Analisi, corpo_uid: str):
        self.m, self.an, self.uid = m, an, corpo_uid
        self.u = m.unita[corpo_uid]
        self.percorsi = self._variabili_percorso()
        self.albero = self._semplifica(self._converti(self.u.nodo.body))
        self._usi_totali = Counter()
        self._conta(self.albero, self._usi_totali)
        self.albero = self._raggruppa(self._collassa(self.albero))

    # -- classificazione delle istruzioni
    def _e_percorso(self, e) -> bool:
        """True se l'espressione costruisce il percorso di un file."""
        if isinstance(e, ast.Name):
            return e.id in self.percorsi or e.id == "__file__"
        if isinstance(e, ast.Attribute):
            return e.attr == "parent" or self._e_percorso(e.value)
        if isinstance(e, ast.BinOp) and isinstance(e.op, ast.Div):
            return self._e_percorso(e.left)
        if isinstance(e, ast.JoinedStr):
            ultimo = e.values[-1] if e.values else None
            return isinstance(ultimo, ast.Constant) and re.search(r"\.[A-Za-z0-9]{2,5}$", str(ultimo.value)) is not None
        if isinstance(e, ast.Constant) and isinstance(e.value, str):
            return re.search(r"\.[A-Za-z0-9]{2,5}$", e.value) is not None and " " not in e.value
        if isinstance(e, ast.Call):
            nome = _nome(e.func)
            if nome.startswith("os.path.") or nome in ("Path", "pathlib.Path"):
                return True
            if isinstance(e.func, ast.Attribute) and e.func.attr in ("resolve", "absolute", "glob", "joinpath"):
                return self._e_percorso(e.func.value)
            if nome in ("str", "list", "sorted") and e.args:
                return self._e_percorso(e.args[0])
        return False

    def _variabili_percorso(self) -> set:
        """Variabili (dell'unita' e costanti di modulo) che contengono percorsi di file."""
        self.percorsi = set()
        assegnamenti = [n for n in self.m.moduli[self.u.modulo]["albero"].body if isinstance(n, ast.Assign)]
        assegnamenti += [n for n in _figli_diretti(self.u.nodo.body) if isinstance(n, ast.Assign)]
        cambiato = True
        while cambiato:
            cambiato = False
            for n in assegnamenti:
                for t in n.targets:
                    if isinstance(t, ast.Name) and t.id not in self.percorsi and self._e_percorso(n.value):
                        self.percorsi.add(t.id)
                        cambiato = True
        return self.percorsi

    def _e_seme(self, nodo) -> bool:
        """Istruzioni che non si tralasciano mai: chiamate a unita' del progetto, file, input, uscite."""
        for c in _chiamate(nodo):
            if id(c) in self.m.risolte or operazione_file(c) or e_input(c) or _nome(c.func) in USCITE:
                return True
        return False

    @staticmethod
    def _e_messaggio(s) -> bool:
        if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call):
            nome = _nome(s.value.func)
            return nome == "print" or nome.split(".")[0] in ("logging", "logger", "log", "warnings") \
                or ".logger." in f".{nome}."
        return False

    @staticmethod
    def _e_vuoto(s) -> bool:
        if isinstance(s, ast.Assign):
            v = s.value
            if isinstance(v, (ast.List, ast.Dict, ast.Set, ast.Tuple)):
                return not (v.keys if isinstance(v, ast.Dict) else v.elts)
            return isinstance(v, ast.Call) and _nome(v.func) in ("list", "dict", "set", "tuple") and not v.args
        return False

    def _definisce(self, s) -> set | None:
        """Variabili definite da un'istruzione eliminabile; None se l'istruzione non e' eliminabile."""
        if self._e_seme(s):
            return None
        if isinstance(s, ast.Assign):
            nomi = set()
            for t in s.targets:
                for x in ([t] if not isinstance(t, (ast.Tuple, ast.List)) else t.elts):
                    b = _base(x)
                    if b:
                        nomi.add(b)
            return nomi or None
        if isinstance(s, (ast.AugAssign, ast.AnnAssign)):
            b = _base(s.target)
            return {b} if b else None
        if (isinstance(s, ast.Expr) and isinstance(s.value, ast.Call) and isinstance(s.value.func, ast.Attribute)
                and s.value.func.attr in MUTATORI):
            b = _base(s.value.func.value)
            return {b} if b else None
        return None

    # -- conversione dell'albero sintattico
    def _converti(self, stmts) -> list:
        out = []
        for s in stmts:
            if isinstance(s, ast.If):
                rami, cur = [], s
                while True:
                    rami.append((ast.unparse(cur.test), self._converti(cur.body)))
                    if len(cur.orelse) == 1 and isinstance(cur.orelse[0], ast.If):
                        cur = cur.orelse[0]
                        continue
                    break
                out.append(Se(rami, self._converti(cur.orelse) if cur.orelse else None, s))
            elif isinstance(s, (ast.For, ast.AsyncFor)):
                out.append(Ciclo(f"for {ast.unparse(s.target)} in {ast.unparse(s.iter)}", self._converti(s.body), s.iter, s))
                out += self._converti(s.orelse)
            elif isinstance(s, ast.While):
                out.append(Ciclo(f"while {ast.unparse(s.test)}", self._converti(s.body), s.test, s))
                out += self._converti(s.orelse)
            elif isinstance(s, ast.Try) or type(s).__name__ == "TryStar":
                gestori = [(f"except {ast.unparse(h.type)}" if h.type else "except", self._converti(h.body))
                           for h in s.handlers]
                out.append(Prova(self._converti(s.body), gestori, s))
                out += self._converti(s.orelse) + self._converti(s.finalbody)
            elif isinstance(s, (ast.With, ast.AsyncWith)):
                testa = "with " + ", ".join(ast.unparse(i) for i in s.items)
                out.append(Semplice(s, [testa]))
                out += self._converti(s.body)
            elif isinstance(s, (ast.Raise, ast.Return)):
                out.append(Fine(s))
            elif isinstance(s, ast.Expr) and isinstance(s.value, ast.Call) and _nome(s.value.func) in USCITE:
                out.append(Fine(s))
            elif isinstance(s, (ast.Continue, ast.Break)):
                out.append(Salto("continue" if isinstance(s, ast.Continue) else "break"))
            elif isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom,
                                ast.Global, ast.Nonlocal, ast.Pass)):
                continue
            elif isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant):
                continue                                    # docstring
            elif self._e_messaggio(s) or self._e_vuoto(s):
                continue
            elif isinstance(s, ast.Assign) and self._e_percorso(s.value) and not self._e_seme(s):
                continue                                    # costruzione di un percorso
            else:
                out.append(Semplice(s))
        return out

    def _semplifica(self, albero) -> list:
        """Toglie gli assegnamenti usati solo da istruzioni tralasciate e i rami/cicli rimasti vuoti."""
        while True:
            usi = Counter()
            self._conta(albero, usi)
            cambiato = [False]
            albero = self._pota(albero, usi, cambiato)
            if not cambiato[0]:
                return albero

    def _conta(self, lista, usi):
        for x in lista:
            if isinstance(x, Semplice):
                usi.update(_usi(x.stmt))
            elif isinstance(x, Fine):
                usi.update(_usi(x.stmt))
            elif isinstance(x, Se):
                for g, b in x.rami:
                    usi.update(_usi(ast.parse(g, mode="eval")))
                    self._conta(b, usi)
                self._conta(x.altrimenti or [], usi)
            elif isinstance(x, Ciclo):
                usi.update(_usi(x.usi))
                self._conta(x.corpo, usi)
            elif isinstance(x, Prova):
                self._conta(x.corpo, usi)
                for _, b in x.gestori:
                    self._conta(b, usi)

    def _pota(self, lista, usi, cambiato):
        nuova = []
        for x in lista:
            if isinstance(x, Semplice) and x.testo is None:
                definiti = self._definisce(x.stmt)
                if definiti is not None:
                    propri = _usi(x.stmt)
                    if not any(usi[v] - propri[v] > 0 for v in definiti):
                        cambiato[0] = True
                        continue
            elif isinstance(x, Se):
                x.rami = [(g, self._pota(b, usi, cambiato)) for g, b in x.rami]
                x.altrimenti = self._pota(x.altrimenti, usi, cambiato) if x.altrimenti is not None else None
                if not any(b for _, b in x.rami) and not x.altrimenti and not any(
                        self._e_seme(ast.parse(g, mode="eval")) for g, _ in x.rami):
                    cambiato[0] = True
                    continue
            elif isinstance(x, Ciclo):
                x.corpo = self._pota(x.corpo, usi, cambiato)
                if not x.corpo:
                    cambiato[0] = True
                    continue
            elif isinstance(x, Prova):
                x.corpo = self._pota(x.corpo, usi, cambiato)
                x.gestori = [(g, self._pota(b, usi, cambiato)) for g, b in x.gestori]
                if not x.corpo:
                    cambiato[0] = True
                    continue
            nuova.append(x)
        return nuova

    def _ha_semi(self, x) -> bool:
        """True se la struttura contiene qualcosa che interessa il flusso: chiamate al progetto,
        file, input, uscite, continue/break."""
        if isinstance(x, Semplice):
            return self._e_seme(x.stmt)
        if isinstance(x, (Fine, Salto)):
            return True
        if isinstance(x, Se):
            return any(self._e_seme(ast.parse(g, mode="eval")) or any(self._ha_semi(y) for y in b)
                       for g, b in x.rami) or any(self._ha_semi(y) for y in x.altrimenti or [])
        if isinstance(x, Ciclo):
            return self._e_seme(x.usi) or any(self._ha_semi(y) for y in x.corpo)
        if isinstance(x, Prova):
            return any(self._ha_semi(y) for y in x.corpo) or any(self._ha_semi(y) for _, b in x.gestori for y in b)
        return False

    def _definiti(self, lista) -> list:
        nomi = []
        for x in lista:
            if isinstance(x, Semplice):
                nomi += sorted(self._definisce(x.stmt) or [])
            elif isinstance(x, Se):
                for _, b in x.rami:
                    nomi += self._definiti(b)
                nomi += self._definiti(x.altrimenti or [])
            elif isinstance(x, Ciclo):
                nomi += self._definiti(x.corpo)
            elif isinstance(x, Prova):
                nomi += self._definiti(x.corpo) + [n for _, b in x.gestori for n in self._definiti(b)]
        return list(dict.fromkeys(nomi))

    def _collassa(self, lista) -> list:
        """Strutture di puro calcolo sui dati -> una riga: intestazione e variabili prodotte."""
        out = []
        for x in lista:
            if isinstance(x, (Se, Ciclo, Prova)) and not self._ha_semi(x):
                interni = Counter()
                self._conta([x], interni)
                prodotte = [v for v in self._definiti([x]) if self._usi_totali[v] - interni[v] > 0]
                testa = {Se: lambda: f"if {x.rami[0][0]}:", Ciclo: lambda: f"{x.intestazione}:",
                         Prova: lambda: "try:"}[type(x)]()
                righe = [_corto(testa + " …")] + ([_corto(f"# {', '.join(prodotte)}")] if prodotte else [])
                out.append(Semplice(x.nodo, righe))
                continue
            if isinstance(x, Se):
                x.rami = [(g, self._collassa(b)) for g, b in x.rami]
                x.altrimenti = self._collassa(x.altrimenti) if x.altrimenti is not None else None
            elif isinstance(x, Ciclo):
                x.corpo = self._collassa(x.corpo)
            elif isinstance(x, Prova):
                x.corpo = self._collassa(x.corpo)
                x.gestori = [(g, self._collassa(b)) for g, b in x.gestori]
            out.append(x)
        return out

    def _raggruppa(self, lista) -> list:
        """Istruzioni semplici consecutive -> un'unica azione; dispatch if/elif -> un'azione."""
        out = []
        for x in lista:
            if isinstance(x, Se):
                x.rami = [(g, self._raggruppa(b)) for g, b in x.rami]
                x.altrimenti = self._raggruppa(x.altrimenti) if x.altrimenti is not None else None
                x = self._dispatch(x)
            elif isinstance(x, Ciclo):
                x.corpo = self._raggruppa(x.corpo)
            elif isinstance(x, Prova):
                x.corpo = self._raggruppa(x.corpo)
                x.gestori = [(g, self._raggruppa(b)) for g, b in x.gestori]
            if isinstance(x, Semplice) and out and isinstance(out[-1], list):
                out[-1].append(x)
            elif isinstance(x, Semplice):
                out.append([x])
            else:
                out.append(x)
        return out

    @staticmethod
    def _dispatch(x: Se):
        """if v == 'a': t = o.a(...) elif v == 'b': t = o.b(...) ... -> un solo ramo con un'azione."""
        if len(x.rami) < 3:
            return x
        metodi, bersaglio, oggetto, confronti = [], None, None, []
        for g, b in x.rami:
            if len(b) != 1 or not isinstance(b[0], list) or len(b[0]) != 1:
                return x
            s = b[0][0].stmt
            if not (isinstance(s, ast.Assign) and isinstance(s.value, ast.Call)
                    and isinstance(s.value.func, ast.Attribute) and isinstance(s.value.func.value, ast.Name)):
                return x
            t, o = ast.unparse(s.targets[0]), s.value.func.value.id
            if (bersaglio, oggetto) not in ((None, None), (t, o)):
                return x
            bersaglio, oggetto = t, o
            metodi.append(s.value.func.attr)
            test = ast.parse(g, mode="eval").body
            if isinstance(test, ast.Compare) and isinstance(test.left, ast.Name) and isinstance(test.comparators[0], ast.Constant):
                confronti.append((test.left.id, test.comparators[0].value))
        variabili = {v for v, _ in confronti}
        if len(confronti) == len(metodi) and len(variabili) == 1 and [c for _, c in confronti] == metodi:
            guardia = f"{variabili.pop()} == <metodo>"
        else:
            guardia = " or ".join(g for g, _ in x.rami)
        testo = [f"{bersaglio} = {oggetto}.<metodo>(…)", "<metodo> in {"]
        for i, nome in enumerate(metodi):
            testo.append(f"    {nome}" + ("," if i < len(metodi) - 1 else "}"))
        return Se([(guardia, [[Semplice(x.rami[0][1][0][0].stmt, testo)]
                              + [Semplice(b[0][0].stmt, []) for _, b in x.rami[1:]]])], x.altrimenti)


# ---------------------------------------------------------------------------------------------
# Testo delle azioni
# ---------------------------------------------------------------------------------------------
class _Accorcia(ast.NodeTransformer):
    def visit_Constant(self, n):
        if isinstance(n.value, str) and len(n.value) > 24:
            return ast.copy_location(ast.Constant(n.value[:20] + "…"), n)
        return n

    def visit_JoinedStr(self, n):
        testo = "".join(p.value if isinstance(p, ast.Constant) else "{…}" for p in n.values)
        if len(testo) > 24:
            return ast.copy_location(ast.Constant(testo[:20] + "…"), n)
        return n

    def visit_Dict(self, n):
        if len(n.keys) > 2:
            return ast.copy_location(ast.Name("{…}", ast.Load()), n)
        return self.generic_visit(n)


def _corto(testo: str) -> str:
    """Testo di una riga di codice, con gli spazi normalizzati (va a capo al disegno)."""
    return " ".join(testo.split())


def codice(nodo) -> str:
    return _corto(ast.unparse(_Accorcia().visit(ast.parse(ast.unparse(nodo)))))


def _righe(testo: str) -> list[str]:
    """Una riga di codice spezzata in righe di al massimo LARGHEZZA caratteri, con rientro."""
    return d.a_capo(testo, LARGHEZZA, rientro="    ")


# ---------------------------------------------------------------------------------------------
# Disposizione: diagramma di flusso strutturato
# ---------------------------------------------------------------------------------------------
# Ogni struttura del codice diventa una Figura con l'ingresso in alto al centro (x = 0, y = 0) e
# l'uscita in basso al centro (x = 0, y = h). Le figure si compongono come le istruzioni:
# - una sequenza mette le figure una sotto l'altra, collegate da frecce;
# - una decisione ha il ramo che prosegue sotto il rombo e l'altro a destra (rami che finiscono
#   con un'uscita o un salto vanno sempre a destra); se entrambi proseguono, si riuniscono in un
#   nodo di merge sotto;
# - un ciclo ha il rombo in alto (merge e decisione insieme), il corpo sotto, la freccia di
#   ritorno su una corsia a sinistra e l'uscita [fine] su una corsia a destra; i continue arrivano
#   da destra a un nodo di merge in fondo al corpo, i break raggiungono la corsia d'uscita.
G = 0.26              # lunghezza delle frecce tra due elementi in colonna
CORSIA = 0.22         # distanza delle corsie (ritorno, uscita, continue) dagli elementi
GAP_RAMO = 0.5        # spazio tra un ramo e il ramo laterale
GAP_OGGETTO = 0.45    # spazio tra un'azione e i file che legge o scrive
FS_GUARDIA = 7.5
CAR_GUARDIA = 44
HW, HH = d.ROMBO


@dataclass
class Figura:
    prims: list                  # primitive in coordinate relative all'ingresso
    xl: float                    # estensione a sinistra dell'asse (negativa)
    xr: float                    # estensione a destra
    h: float
    esce: bool = True            # False: il flusso non arriva in fondo (uscita o salto)
    salti: list = field(default_factory=list)   # (tipo, (x, y), guardia o None): continue/break pendenti
    appesi: list = field(default_factory=list)  # (x, y): sotto l'uscita c'e' ancora disegno, a destra di x fino a y

    @property
    def fondo(self) -> float:
        return max([self.h] + [y for _, y in self.appesi])


VUOTA = Figura([], 0.0, 0.0, 0.0)
SEP_APPESO = 0.35     # spazio orizzontale tra una figura e il ramo che pende accanto a lei


def _sposta(p, dx, dy):
    if p[0] in ("freccia", "linea"):
        return (p[0], [(x + dx, y + dy) for x, y in p[1]])
    return (p[0], p[1] + dx, p[2] + dy) + tuple(p[3:])


def _metti(f: Figura, dx, dy):
    return [_sposta(p, dx, dy) for p in f.prims], [(tp, (x + dx, y + dy), g) for tp, (x, y), g in f.salti]


def _guardia(testo):
    righe = d.a_capo(testo, CAR_GUARDIA, rientro=" ")
    return "\n".join(righe), d.larghezza("\n".join(righe), FS_GUARDIA), len(righe) * d.riga(FS_GUARDIA)


class _Schema:
    def __init__(self, att: Attivita, file_rappr: dict):
        self.att, self.file_rappr = att, file_rappr
        self.siti = self._siti()
        self.W = max([d.misura_azione(r)[0] for r in self._tutte_le_azioni(att.albero)] + [1.2])

    # -- testo e file delle azioni
    def _testo(self, stmts) -> list[str]:
        righe = []
        for s in stmts:
            for r in (s.testo if s.testo is not None else [codice(s.stmt)]):
                righe += _righe(r)
        return righe

    def _tutte_le_azioni(self, lista):
        for x in lista:
            if isinstance(x, list):
                yield self._testo(x)
            elif isinstance(x, Fine):
                yield self._testo([Semplice(x.stmt)])
            elif isinstance(x, Se):
                for _, b in x.rami:
                    yield from self._tutte_le_azioni(b)
                yield from self._tutte_le_azioni(x.altrimenti or [])
            elif isinstance(x, Ciclo):
                yield from self._tutte_le_azioni(x.corpo)
            elif isinstance(x, Prova):
                yield from self._tutte_le_azioni(x.corpo)
                for _, b in x.gestori:
                    yield from self._tutte_le_azioni(b)

    def _siti(self) -> dict:
        """id(nodo Call nel corpo) -> accessi ai file causati da quella chiamata."""
        siti = {}
        for a in self.att.an.accessi:
            if a.uid == self.att.uid:
                sito = a.nodo
            else:
                passi = [i for i, (uid, _) in enumerate(a.catena) if uid == self.att.uid]
                if not passi:
                    continue
                sito = a.catena[passi[0]][1]
            siti.setdefault(id(sito), []).append(a)
        return siti

    def _file(self, stmts):
        file = []
        for s in stmts:
            for c in _chiamate(s.stmt):
                for acc in self.siti.get(id(c), []):
                    p = acc.percorso + "/" if acc.modo == "create" else self.file_rappr.get(acc.percorso, acc.percorso)
                    if (acc.modo, p) not in file:
                        file.append((acc.modo, p))
        return file

    # -- figure
    def lista(self, elementi) -> Figura:
        return self.sequenza([self.elemento(x) for x in elementi])

    def elemento(self, x) -> Figura:
        if isinstance(x, list):
            return self.azione(x)
        if isinstance(x, Fine):
            return self.fine(x)
        if isinstance(x, Salto):
            return Figura([], 0.0, 0.0, 0.0, esce=False, salti=[(x.tipo, (0.0, 0.0), None)])
        if isinstance(x, Se):
            return self.se(x.rami, x.altrimenti)
        if isinstance(x, Ciclo):
            return self.ciclo(x)
        if isinstance(x, Prova):
            return self.prova(x)
        raise TypeError(x)

    @staticmethod
    def sequenza(figure) -> Figura:
        """Figure una sotto l'altra. Una figura puo' salire accanto ai rami che pendono da quelle
        sopra (un ramo laterale che finisce con un'uscita) se c'e' posto alla loro sinistra."""
        prims, salti, appesi = [], [], []
        xl, xr, y, esce, vuota = 0.0, 0.0, 0.0, True, True
        for f in figure:
            if not f.prims and not f.salti and f.esce:
                continue
            if vuota:
                inizio = y
            else:
                inizio = y + (G if f.prims else G / 2)
            for xa, ya in appesi:
                if f.salti or f.xr + SEP_APPESO > xa:
                    inizio = max(inizio, ya + G)
            if inizio > y:
                prims.append(("freccia" if f.prims else "linea", [(0.0, y), (0.0, inizio)]))
            p, s = _metti(f, 0.0, inizio)
            prims += p
            salti += s
            y = inizio + f.h
            appesi = [(xa, ya) for xa, ya in appesi if ya > y] + [(xa, ya + inizio) for xa, ya in f.appesi]
            xl, xr = min(xl, f.xl), max(xr, f.xr)
            vuota = vuota and not f.prims
            if not f.esce:
                esce = False
                break
        return Figura(prims, xl, xr, y, esce, salti, appesi)

    def azione(self, stmts) -> Figura:
        righe = self._testo(stmts)
        h_box = d.misura_azione(righe)[1]
        oggetti = [(modo, p, *d.misura_oggetto(p)) for modo, p in self._file(stmts)]
        h_ogg = sum(o[3] for o in oggetti) + 0.08 * max(len(oggetti) - 1, 0)
        h = max(h_box, h_ogg + 0.1 if oggetti else 0.0)
        prims, xr = [("azione", 0.0, h / 2, self.W, h, righe)], self.W / 2
        y = h / 2 - h_ogg / 2
        for modo, p, wo, ho in oggetti:
            x0, cy = self.W / 2 + GAP_OGGETTO, y + ho / 2
            prims.append(("oggetto", x0 + wo / 2, cy, wo, ho, p))
            a, b = (self.W / 2, cy), (x0, cy)
            prims.append(("freccia", [b, a] if modo == "read" else [a, b]))
            y += ho + 0.08
            xr = max(xr, x0 + wo)
        return Figura(prims, -self.W / 2, xr, h)

    def fine(self, x: Fine) -> Figura:
        figure = []
        if not (isinstance(x.stmt, ast.Return) and x.stmt.value is None):
            figure.append(self.azione([Semplice(x.stmt)]))
        r = 0.11
        figure.append(Figura([("fine", 0.0, r)], -r, r, 2 * r, esce=False))
        return self.sequenza(figure)

    def se(self, rami, altrimenti) -> Figura:
        g, corpo = rami[0]
        f_no = self.se(rami[1:], altrimenti) if rami[1:] else self.lista(altrimenti or [])
        return self.decisione(f"[{g}]", self.lista(corpo), "[else]", f_no)

    def prova(self, x: Prova) -> Figura:
        def gestori(k):
            g, corpo = x.gestori[k]
            resto = gestori(k + 1) if k + 1 < len(x.gestori) else VUOTA
            return self.decisione(f"[{g}]", self.lista(corpo),
                                  "[nessuna eccezione]" if k + 1 == len(x.gestori) else "", resto, principale="no")
        return self.sequenza([self.lista(x.corpo), gestori(0)] if x.gestori else [self.lista(x.corpo)])

    def decisione(self, g_si, f_si: Figura, g_no, f_no: Figura, principale=None) -> Figura:
        """Rombo con due rami: il principale sotto, l'altro a destra (vedi sopra)."""
        if principale is None:
            solo_salto = not f_si.prims and not f_si.esce
            principale = "no" if (not f_si.esce and f_no.esce) or (solo_salto and f_no.prims) else "si"
        (gm, fm), (gl, fl) = ((g_si, f_si), (g_no, f_no)) if principale == "si" else ((g_no, f_no), (g_si, f_si))
        prims, salti, appesi = [("rombo", 0.0, HH)], [], []
        tm, wm, hm = _guardia(gm) if gm else ("", 0.0, 0.0)
        y0 = 2 * HH + max(G, hm + 0.1)               # inizio del ramo principale
        if tm:
            prims.append(("guardia", 0.07, 2 * HH + 0.03, tm))
        if fm.prims or fm.salti:
            prims.append(("freccia" if fm.prims else "linea", [(0.0, 2 * HH), (0.0, y0)]))
            p, s = _metti(fm, 0.0, y0)
            prims += p
            salti += s
            appesi += [(xa, ya + y0) for xa, ya in fm.appesi]
            fondo_m, fondo_m_tot = y0 + fm.h, y0 + fm.fondo
        else:                                        # ramo principale vuoto: la linea scende dal rombo
            fondo_m = fondo_m_tot = 2 * HH
        min_m = 2 * HH + hm + 0.15 if tm else 2 * HH   # fin dove scende la linea prima di una punta
        xr = max(HW, fm.xr, 0.07 + wm)
        tl, wl, hl = _guardia(gl) if gl else ("", 0.0, 0.0)
        fondo_l = None
        if not fl.prims and not fl.esce:             # ramo solo salto: parte dal vertice destro
            salti += [(tp, (HW, HH), tl or None) for tp, _, _ in fl.salti]
        elif fl.prims:
            # colonna destra fissa: oltre la larghezza delle azioni, cosi' cio' che segue il rombo
            # puo' salire accanto al ramo se questo finisce con un'uscita
            xs = max(max(xr, self.W / 2) + GAP_RAMO - fl.xl, HW + wl + 0.25)
            prims.append(("freccia", [(HW, HH), (xs, HH), (xs, y0)]))
            if tl:
                prims.append(("guardia", HW + 0.06, HH - 0.05, tl, "bottom"))
            p, s = _metti(fl, xs, y0)
            prims += p
            salti += s
            fondo_l = y0 + fl.fondo
            xr = xs + fl.xr
        else:                                        # ramo laterale vuoto: scavalca il principale
            xs = max(xr + CORSIA, HW + wl + 0.25)
            xr = xs
        xl = min(-HW, fm.xl)
        if fm.esce and fl.esce:                      # i due rami si riuniscono sotto entrambi
            y_m = max(fondo_m_tot + G, (fondo_l or 0.0) + G, min_m)
            prims.append(("freccia", [(0.0, fondo_m), (0.0, y_m)]))
            prims.append(("rombo", 0.0, y_m + HH))
            if fl.prims:
                prims.append(("freccia", [(xs, y0 + fl.h), (xs, y_m + HH), (HW, y_m + HH)]))
            else:
                prims.append(("freccia", [(HW, HH), (xs, HH), (xs, y_m + HH), (HW, y_m + HH)]))
                if tl:
                    prims.append(("guardia", HW + 0.06, HH - 0.05, tl, "bottom"))
            return Figura(prims, xl, xr, y_m + 2 * HH, True, salti)
        if not fm.esce:                              # nessuno dei due rami prosegue
            return Figura(prims, xl, xr, max(fondo_m_tot, fondo_l or 0.0), False, salti)
        # prosegue solo il principale: il ramo laterale resta appeso a destra e cio' che segue
        # puo' salire accanto a lui
        h = max(fondo_m, min_m)
        if h > fondo_m:
            prims.append(("linea", [(0.0, fondo_m), (0.0, h)]))
        if fondo_l is not None:
            appesi.append((xs + fl.xl, fondo_l))
        return Figura(prims, xl, xr, h, True, salti, appesi)

    def ciclo(self, x: Ciclo) -> Figura:
        corpo = self.lista(x.corpo)
        tg, wg, hg = _guardia(f"[{x.intestazione}]")
        y0 = 2 * HH + max(G, hg + 0.12)
        prims = [("rombo", 0.0, HH), ("freccia", [(0.0, 2 * HH), (0.0, y0)]), ("guardia", 0.07, 2 * HH + 0.03, tg)]
        p, salti = _metti(corpo, 0.0, y0)
        prims += p
        # corsie dei continue: quello piu' in basso sulla corsia piu' interna, cosi' non si incrociano
        continui = sorted((s for s in salti if s[0] == "continue"), key=lambda s: -s[1][1])
        rotture = [s for s in salti if s[0] == "break"]
        fondo = y0 + corpo.h                         # uscita del corpo
        fondo_tot = y0 + corpo.fondo                 # compresi i rami laterali appesi
        destra = max(corpo.xr, 0.07 + wg, HW)
        x_ritorno = min(corpo.xl, -HW) - CORSIA
        if continui:                                 # merge in fondo al corpo per i continue
            y_m = fondo_tot + G
            if corpo.esce:
                prims.append(("freccia", [(0.0, fondo), (0.0, y_m)]))
            prims.append(("rombo", 0.0, y_m + HH))
            for k, (_, (px, py), g) in enumerate(continui):
                xc = destra + CORSIA * (k + 1)
                prims.append(("freccia", [(px, py), (xc, py), (xc, y_m + HH), (HW, y_m + HH)]))
                if g:
                    tc, _, _ = _guardia(g)
                    prims.append(("guardia", px + 0.06, py - 0.05, tc, "bottom"))
            destra += CORSIA * len(continui)
            prims.append(("freccia", [(-HW, y_m + HH), (x_ritorno, y_m + HH), (x_ritorno, HH), (-HW, HH)]))
            y_ret = y_m + 2 * HH
        elif corpo.esce:
            y_ret = fondo + G / 2
            prims.append(("freccia", [(0.0, fondo), (0.0, y_ret), (x_ritorno, y_ret), (x_ritorno, HH), (-HW, HH)]))
        else:
            y_ret = fondo
        x_uscita = destra + CORSIA
        y_uscita = max(y_ret, fondo_tot) + G * 0.7
        prims.append(("linea", [(HW, HH), (x_uscita, HH), (x_uscita, y_uscita), (0.0, y_uscita)]))
        prims.append(("guardia", HW + 0.06, HH - 0.05, "[fine]", "bottom"))
        for _, (px, py), g in rotture:
            prims.append(("linea", [(px, py), (x_uscita, py)]))
        return Figura(prims, x_ritorno, x_uscita, y_uscita, True, [])


# ---------------------------------------------------------------------------------------------
# Disegno
# ---------------------------------------------------------------------------------------------
def _disegna(t: d.Tela, prims, dx, dy):
    for p in prims:
        tipo = p[0]
        if tipo in ("freccia", "linea"):
            punti = [(x + dx, y + dy) for x, y in p[1]]
            t.freccia(punti) if tipo == "freccia" else t.linea(punti)
            continue
        x, y = p[1] + dx, p[2] + dy
        if tipo == "azione":
            d.azione(t, x, y, p[3], p[4], p[5])
        elif tipo == "oggetto":
            d.oggetto(t, x, y, p[3], p[4], p[5])
        elif tipo == "rombo":
            d.rombo(t, x, y)
        elif tipo == "inizio":
            d.inizio(t, x, y)
        elif tipo == "fine":
            d.fine(t, x, y)
        elif tipo == "guardia":
            t.testo(x, y, p[3], FS_GUARDIA, ha="left", va=p[4] if len(p) > 4 else "top", allinea="left")


def draw_attivita(out: Path, nome_file: str, m: Modello, an: Analisi, corpo_uid: str):
    att = Attivita(m, an, corpo_uid)
    u = m.unita[corpo_uid]
    titolo = f"{m.moduli[u.modulo]['path'].split('/')[-1]}" + ("" if u.tipo == "blocco" else f" › {u.nome}()")
    rappr = raggruppa(a.percorso for a in an.accessi if a.modo != "create")
    s = _Schema(att, rappr)
    r = 0.09
    figure = [Figura([("inizio", 0.0, r)], -r, r, 2 * r), s.lista(att.albero)]
    if figure[-1].esce:
        figure.append(Figura([("fine", 0.0, 0.11)], -0.11, 0.11, 0.22, esce=False))
    tutto = _Schema.sequenza(figure)
    testa = 0.45
    t = d.Tela(tutto.xr - tutto.xl, tutto.fondo + testa)
    t.testo(0.0, 0.1, titolo, 10, ha="left", weight="bold")
    _disegna(t, tutto.prims, -tutto.xl, testa)
    t.salva(out / nome_file)
