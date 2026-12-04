"""File letti e scritti da FADE e input dell'utente, ricavati dal codice con `ast`.

Si parte da ogni entry point e si seguono le chiamate tra unita' del progetto, legando i parametri
della funzione chiamata agli argomenti della chiamata. In ogni unita' si cercano le operazioni sui
file (pd.read_csv, DataFrame.to_csv, open, os.makedirs, Path.read_text ...) e si ricostruisce il
percorso del file valutando "a vuoto" l'espressione: stringhe, f-string, os.path.join, Path / 'x',
.parent, __file__, variabili assegnate prima, costanti di modulo e valori restituiti da funzioni del
progetto. Cio' che dipende da dati di esecuzione (input dell'utente, timestamp, nomi di colonna)
diventa `*`: per esempio results/feature_*_*/transformed_*_*_*.csv.
"""
from __future__ import annotations

import ast
import posixpath
import re
from dataclasses import dataclass, field

from modello_codice import Modello, _figli_diretti

LETTURE_PANDAS = {"read_csv", "read_excel", "read_json", "read_parquet", "read_table", "read_pickle", "read_feather"}
SCRITTURE_PANDAS = {"to_csv", "to_excel", "to_json", "to_parquet", "to_pickle", "to_feather", "to_hdf"}


@dataclass
class Accesso:
    modo: str          # "read", "write" o "create" (cartella)
    percorso: str      # modello del percorso, relativo alla cartella del progetto
    uid: str           # unita' in cui si trova l'operazione
    nodo: ast.Call = field(repr=False)
    catena: tuple = field(default=(), repr=False)  # chiamate (uid, nodo) dall'entry point fin qui
    dato: str | None = None                        # variabile letta o scritta (per le etichette del DFD)


@dataclass
class Input:
    uid: str
    nodo: ast.Call = field(repr=False)
    catena: tuple = field(default=(), repr=False)


def _unisci(*parti) -> str:
    p = posixpath.normpath(posixpath.join(*[x if x is not None else "*" for x in parti]))
    return "" if p == "." else p


def _arg(call: ast.Call, i: int, *nomi):
    if len(call.args) > i:
        return call.args[i]
    for k in call.keywords:
        if k.arg in nomi:
            return k.value
    return None


def _nome_attr(f) -> str:
    """'os.path.join' per Attribute(Attribute(Name os, path), join)."""
    pezzi = []
    while isinstance(f, ast.Attribute):
        pezzi.append(f.attr)
        f = f.value
    if isinstance(f, ast.Name):
        pezzi.append(f.id)
    return ".".join(reversed(pezzi))


def operazione_file(call: ast.Call):
    """(modo, espressione del percorso, espressione del dato) se la chiamata legge o scrive un file."""
    f = call.func
    nome = _nome_attr(f)
    if isinstance(f, ast.Attribute):
        if f.attr in LETTURE_PANDAS and nome.split(".")[0] in ("pd", "pandas"):
            return "read", _arg(call, 0, "filepath_or_buffer", "path", "io"), None
        if f.attr in SCRITTURE_PANDAS:
            return "write", _arg(call, 0, "path_or_buf", "path", "excel_writer"), f.value
        if nome in ("os.makedirs", "os.mkdir"):
            return "create", _arg(call, 0, "name", "path"), None
        if nome in ("np.load", "numpy.load", "np.loadtxt", "np.genfromtxt", "joblib.load", "torch.load"):
            return "read", _arg(call, 0, "file", "fname", "filename", "f"), None
        if nome in ("np.save", "numpy.save", "np.savetxt", "np.savez"):
            return "write", _arg(call, 0, "file", "fname"), _arg(call, 1, "arr", "X")
        if nome in ("joblib.dump", "torch.save"):
            return "write", _arg(call, 1, "filename", "f"), _arg(call, 0, "value", "obj")
        if f.attr in ("read_text", "read_bytes"):
            return "read", f.value, None
        if f.attr in ("write_text", "write_bytes"):
            return "write", f.value, _arg(call, 0, "data")
        if f.attr == "mkdir":
            return "create", f.value, None
    if isinstance(f, ast.Name) and f.id == "open":
        modo = _arg(call, 1, "mode")
        scrive = isinstance(modo, ast.Constant) and any(c in str(modo.value) for c in "wax")
        return ("write" if scrive else "read"), _arg(call, 0, "file"), None
    return None


def e_input(call: ast.Call) -> bool:
    return isinstance(call.func, ast.Name) and call.func.id == "input"


class Analisi:
    """Valutazione dei percorsi e raccolta di accessi ai file e input, per tutto il codice raggiungibile."""

    def __init__(self, m: Modello):
        self.m = m
        self.accessi: list[Accesso] = []
        self.input: list[Input] = []
        self._visti = set()
        self._costanti = {mod: self._assegnamenti(info["albero"].body, profondo=False)
                          for mod, info in m.moduli.items()}
        for e in m.entry:
            self._visita(e, {}, ())

    # ------------------------------------------------------------------ definizioni delle variabili
    @staticmethod
    def _assegnamenti(corpo, profondo=True):
        """nome -> [(riga, espressione, e_ciclo)] per assegnamenti, cicli for e `with ... as`."""
        out = {}
        nodi = _figli_diretti(corpo) if profondo else corpo
        for n in nodi:
            if isinstance(n, ast.Assign):
                for t in n.targets:
                    if isinstance(t, ast.Name):
                        out.setdefault(t.id, []).append((n.lineno, n.value, False))
            elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and n.value is not None:
                out.setdefault(n.target.id, []).append((n.lineno, n.value, False))
            elif isinstance(n, (ast.For, ast.AsyncFor)) and isinstance(n.target, ast.Name):
                out.setdefault(n.target.id, []).append((n.lineno, n.iter, True))
            elif isinstance(n, (ast.With, ast.AsyncWith)):
                for item in n.items:
                    if isinstance(item.optional_vars, ast.Name):
                        out.setdefault(item.optional_vars.id, []).append((n.lineno, item.context_expr, False))
        return out

    def _definizione(self, nome, uid, riga):
        """Espressione dell'ultimo assegnamento di `nome` prima di `riga` nell'unita' (o nel padre,
        o tra le costanti del modulo)."""
        u = self.m.unita.get(uid) if uid else None
        while u is not None:
            defs = [d for d in self._assegnamenti(u.nodo.body).get(nome, []) if d[0] < riga or d[2] and d[0] <= riga]
            if defs:
                return max(defs, key=lambda d: d[0])[1], u.uid
            u = u.padre
        return None, None

    # ------------------------------------------------------------------ valutazione dei percorsi
    def valuta(self, e, uid, mod, legami, scope, riga, prof=0):
        """Modello del percorso (stringa con * al posto delle parti variabili) o None se ignoto."""
        if e is None or prof > 25:
            return None
        v = lambda x, r=riga: self.valuta(x, uid, mod, legami, scope, r, prof + 1)  # noqa: E731
        if isinstance(e, ast.Constant):
            return e.value if isinstance(e.value, str) else None
        if isinstance(e, ast.JoinedStr):
            return "".join(p.value if isinstance(p, ast.Constant) else "*" for p in e.values)
        if isinstance(e, ast.Name):
            if e.id == "__file__":
                return self.m.moduli[mod]["path"]
            if e.id in scope:
                return v(scope[e.id])
            if e.id in legami:
                return legami[e.id]
            espr, dove = self._definizione(e.id, uid, riga)
            if espr is not None:
                return self.valuta(espr, dove, mod, legami, scope, getattr(espr, "lineno", riga), prof + 1)
            costanti = self._costanti[mod].get(e.id)
            if costanti:
                riga_c, espr_c, _ = costanti[-1]
                return self.valuta(espr_c, None, mod, {}, {}, riga_c, prof + 1)
            return None
        if isinstance(e, ast.Attribute) and e.attr == "parent":
            b = v(e.value)
            return posixpath.dirname(b) if b is not None else None
        if isinstance(e, ast.BinOp) and isinstance(e.op, ast.Div):
            sinistra = v(e.left)
            return _unisci(sinistra, v(e.right)) if sinistra is not None else None
        if isinstance(e, ast.BinOp) and isinstance(e.op, ast.Add):
            a, b = v(e.left), v(e.right)
            return (a or "*") + (b or "*") if (a or b) else None
        if isinstance(e, ast.IfExp):
            return v(e.body) or v(e.orelse)
        if isinstance(e, ast.Call):
            return self._valuta_chiamata(e, uid, mod, legami, scope, riga, prof)
        return None

    def _valuta_chiamata(self, c, uid, mod, legami, scope, riga, prof):
        v = lambda x: self.valuta(x, uid, mod, legami, scope, riga, prof + 1)  # noqa: E731
        nome = _nome_attr(c.func)
        if nome == "os.path.join":
            return _unisci(*[v(a) for a in c.args]) if c.args else None
        if nome in ("os.path.dirname",):
            b = v(c.args[0]) if c.args else None
            return posixpath.dirname(b) if b is not None else None
        if nome in ("os.path.abspath", "os.path.realpath", "os.path.normpath", "os.path.expanduser",
                    "Path", "pathlib.Path", "PurePath", "str", "list", "sorted"):
            return v(c.args[0]) if c.args else None
        if nome in ("glob.glob", "glob.iglob"):
            return v(c.args[0]) if c.args else None
        if isinstance(c.func, ast.Attribute):
            if c.func.attr in ("resolve", "absolute", "expanduser"):
                return v(c.func.value)
            if c.func.attr in ("glob", "rglob", "joinpath"):
                base = v(c.func.value)
                return _unisci(base, *[v(a) for a in c.args]) if base is not None else None
        chiamato = self.m.risolte.get(id(c))
        if chiamato:  # funzione del progetto: si valuta il valore restituito con i parametri legati
            leg = self._lega(c, chiamato, uid, mod, legami, scope, riga, prof)
            u = self.m.unita[chiamato]
            for r in _figli_diretti(u.nodo.body):
                if isinstance(r, ast.Return) and r.value is not None:
                    val = self.valuta(r.value, chiamato, u.modulo, leg, {}, r.lineno, prof + 1)
                    if val is not None:
                        return val
        return None

    def _lega(self, c, chiamato, uid, mod, legami, scope, riga, prof=0):
        """Parametri della funzione chiamata -> modello del percorso dell'argomento passato."""
        u = self.m.unita[chiamato]
        a = u.nodo.args
        param = [p.arg for p in a.posonlyargs + a.args]
        if u.tipo == "metodo":
            param = param[1:]                          # self
        leg = {}
        default = dict(zip(reversed(param), reversed(a.defaults)))
        for p, d in default.items():
            leg[p] = self.valuta(d, None, u.modulo, {}, {}, d.lineno, prof + 1)
        for p, arg in zip(param, c.args):
            leg[p] = self.valuta(arg, uid, mod, legami, scope, riga, prof + 1)
        for k in c.keywords:
            if k.arg in param:
                leg[k.arg] = self.valuta(k.value, uid, mod, legami, scope, riga, prof + 1)
        return leg

    # ------------------------------------------------------------------ visita del codice raggiungibile
    def _chiamate_con_scope(self, uid):
        """(nodo Call, scope) per le chiamate dell'unita'; scope lega le variabili delle comprehension."""
        u = self.m.unita[uid]
        pila = [(s, {}) for s in reversed(u.nodo.body)]
        while pila:
            n, scope = pila.pop()
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                continue
            if isinstance(n, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
                scope = dict(scope)
                for g in n.generators:
                    if isinstance(g.target, ast.Name):
                        scope[g.target.id] = g.iter
            if isinstance(n, ast.Call):
                yield n, scope
            pila.extend((f, scope) for f in reversed(list(ast.iter_child_nodes(n))))

    def _visita(self, uid, legami, catena):
        chiave = (uid, tuple(sorted(legami.items(), key=lambda kv: kv[0])))
        if chiave in self._visti or len(catena) > 12:
            return
        self._visti.add(chiave)
        u = self.m.unita[uid]
        destinazioni = self._destinazioni(u)
        for c, scope in self._chiamate_con_scope(uid):
            op = operazione_file(c)
            if op:
                modo, espr, dato = op
                p = self.valuta(espr, uid, u.modulo, legami, scope, c.lineno)
                if modo == "read":
                    dato = destinazioni.get(id(c))
                else:
                    dato = ast.unparse(dato) if dato is not None else None
                self.accessi.append(Accesso(modo, p if p else "*", uid, c, catena, dato))
            if e_input(c):
                self.input.append(Input(uid, c, catena))
            chiamato = self.m.risolte.get(id(c))
            if chiamato:
                self._visita(chiamato, self._lega(c, chiamato, uid, u.modulo, legami, scope, c.lineno),
                             catena + ((uid, c),))

    @staticmethod
    def _destinazioni(u):
        """id(Call) -> variabile a cui e' assegnato il risultato (x = pd.read_csv(...), anche dentro
        una comprehension o un return)."""
        out = {}
        for n in _figli_diretti(u.nodo.body):
            if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
                for c in ast.walk(n.value):
                    if isinstance(c, ast.Call):
                        out.setdefault(id(c), n.targets[0].id)
        return out


def _corrisponde(testo: str, modello: str) -> bool:
    """Come fnmatch, ma `*` non attraversa le cartelle (non corrisponde a '/')."""
    return re.fullmatch("[^/]*".join(re.escape(p) for p in modello.split("*")), testo) is not None


def stesso_file(a: str, b: str) -> bool:
    """True se i due modelli di percorso possono indicare lo stesso file (es. results/results_*_*.csv
    scritto da un modulo e results/results_*.csv cercato da un altro)."""
    return _corrisponde(a.replace("*", "x"), b) or _corrisponde(b.replace("*", "x"), a)


def raggruppa(percorsi) -> dict:
    """percorso -> rappresentante: i percorsi che possono indicare lo stesso file finiscono nello
    stesso gruppo, rappresentato dal modello piu' generale (il piu' corto)."""
    percorsi = list(dict.fromkeys(percorsi))
    gruppo = {p: p for p in percorsi}

    def radice(p):
        while gruppo[p] != p:
            p = gruppo[p]
        return p
    for i, a in enumerate(percorsi):
        for b in percorsi[i + 1:]:
            if stesso_file(a, b):
                ra, rb = radice(a), radice(b)
                if ra != rb:
                    gruppo[max(ra, rb, key=len)] = min(ra, rb, key=len)
    return {p: radice(p) for p in percorsi}
