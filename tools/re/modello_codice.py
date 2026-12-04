"""Modello del codice di FADE ricavato con il modulo `ast` di Python.

`ast.parse` trasforma un file .py in un albero sintattico SENZA eseguirlo: ogni definizione,
chiamata, import ecc. diventa un nodo che conosce la propria riga. Da quell'albero questo modulo
ricava:

- moduli, package (cartelle di src/) e import tra moduli del progetto;
- classi con attributi e metodi;
- unita' (funzioni, metodi, funzioni annidate, blocchi `if __name__ == '__main__'`) e chiamate
  tra unita', con il nodo della chiamata (serve a seguire gli argomenti);
- entry point (moduli con il blocco __main__) e unita' raggiungibili da ciascuno.

Limite: si riconoscono solo le chiamate scritte "per nome" (f(), self.metodo(), variabile.metodo()
se la variabile e' stata creata con il costruttore di una classe del progetto, Classe() per il
costruttore). Chiamate dinamiche (getattr, eval, funzioni passate come valore) non sono viste.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Unita:
    """Un'unita' di codice: funzione, metodo, funzione annidata o blocco __main__."""
    uid: str            # identificativo univoco, es. "preprocessor.DataPreprocessor.clean_data_only"
    modulo: str         # nome del modulo senza .py, es. "preprocessor"
    nome: str           # nome della funzione (o "__main__" per il blocco)
    classe: str | None  # classe di appartenenza, se e' un metodo
    tipo: str           # "funzione", "metodo", "annidata", "blocco"
    nodo: ast.AST = field(repr=False)
    padre: "Unita | None" = field(default=None, repr=False)
    annidate: dict = field(default_factory=dict, repr=False)  # nome -> uid delle funzioni annidate

    @property
    def etichetta(self) -> str:
        """Nome mostrato nei call graph: Classe.metodo, modulo.funzione o modulo.__main__."""
        if self.tipo == "metodo":
            return f"{self.classe}.{self.nome}"
        if self.tipo == "annidata":                       # funzione definita dentro un'altra
            return f"{self.padre.nome} › {self.nome}"
        return f"{self.modulo}.{self.nome}"


@dataclass
class Classe:
    nome: str
    modulo: str
    attributi: list   # nomi assegnati come self.<nome> nel costruttore o nei metodi
    metodi: list      # (nome, [parametri senza self])


@dataclass
class Modello:
    radice: Path      # cartella del progetto (contiene src/)
    moduli: dict      # nome modulo -> {"package", "path", "albero", "importa": [moduli del progetto]}
    classi: dict      # nome classe -> Classe
    unita: dict       # uid -> Unita
    chiamate: dict    # (uid chiamante, uid chiamato) -> [righe]
    risolte: dict     # id(nodo ast.Call) -> uid chiamato
    entry: list       # uid dei blocchi __main__, dal piu' grande (piu' unita' raggiungibili)
    raggiungibili: set
    raggiungibili_da: dict  # uid entry -> insieme delle unita' raggiungibili da quell'entry

    def chiamate_di(self, uid: str):
        """Nodi ast.Call scritti nel corpo di `uid` (senza entrare nelle funzioni annidate)."""
        return [n for n in _figli_diretti(self.unita[uid].nodo.body) if isinstance(n, ast.Call)]


def _figli_diretti(nodi):
    """Visita i nodi senza entrare in funzioni, classi o lambda annidate."""
    pila = list(nodi)
    while pila:
        n = pila.pop()
        yield n
        for figlio in ast.iter_child_nodes(n):
            if not isinstance(figlio, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                pila.append(figlio)


def _funzioni_annidate(fn):
    """Funzioni definite direttamente dentro il corpo di `fn` (primo livello)."""
    out, pila = [], list(fn.body)
    while pila:
        n = pila.pop(0)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.append(n)
        elif not isinstance(n, (ast.ClassDef, ast.Lambda)):
            pila.extend(ast.iter_child_nodes(n))
    return out


def _e_blocco_main(n) -> bool:
    """True per `if __name__ == '__main__':`."""
    return (isinstance(n, ast.If) and isinstance(n.test, ast.Compare)
            and isinstance(n.test.left, ast.Name) and n.test.left.id == "__name__")


def _raggiungibili(chiamate, partenze):
    visti, pila = set(), list(partenze)
    while pila:
        x = pila.pop()
        if x not in visti:
            visti.add(x)
            pila.extend(b for (a, b) in chiamate if a == x)
    return visti


def analizza(radice: Path) -> Modello:
    """Legge tutti i .py di radice/src e costruisce il modello."""
    src = radice / "src"
    moduli, classi, unita = {}, {}, {}
    import_nomi = {}   # modulo -> {nome importato: (modulo del progetto, nome originale)}
    funzioni_mod = {}  # modulo -> {nome funzione: uid}
    nomi_moduli = {p.stem for p in src.rglob("*.py")}

    def modulo_del_progetto(nome_import: str):
        """'data.loader' -> 'loader' se e' un modulo di src/, altrimenti None."""
        pezzi = nome_import.split(".")
        if (src / pezzi[0]).is_dir() or pezzi[0] in nomi_moduli:
            return pezzi[-1] if pezzi[-1] in nomi_moduli else None
        return None

    # 1. definizioni: moduli, import, classi, funzioni, blocchi __main__
    for path in sorted(src.rglob("*.py")):
        albero = ast.parse(path.read_text(encoding="utf-8"))
        mod = path.stem
        package = path.parent.relative_to(src).as_posix()
        moduli[mod] = {"package": package if package != "." else "", "path": path.relative_to(radice).as_posix(),
                       "albero": albero, "importa": []}
        import_nomi[mod], funzioni_mod[mod] = {}, {}
        for n in ast.walk(albero):
            if isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
                target = modulo_del_progetto(n.module)
                if target:
                    moduli[mod]["importa"].append(target)
                    for alias in n.names:
                        import_nomi[mod][alias.asname or alias.name] = (target, alias.name)
            elif isinstance(n, ast.Import):
                for alias in n.names:
                    target = modulo_del_progetto(alias.name)
                    if target:
                        moduli[mod]["importa"].append(target)

        def aggiungi(fn, classe=None, padre=None):
            if padre is not None:
                u = Unita(f"{padre.uid}.{fn.name}", mod, fn.name, padre.classe, "annidata", fn, padre)
                padre.annidate[fn.name] = u.uid
            elif classe:
                u = Unita(f"{mod}.{classe}.{fn.name}", mod, fn.name, classe, "metodo", fn)
            else:
                u = Unita(f"{mod}.{fn.name}", mod, fn.name, None, "funzione", fn)
            unita[u.uid] = u
            for interna in _funzioni_annidate(fn):
                aggiungi(interna, classe, u)
            return u

        for n in albero.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                funzioni_mod[mod][n.name] = aggiungi(n).uid
            elif isinstance(n, ast.ClassDef):
                attributi, metodi = [], []
                for elem in n.body:
                    if isinstance(elem, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        aggiungi(elem, classe=n.name)
                        metodi.append((elem.name, [a.arg for a in elem.args.args if a.arg != "self"]))
                        for t in ast.walk(elem):  # self.x = ...  -> attributo x
                            if (isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self"
                                    and isinstance(t.ctx, ast.Store) and t.attr not in attributi):
                                attributi.append(t.attr)
                classi[n.name] = Classe(n.name, mod, attributi, metodi)
            elif _e_blocco_main(n):
                u = Unita(f"{mod}.__main__", mod, "__main__", None, "blocco", n)
                unita[u.uid] = u
                for interna in n.body:
                    if isinstance(interna, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        aggiungi(interna, padre=u)

    def classe_di(nome, mod):
        """Se `nome` e' una classe del progetto (importata o definita nel modulo), ne restituisce il nome."""
        if nome in import_nomi[mod]:
            target, originale = import_nomi[mod][nome]
            if originale in classi and classi[originale].modulo == target:
                return originale
        if nome in classi and classi[nome].modulo == mod:
            return nome
        return None

    # 2. chiamate: per ogni unita', le chiamate scritte nel suo corpo
    chiamate, risolte = {}, {}
    for u in unita.values():
        corpo = u.nodo.body
        tipi_locali = {}  # variabile -> classe, per assegnamenti "x = Classe(...)"
        for n in _figli_diretti(corpo):
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name):
                c = classe_di(n.value.func.id, u.modulo)
                if c:
                    for t in n.targets:
                        if isinstance(t, ast.Name):
                            tipi_locali[t.id] = c
        for n in _figli_diretti(corpo):
            if not isinstance(n, ast.Call):
                continue
            f, chiamato = n.func, None
            if isinstance(f, ast.Name):
                if f.id in u.annidate:                                   # funzione annidata
                    chiamato = u.annidate[f.id]
                elif u.padre is not None and f.id == u.nome:             # ricorsione di un'annidata
                    chiamato = u.uid
                elif u.padre is not None and f.id in u.padre.annidate:   # annidata sorella
                    chiamato = u.padre.annidate[f.id]
                elif f.id in funzioni_mod[u.modulo]:                     # funzione dello stesso modulo
                    chiamato = funzioni_mod[u.modulo][f.id]
                elif f.id in import_nomi[u.modulo]:                      # funzione importata
                    target, originale = import_nomi[u.modulo][f.id]
                    chiamato = funzioni_mod.get(target, {}).get(originale)
                if chiamato is None:                                     # Classe(...) -> costruttore
                    c = classe_di(f.id, u.modulo)
                    if c and f"{classi[c].modulo}.{c}.__init__" in unita:
                        chiamato = f"{classi[c].modulo}.{c}.__init__"
            elif isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
                proprietario = u.classe if f.value.id == "self" else tipi_locali.get(f.value.id)
                if proprietario:                                         # self.metodo() o oggetto.metodo()
                    candidato = f"{classi[proprietario].modulo}.{proprietario}.{f.attr}"
                    chiamato = candidato if candidato in unita else None
            if chiamato:
                risolte[id(n)] = chiamato
                chiamate.setdefault((u.uid, chiamato), [])
                if n.lineno not in chiamate[(u.uid, chiamato)]:
                    chiamate[(u.uid, chiamato)].append(n.lineno)

    # 3. entry point e raggiungibilita': visita del grafo a partire da ogni blocco __main__
    blocchi = [uid for uid, u in unita.items() if u.tipo == "blocco"]
    raggiungibili_da = {e: _raggiungibili(chiamate, [e]) for e in blocchi}
    entry = sorted(blocchi, key=lambda e: (-len(raggiungibili_da[e]), e))
    raggiungibili = set().union(*raggiungibili_da.values()) if blocchi else set()
    return Modello(radice, moduli, classi, unita, chiamate, risolte, entry, raggiungibili, raggiungibili_da)


def chiamati(modello: Modello, uid: str) -> list:
    """Unita' chiamate da `uid`, nell'ordine della prima riga di chiamata."""
    archi = [(min(r), b) for (a, b), r in modello.chiamate.items() if a == uid and b != uid]
    return [b for _, b in sorted(archi)]


def contenitore(modello: Modello, modulo: str) -> str:
    """Package del modulo (cartella di src/), oppure il modulo stesso se sta alla radice di src/."""
    return modello.moduli[modulo]["package"] or modulo


def corpo_entry(modello: Modello, entry: str) -> str:
    """Unita' che contiene la logica dell'entry point: il blocco __main__ stesso oppure, se il blocco
    si limita a chiamare una funzione (es. `main()`), quella funzione."""
    u = modello.unita[entry]
    corpo = [s for s in u.nodo.body if not isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))]
    if len(corpo) == 1 and isinstance(corpo[0], ast.Expr) and isinstance(corpo[0].value, ast.Call):
        chiamato = modello.risolte.get(id(corpo[0].value))
        if chiamato and modello.unita[chiamato].modulo == u.modulo:
            return chiamato
    return entry
