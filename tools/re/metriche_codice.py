"""Reverse engineering di FADE: metriche e tabelle del documento, ricavate con il modulo ast.

Produce, per la cartella src/ indicata:
  inventario.csv     SLO .py: righe, unita' (funzioni, metodi, funzioni annidate, blocchi __main__)
  unita.csv          per unita': righe, complessita' ciclomatica di McCabe, fan-in, fan-out,
                     raggiungibilita' dagli entry point
  chiamate.csv       archi del call graph con la riga del punto di chiamata

Uso (dalla radice del repository):
  python tools/re/metriche_codice.py --src src --out tools/re/out

I diagrammi non li produce questo script ma genera_diagrammi.py.

Limiti: le chiamate sono risolte per nome diretto, su self e su variabili assegnate
dal costruttore di una classe del progetto; non sono risolte chiamate tramite getattr,
callback o catene di attributi.
"""
from __future__ import annotations

import argparse
import ast
import csv
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

ENTRY_MAIN = "main.__main__"
ENTRY_RQ1 = "run_analysis_rq1.__main__"


@dataclass
class Unit:
    uid: str                 # es. "MutationOperator.add_noise", "main.__main__"
    module: str              # nome del modulo (stem del file)
    path: str                # percorso relativo a src/
    lineno: int
    end_lineno: int
    node: ast.AST
    cls: str | None = None   # classe di appartenenza (metodi)
    parent: str | None = None  # unita' che la contiene (funzioni annidate)
    calls: list[tuple[str, int]] = field(default_factory=list)

    @property
    def loc(self) -> int:
        return self.end_lineno - self.lineno + 1


def count_lines(path: Path) -> int:
    """Righe del file come le mostra un editor (l'ultima conta anche senza a capo)."""
    text = path.read_text(encoding="utf-8")
    return len(text.splitlines())


def mccabe(node: ast.AST) -> int:
    """v(G) = predicati + 1. Non entra nelle funzioni annidate (sono unita' a se')."""
    cc = 1

    def visit(n: ast.AST, top: bool) -> None:
        nonlocal cc
        if not top and isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            return
        if isinstance(n, (ast.If, ast.IfExp, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.Assert)):
            cc += 1
        elif isinstance(n, ast.BoolOp):
            cc += len(n.values) - 1
        elif isinstance(n, ast.comprehension):
            cc += 1 + len(n.ifs)
        elif isinstance(n, ast.match_case):
            cc += 1
        for child in ast.iter_child_nodes(n):
            visit(child, False)

    visit(node, True)
    return cc


class Model:
    def __init__(self, src: Path):
        self.src = src
        self.units: dict[str, Unit] = {}
        self.classes: dict[str, dict] = {}            # nome -> {module, node, methods, bases}
        self.module_funcs: dict[str, set[str]] = defaultdict(set)
        self.imports: dict[str, dict[str, str]] = defaultdict(dict)  # modulo -> alias -> uid/classe
        self.files: list[Path] = sorted(p for p in src.rglob("*.py") if p.name != "__init__.py")
        self.trees = {p: ast.parse(p.read_text(encoding="utf-8")) for p in self.files}

    # ---------------------------------------------------------------- raccolta
    def collect(self) -> None:
        for path, tree in self.trees.items():
            mod = path.stem
            rel = path.relative_to(self.src).as_posix()
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    self._add_function(node, mod, rel, prefix=mod)
                    self.module_funcs[mod].add(node.name)
                elif isinstance(node, ast.ClassDef):
                    self.classes[node.name] = {
                        "module": mod, "node": node, "path": rel,
                        "bases": [ast.unparse(b) for b in node.bases],
                        "methods": [],
                    }
                    for item in node.body:
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            uid = self._add_function(item, mod, rel, prefix=node.name, cls=node.name)
                            self.classes[node.name]["methods"].append(uid)
                elif isinstance(node, ast.If) and self._is_main_guard(node):
                    uid = f"{mod}.__main__"
                    self.units[uid] = Unit(uid, mod, rel, node.lineno, node.end_lineno, node)
        # import "from x.y import nome"
        for path, tree in self.trees.items():
            mod = path.stem
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    src_mod = node.module.split(".")[-1]
                    for alias in node.names:
                        name = alias.asname or alias.name
                        if alias.name in self.classes:
                            self.imports[mod][name] = alias.name
                        elif alias.name in self.module_funcs.get(src_mod, ()):
                            self.imports[mod][name] = f"{src_mod}.{alias.name}"

    def _add_function(self, node, mod, rel, prefix, cls=None, parent=None) -> str:
        uid = f"{prefix}.{node.name}"
        self.units[uid] = Unit(uid, mod, rel, node.lineno, node.end_lineno, node, cls=cls, parent=parent)
        for child in ast.walk(node):
            if child is not node and isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if self._direct_parent_function(node, child):
                    self._add_function(child, mod, rel, prefix=f"{uid}", cls=cls, parent=uid)
        return uid

    @staticmethod
    def _direct_parent_function(outer, inner) -> bool:
        for n in ast.walk(outer):
            if n is not outer and isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if inner in list(ast.walk(n)) and n is not inner:
                    return False
        return True

    @staticmethod
    def _is_main_guard(node: ast.If) -> bool:
        t = node.test
        return (isinstance(t, ast.Compare) and isinstance(t.left, ast.Name) and t.left.id == "__name__"
                and any(isinstance(c, ast.Constant) and c.value == "__main__" for c in t.comparators))

    # ---------------------------------------------------------------- chiamate
    def resolve_calls(self) -> None:
        for unit in self.units.values():
            ctor_vars: dict[str, str] = {}
            nested = {u.uid.rsplit(".", 1)[1]: u.uid for u in self.units.values() if u.parent == unit.uid}
            own_nodes = self._own_nodes(unit.node)
            for n in own_nodes:  # variabili assegnate da un costruttore del progetto
                if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call):
                    cname = self._class_of_call(unit, n.value.func)
                    if cname:
                        for t in n.targets:
                            if isinstance(t, ast.Name):
                                ctor_vars[t.id] = cname
            for n in own_nodes:
                if not isinstance(n, ast.Call):
                    continue
                target = self._resolve(unit, n.func, ctor_vars, nested)
                if target and target in self.units:
                    unit.calls.append((target, n.lineno))

    def _own_nodes(self, root: ast.AST) -> list[ast.AST]:
        out = []

        def visit(n, top):
            if not top and isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                return
            out.append(n)
            for c in ast.iter_child_nodes(n):
                visit(c, False)

        visit(root, True)
        return out

    def _class_of_call(self, unit: Unit, func: ast.AST) -> str | None:
        if isinstance(func, ast.Name):
            name = self.imports[unit.module].get(func.id, func.id)
            if name in self.classes:
                return name
        return None

    def _resolve(self, unit, func, ctor_vars, nested) -> str | None:
        if isinstance(func, ast.Name):
            if func.id in nested:
                return nested[func.id]
            cname = self._class_of_call(unit, func)
            if cname:
                return f"{cname}.__init__"
            imported = self.imports[unit.module].get(func.id)
            if imported:
                return imported
            if func.id in self.module_funcs.get(unit.module, ()):
                return f"{unit.module}.{func.id}"
            return None
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            obj = func.value.id
            if obj == "self" and unit.cls:
                return f"{unit.cls}.{func.attr}"
            if obj in ctor_vars:
                return f"{ctor_vars[obj]}.{func.attr}"
        return None

    # ---------------------------------------------------------------- metriche
    def reachable(self, entry: str) -> set[str]:
        seen, stack = set(), [entry]
        while stack:
            u = stack.pop()
            if u in seen or u not in self.units:
                continue
            seen.add(u)
            stack.extend(t for t, _ in self.units[u].calls)
        return seen

    def fan(self) -> tuple[dict[str, int], dict[str, int]]:
        fin, fout = defaultdict(set), defaultdict(set)
        for u in self.units.values():
            for t, _ in u.calls:
                if t != u.uid:
                    fout[u.uid].add(t)
                    fin[t].add(u.uid)
        return ({k: len(fin[k]) for k in self.units}, {k: len(fout[k]) for k in self.units})


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="src", type=Path)
    ap.add_argument("--out", default=Path("tools/re/out"), type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    model = Model(args.src)
    model.collect()
    model.resolve_calls()
    fin, fout = model.fan()
    reach = model.reachable(ENTRY_MAIN) | model.reachable(ENTRY_RQ1)
    unreachable = {u for u in model.units if u not in reach}

    inv = []
    for p in model.files:
        rel = p.relative_to(args.src).as_posix()
        n_units = sum(1 for u in model.units.values() if u.path == rel)
        inv.append({"file": rel, "righe": count_lines(p), "unita": n_units})
    write_csv(args.out / "inventario.csv", inv)

    rows = []
    for uid, u in sorted(model.units.items(), key=lambda kv: (kv[1].path, kv[1].lineno)):
        cc = mccabe(u.node)
        rows.append({"unita": uid, "file": u.path, "riga": u.lineno, "righe": u.loc, "CC": cc,
                     "fan_in": fin[uid], "fan_out": fout[uid],
                     "raggiungibile": "si" if uid in reach else "no"})
    write_csv(args.out / "unita.csv", rows)

    calls = []
    for uid, u in sorted(model.units.items(), key=lambda kv: (kv[1].path, kv[1].lineno)):
        for t, line in sorted(u.calls, key=lambda c: c[1]):
            calls.append({"chiamante": uid, "chiamata": t, "file": u.path, "riga": line})
    write_csv(args.out / "chiamate.csv", calls)

    print(f"{len(model.files)} file, {len(model.units)} unità, {len(unreachable)} non raggiungibili:")
    for u in sorted(unreachable):
        print(f"  - {u}")
    print(f"Output in {args.out}")


if __name__ == "__main__":
    main()
