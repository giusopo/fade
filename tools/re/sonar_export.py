"""Esporta da un server SonarQube le issue e le misure del progetto FADE.

Uso (dopo l'analisi, vedi tools/re/README.md):
  $env:SONAR_TOKEN = "<token utente o di analisi>"
  python tools/re/sonar_export.py --out tools/re/out

Scrive sonar_issues.csv (una riga per issue aperta), sonar_regole.csv (conteggio per regola),
sonar_misure.csv (misure per file), sonar_hotspots.csv (security hotspot) e stampa un riepilogo.
Solo libreria standard.
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

MEASURES = ["ncloc", "functions", "complexity", "cognitive_complexity", "code_smells", "bugs",
            "vulnerabilities", "security_hotspots", "duplicated_lines_density", "sqale_index",
            "sqale_rating", "comment_lines_density"]


def api(host: str, token: str, path: str, **params) -> dict:
    url = f"{host.rstrip('/')}/api/{path}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url)
    req.add_header("Authorization", "Basic " + base64.b64encode(f"{token}:".encode()).decode())
    with urllib.request.urlopen(req) as resp:
        return json.load(resp)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.environ.get("SONAR_HOST_URL", "http://localhost:9000"))
    ap.add_argument("--project", default="fade")
    ap.add_argument("--out", default=Path("tools/re/out"), type=Path)
    args = ap.parse_args()
    token = os.environ["SONAR_TOKEN"]
    args.out.mkdir(parents=True, exist_ok=True)

    issues, page = [], 1
    while True:
        r = api(args.host, token, "issues/search", componentKeys=args.project, resolved="false",
                ps=500, p=page, additionalFields="rules")
        rules = {x["key"]: x["name"] for x in r.get("rules", [])}
        for i in r["issues"]:
            issues.append({
                "tipo": i.get("type", ""),
                "severita": i.get("severity", ""),
                "impatto": ";".join(f"{x['softwareQuality']}:{x['severity']}" for x in i.get("impacts", [])),
                "regola": i["rule"],
                "nome_regola": rules.get(i["rule"], ""),
                "file": i["component"].split(":", 1)[-1],
                "riga": i.get("line", ""),
                "messaggio": i["message"],
                "effort": i.get("effort", ""),
            })
        if page * 500 >= r["paging"]["total"]:
            break
        page += 1
    issues.sort(key=lambda x: (x["file"], int(x["riga"] or 0)))
    fields = ["tipo", "severita", "impatto", "regola", "nome_regola", "file", "riga", "messaggio", "effort"]
    with (args.out / "sonar_issues.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(issues)

    per_rule = Counter((i["regola"], i["nome_regola"], i["tipo"], i["severita"]) for i in issues)
    with (args.out / "sonar_regole.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["regola", "nome_regola", "tipo", "severita", "occorrenze"])
        for (rule, name, typ, sev), n in per_rule.most_common():
            w.writerow([rule, name, typ, sev, n])

    tree = api(args.host, token, "measures/component_tree", component=args.project,
               metricKeys=",".join(MEASURES), qualifiers="FIL", ps=500)
    with (args.out / "sonar_misure.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file"] + MEASURES)
        proj = api(args.host, token, "measures/component", component=args.project, metricKeys=",".join(MEASURES))
        values = {m["metric"]: m.get("value", "") for m in proj["component"]["measures"]}
        w.writerow(["(progetto)"] + [values.get(m, "") for m in MEASURES])
        for comp in sorted(tree["components"], key=lambda c: c["path"]):
            values = {m["metric"]: m.get("value", "") for m in comp["measures"]}
            w.writerow([comp["path"]] + [values.get(m, "") for m in MEASURES])

    hotspots = api(args.host, token, "hotspots/search", project=args.project, ps=100)
    with (args.out / "sonar_hotspots.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["categoria", "probabilita", "file", "riga", "messaggio"])
        for h in hotspots.get("hotspots", []):
            w.writerow([h.get("securityCategory", ""), h.get("vulnerabilityProbability", ""),
                        h["component"].split(":", 1)[-1], h.get("line", ""), h["message"]])

    print(f"{len(issues)} issue aperte: " + ", ".join(f"{t} {n}" for t, n in Counter(i['tipo'] for i in issues).items()))
    print(f"{len(hotspots.get('hotspots', []))} security hotspot")
    for (rule, name, typ, sev), n in per_rule.most_common():
        print(f"  {n:3d}  {typ:<13} {sev:<8} {rule:<14} {name}")


if __name__ == "__main__":
    main()
