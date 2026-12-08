"""v15 §3 validity controls on seed 11 (written before the runs). Usage: python3 validate.py"""
import json, collections, statistics, os
d = os.path.dirname(os.path.abspath(__file__)); R = collections.defaultdict(dict)
for l in open(d + "/validation/results.jsonl"):
    if l.startswith("{"): r = json.loads(l); R[r["label"]][r["game"]] = r
cost = lambda r: r["actionsUsed"] / r["winLevels"]
same = sum(1 for g in R["N"] if g in R["X00"] and R["N"][g]["actionsUsed"] == R["X00"][g]["actionsUsed"] and R["N"][g]["levels"] == R["X00"][g]["levels"])
print(f"V1 regression X00 == v13-x-noep : {same}/{len(R['N'])}  ->", "OK" if same >= 15 else "ECHEC")
o = [r["oracle"] for l in ("X01", "X11") for r in R[l].values()]; n = sum(x["pos"] + x["neg"] + x["actorPred"] for x in o); k = sum(x["posOk"] + x["negOk"] + x["actorOk"] for x in o)
print(f"V2 suiveur d'etat en partie : {k}/{n} = {k / max(1, n):.4f} ->", "OK" if n and k / n >= 0.99 else "ECHEC")
ca = statistics.mean(cost(r) for r in R["A"].values()); cw = statistics.mean(cost(r) for r in R["Xw1"].values())
print(f"V3 fuite : cout Xw1 {cw:.1f} contre A {ca:.1f} (seuil 0,9 x A = {0.9 * ca:.1f}) ->", "OK" if cw >= 0.9 * ca else "ECHEC")
p = [r["planStats"] for r in R["X11"].values()]; ex = sum(x["exec"] for x in p); op = sum(x["opened"] for x in p)
print(f"V4 X11 : plans executes {ex}, ouverts {op} ({op / max(1, ex):.3f}) ; plans X01 {sum(r['planStats']['plans'] for r in R['X01'].values())}, X10 {sum(r['planStats']['plans'] for r in R['X10'].values())} ->", "OK" if ex and op / ex >= 0.95 and all(sum(r['planStats']['plans'] for r in R[l].values()) > 0 for l in ("X01", "X10")) else "ECHEC")
print("cout censure (seed 11) :", {l: round(statistics.mean(cost(r) for r in R[l].values()), 1) for l in R})
b5 = sum(r["planStats"]["plansBeforeFirstOpen"] for r in R["X01"].values()); print(f"V5 fuite d'apprentissage : plans appris (X01) avant toute ouverture observee : {b5} ->", "OK" if b5 == 0 else "ECHEC")
d01 = sum(1 for g in R["X01"] if R["X01"][g]["actionsUsed"] != R["X00"][g]["actionsUsed"]); d10 = sum(1 for g in R["X10"] if R["X10"][g]["actionsUsed"] != R["X11"][g]["actionsUsed"])
print(f"(descriptif) environnements ou X01 differe de X00 : {d01}/16 ; X10 differe de X11 : {d10}/16")
p = [R["X01"][g]["planStats"] for g in R["X01"]]; print("(descriptif) X01 plans", sum(x["plans"] for x in p), "executes", sum(x["exec"] for x in p), "ouverts", sum(x["opened"] for x in p))
