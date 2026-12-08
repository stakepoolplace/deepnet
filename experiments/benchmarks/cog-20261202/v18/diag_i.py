"""DIAGNOSTIC POST-HOC (non préenregistré) : la règle plafond R (main ∧ égalité) a-t-elle une longueur de description plus courte que celle trouvée par le moteur (échec de recherche, I) ou plus longue (échec de l'objectif MDL sur tous les événements) ? P1, L1, N=400, graine 11."""
import sys, os, json
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, c2lib, lang
from c2_run import load, prep_env
ceil = {}
for l in open("results-c2-ceil.jsonl"):
    r = json.loads(l)
    if r.get("seed") == 11: ceil[r["env"]] = r
for e in sys.argv[1:]:
    d = load(e); ls, env, sets = prep_env(e, d); tr, te = sets[11]; ds = lang.Dataset([x["P1"] for x in tr[:400]], "L1"); ds.build(); m = lang.induce(ds)
    by = {l["name"]: l for l in ds.lits}; a = ceil[e]["attr"]; eqn = ("eq", a, a); best = None
    for yv in (56, 57):
        n = ("cY", "y", yv)
        if n in by and eqn in by:
            b, p, _ = lang.mdl_of(ds, [by[n], by[eqn]])
            if best is None or b < best[0]: best = (b, yv, p)
    null = lang.mdl_of(ds, [])[0] if True else None
    h = m.stages[0][0]; ng = sum(1 for x in tr[:400] if x["truth"]["gate"]); pos = int(ds.y.sum())
    allb = [round(lang.mdl_of(ds, [by[("cY", "y", yv)], by[eqn]])[0], 1) for yv in (56, 57) if ("cY", "y", yv) in by and eqn in by]
    print(e, env.label(), "| y positifs %d/400, gate %d | bits : engine %.1f %s | R(main∧eq %s) %s | nul %.1f" % (pos, ng, h.bits, h.names(), a, allb, null), flush=True)
print("\n-- résidu après les étages : gain MDL de R par rapport au modèle nul, et règles des étages 2-3 --")
for e in sys.argv[1:]:
    d = load(e); ls, env, sets = prep_env(e, d); tr, te = sets[11]; ds = lang.Dataset([x["P1"] for x in tr[:400]], "L1"); ds.build(); m = lang.induce(ds)
    by = {l["name"]: l for l in ds.lits}; a = ceil[e]["attr"]; eqn = ("eq", a, a); mask = np.ones(ds.N, bool); out = []
    for si, st in enumerate(m.stages):
        gains = []
        for yv in (56, 57):
            n = ("cY", "y", yv)
            if n in by and eqn in by: gains.append(round(lang.mdl_of(ds, [], mask)[0] - lang.mdl_of(ds, [by[n], by[eqn]], mask)[0], 1))
        out.append((si + 1, str(st[0].names()), "gain R sur le résidu %s" % gains, "couvre %d événements dont %d de la tranche" % (int((st[0].b & mask).sum()), int(sum(1 for i, x in enumerate(tr[:400]) if x["truth"]["gate"] and st[0].b[i] and mask[i])))))
        mask = mask & ~st[0].b
    print(e, "R=", a, out)
