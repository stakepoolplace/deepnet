"""v18 C3 / audit de l'objectif d'induction (DIAGNOSTIC sur les données C2, qui sont diagnostiques). Copie instrumentée de lang.induce_stage (vérifiée identique au moteur) qui
trace, pour une règle cible [cY(y, y_main) ∧ eq(a,a)] : (1) la règle est-elle générée (littéraux existants, dans le pool, paire évaluée avant épuisement du budget) ; (2) comment est-elle évaluée
(bits contre modèle nul, positivité, collision d'extension) ; (3) est-elle éliminée (rang) ; (4) gagnerait-elle avec une étiquette restreinte aux portes (discrimination des expériences)."""
import sys, os, json, math, collections
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, c2lib, lang
from c2_run import load, prep_env, ATTR_SETS
from lang import mdl_of, Hyp, LIT_BITS, NLIT_KIND, BEAM, DEPTH, KBMA, EVAL_BUDGET
def audit_stage(ds, budget, mask, targets):
    evals = 0; best = {}; rec = {}
    def ev(lits):
        nonlocal evals
        evals += 1; bits, probs, b = mdl_of(ds, lits, mask); h = Hyp(lits, bits, probs, b); k = h.ext
        names = tuple(sorted((l["name"] for l in lits), key=str))
        if names in targets: rec[names] = {"bits": bits, "pos_ok": bool(probs[True] > probs[False] + 0.05), "p_true": probs[True], "p_false": probs[False], "n_body": int((b & ds.xvalid & (mask if mask is not None else True)).sum()), "evals_at": evals}
        if lits and probs[True] <= probs[False] + 0.05: return h
        if k not in best or best[k].bits > bits: best[k] = h
        return h
    root = ev([]); first = []
    for l in ds.lits:
        if evals >= budget: break
        first.append((ev([l]), l))
    first.sort(key=lambda t: t[0].bits); pool = []; perkind = {}
    for h, l in first:
        kd = l["name"][0][:2] if l["kind"] != "const" else l["name"][0]
        if kd in ('eq', 'ne', 'lt', 'Re', 'No', 'La', 'Ch', 'Se') or perkind.get(kd, 0) < NLIT_KIND: perkind[kd] = perkind.get(kd, 0) + 1; pool.append(l)
    pool_names = [l["name"] for l in pool]; frontier = []
    for i, l1 in enumerate(pool):
        for l2 in pool[i + 1:]:
            if evals >= budget: break
            frontier.append(ev([l1, l2]))
    frontier.sort(key=lambda h: h.bits); frontier = frontier[:BEAM]
    for d in range(2, DEPTH):
        nxt = []
        for h in frontier:
            used = set(h.names())
            for l in pool:
                if l["name"] in used: continue
                if evals >= budget: break
                nxt.append(ev(h.lits + [l]))
        nxt.sort(key=lambda h: h.bits); frontier = nxt[:BEAM]
        if evals >= budget: break
    hs = sorted(best.values(), key=lambda h: h.bits)[:KBMA]
    return hs, evals, rec, pool_names, root.bits, [h.names() for h in hs]
def audit(e, sd=11, N=400):
    d = load(e); ls, env, sets = prep_env(e, d); tr, te = sets[sd]; evs = [x["P1"] for x in tr[:N]]; ds = lang.Dataset(evs, "L1"); ds.build()
    by = {l["name"]: l for l in ds.lits}; attrs = ATTR_SETS.get(env.P, set()); ys = [n for n in ((("cY", "y", 56), ("cY", "y", 57))) if n in by]
    targets = {tuple(sorted([y, ("eq", a, a)], key=str)) for y in ys for a in attrs if ("eq", a, a) in by}
    out = {"env": e, "seed": sd, "P": env.P, "n_targets": len(targets), "lits": len(ds.lits)}
    if not targets: out["cat"] = "1:non_generee (littéral absent)"; return out
    mask = np.ones(ds.N, bool); stages = []
    for s in range(3):
        if mask.sum() < 8: break
        hs, ev, rec, pool, nullbits, tops = audit_stage(ds, EVAL_BUDGET // 3, mask, targets)
        stages.append({"stage": s + 1, "evals": ev, "pool": len(pool), "null_bits": nullbits, "top": [str(t) for t in tops[:2]], "top_bits": hs[0].bits if hs else None, "rec": {str(k): {kk: (round(vv, 1) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in rec.items()}, "in_pool": {str(t): all(n in pool for n in t) for t in targets}, "budget_exhausted": ev >= EVAL_BUDGET // 3})
        if not hs or not hs[0].lits: break
        mask = mask & ~hs[0].b
    out["stages"] = stages
    # étiquette restreinte aux portes (instrument) : la règle gagne-t-elle contre le nul et contre la meilleure règle concurrente sur les seules portes ?
    gate = np.array([x["truth"]["gate"] for x in tr[:N]]) & ds.xvalid
    if gate.sum() >= 10:
        bits_t = min((mdl_of(ds, [by[n] for n in t], gate)[0] for t in targets)); nb = mdl_of(ds, [], gate)[0]; out["gate_only"] = {"n": int(gate.sum()), "pos": int(ds.y[gate].sum()), "true_bits": round(bits_t, 1), "null_bits": round(nb, 1), "gain": round(nb - bits_t, 1)}
    # classification
    recs = [(s["stage"], r) for s in stages for r in s["rec"].values()]
    if not recs: out["cat"] = "1:non_generee (paire jamais évaluée / hors pool)"
    else:
        stg, r = min(recs, key=lambda t: t[1]["bits"]); first = stages[stg - 1]
        winner_bits = first["top_bits"]
        if not r["pos_ok"]: out["cat"] = "2:evaluee_mais_non_positive"
        elif r["bits"] >= first["null_bits"]: out["cat"] = "2:evaluee_non_competitive (bits ≥ nul : objectif)"
        elif r["bits"] > winner_bits: out["cat"] = "3:evaluee_puis_eliminee (rang)"
        else: out["cat"] = "ok:selectionnee_a_l_etage_%d" % stg
        out["best_stage"] = stg; out["rule_bits"] = round(r["bits"], 1); out["winner_bits"] = round(winner_bits, 1); out["null_bits"] = round(first["null_bits"], 1)
    return out
if __name__ == "__main__":
    from multiprocessing import Pool
    envs = [e for e in sys.argv[1:]]
    with Pool(8) as p, open("c3-audit.jsonl", "w") as f:
        for r in p.imap_unordered(audit, envs, chunksize=1):
            f.write(json.dumps(r) + "\n"); print(r["env"], r.get("cat"), r.get("rule_bits"), r.get("winner_bits"), r.get("null_bits"), r.get("gate_only"), flush=True)
