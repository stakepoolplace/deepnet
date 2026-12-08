"""v18 C4 : conditions préenregistrées (PREREGISTRATION_V18_C4.md). Perception P2 (clés sans collision) ; réponse locale y_loc (apprise et évaluée, mêmes définitions pour toutes les conditions).
Usage : python3 c4_run.py <sortie.jsonl> <graines> [env...]"""
import sys, os, json, time, collections, copy
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import c2lib, lang, lang3, lang4, rekey
from c2_run import load, lvl_succ, prep_env, ATTR_SETS
from c2_gen import EXU, DATA
N = 400; CAP = 8
def sig(ev, i, ds):
    j = ds.xi[i]; return (int(ds.attr["col"][i, j]), int(ds.attr["shp"][i, j]), int(ds.attr["n"][i, j])) if ds.xvalid[i] else None
def balanced(events, labels, n, cap=CAP):
    """Plafond de CAP événements par cellule (signature de l'entité cliquée, étiquette) — information accessible à l'agent."""
    ds = lang.Dataset([x["P2"] for x in events], "L1"); cnt = collections.Counter(); out = []
    for i, x in enumerate(events):
        s = sig(x, i, ds)
        if s is None: continue
        k = (s, labels[i])
        if cnt[k] >= cap: continue
        cnt[k] += 1; out.append(i)
        if len(out) >= n: break
    return out
def mk(events, yloc=None):
    ds = lang.Dataset([x["P2"] for x in events], "L1"); ds.y = np.array(rekey.y_local([x["P2"] for x in events]), bool) if yloc is None else yloc; ds.build(); return ds
def targets_for(env, ds):
    by = {l["name"] for l in ds.lits}; attrs = ATTR_SETS.get(env.P, set()); T = set()
    for hz in (("cY", "y", 56), ("cY", "y", 57), ("cY", "x", 3), ("cY", "x", 4)):
        for a in attrs:
            if hz in by and ("eq", a, a) in by: T.add(tuple(sorted([hz, ("eq", a, a)], key=str)))
    return T
def rule_flags(names_list, env):
    P = ATTR_SETS.get(env.P, set()); Q = ATTR_SETS.get(env.Q, set()); A = set()
    for nm in names_list:
        for n in nm:
            if n[0] == "eq": A |= {n[1], n[2]}
    return {"has_rel": bool(A), "rel_P": bool(A & P and not A & Q), "rel_Q": bool(A & Q and not A & P), "rel_mixed": bool(A & P and A & Q)}
def pipeline(cond, tr, tr_full, te, env, ls):
    kw = dict(); t0 = time.time(); tg = None
    if cond in ("E", "F"):
        cls_full = lang4.consequences([x["P2"] for x in tr_full]); idx = balanced(tr_full, cls_full, N); tr = [tr_full[i] for i in idx]
    elif cond == "B3":
        yl = rekey.y_local([x["P2"] for x in tr_full]); idx = balanced(tr_full, yl, N); tr = [tr_full[i] for i in idx]
    ds = mk(tr); tg = targets_for(env, ds); dte = mk(te); gate = np.array([x["truth"]["gate"] for x in te]) & dte.xvalid
    info = {"ntrain": len(tr), "ntrain_gate": sum(1 for x in tr if x["truth"]["gate"])}
    if cond in ("A", "B3", "A4", "A15", "O", "A0"):
        if cond == "A0":      # étiquette v17 d'origine (clé de case) sur P1, évaluation sur y_loc
            ds0 = lang.Dataset([x["P1"] for x in tr], "L1"); ds0.build(); m, trace = lang4.induce4(ds0, targets=tg); p = m.predict(lang.Dataset([x["P1"] for x in te], "L1")); models = [("global", m, trace)]; budgets = [lang.EVAL_BUDGET]
        else:
            b = lang.EVAL_BUDGET * (4 if cond == "A4" else 1.5 if cond == "A15" else 1); nl = 3 * lang.NLIT_KIND if cond == "A4" else lang.NLIT_KIND
            mask0 = (np.array([x["truth"]["gate"] for x in tr]) & ds.xvalid) if cond == "O" else None
            m, trace = lang4.induce4(ds, budget=int(b), targets=tg, nlit_kind=nl, mask0=mask0); p = m.predict(dte); models = [("global", m, trace)]; budgets = [int(b)]
        evals = m.evals; nprob = 1; gc = None
    else:
        gran = "Bm" if cond == "Bm" else "J"; pool = "comp" if cond in ("D", "F") else "marg"; mult = cond == "Cx"
        pms, cls = lang4.induce_decomposed(ds, gran, pool=pool, mult=mult, targets=tg); p = lang4.predict_y(pms, dte, gran); models = [(pm["name"], pm["model"], pm["trace"]) for pm in pms]; budgets = [pm["budget"] for pm in pms]
        evals = sum(pm["model"].evals for pm in pms); nprob = len(pms)
        # classe de l'ouverture de porte (mesure privilégiée) : pureté de la décomposition
        go = [c for c, x in zip(cls, tr) if x["truth"]["gate"] and x["truth"]["prog"] and not c[4]]; gc = None
        if go:
            mod, nm = collections.Counter(go).most_common(1)[0]; inc = [x["truth"]["gate"] and x["truth"]["prog"] for c, x in zip(cls, tr) if c == mod]
            info.update({"gate_class": str(mod), "gate_complete": nm / len(go), "gate_precise": sum(inc) / len(inc), "gate_class_n": len(inc)}); gc = mod
    y = dte.y
    def q(mask):
        if mask.sum() and y[mask].sum() and (~y[mask]).sum(): return lang.balanced_acc(p[mask], y[mask])
        return (float("nan"),) * 3
    lv = np.array([x["truth"]["level"] for x in te]); sc = np.array([(ls.get(x["truth"]["level"]) or 0) != 0 for x in te]); other = (~np.array([x["truth"]["gate"] for x in te])) & dte.xvalid
    Q, tpr, tnr = q(gate); r = {"n_slice": int(gate.sum()), "n_pos": int(y[gate].sum()), "n_neg": int((~y[gate]).sum()), "Q": Q, "tpr": tpr, "tnr": tnr, "Q_succ1": q(gate & sc)[0], "n_pos_succ1": int(y[gate & sc].sum()), "n_neg_succ1": int((~y[gate & sc]).sum()),
         "Q_lv01": q(gate & (lv < 2))[0], "Q_lv2p": q(gate & (lv >= 2))[0], "Q_other": q(other)[0], "acc_other": float(((p[other] >= .5) == y[other]).mean()) if other.sum() else float("nan"), "n_other": int(other.sum())}
    names = [[st[0].names() for st in m.stages] for _, m, _ in models]; flat = [nm for L_ in names for nm in L_]
    r.update(rule_flags(flat, env)); r.update(info); r.update({"cond": cond, "nprob": nprob, "evals": int(evals), "budgets": budgets, "time": round(time.time() - t0, 1), "rules": [[str(n) for n in L_[:3]] for L_ in names][:7], "names": [n for n, _, _ in models]})
    # audit de la règle correcte (problème de la classe de porte, ou global) : espace, génération, évaluation, conservation, sélection
    tm = [(n, m, tr_) for n, m, tr_ in models if (gc is not None and n == "J" + str(gc)) or cond in ("A", "B3", "A4", "A15", "O", "A0")]
    if tm and tg:
        n, m, trc = tm[0]; r["audit"] = {"representable": True, "n_targets": len(tg), "in_pool": any(all(l in s["pool"] for l in t) for s in trc for t in tg), "evaluated": any(t in s["rec"] for s in trc for t in tg),
                                            "kept": any(set(t) <= set(h.names()) for st in m.stages for h in st for t in tg), "selected": any(set(t) <= set(st[0].names()) for st in m.stages for t in tg)}
    elif tg is not None and not tg: r["audit"] = {"representable": False}
    return r
CONDS = ("A0", "A", "B3", "A4", "A15", "Bm", "C", "Cx", "D", "E", "F", "O")
def job(a):
    e, seeds, out = a; rows = []
    try:
        d = load(e); ls, env, sets = prep_env(e, d)
        for sd in seeds:
            tr_all, te = sets[sd]; tr_full = rekey.to_P2(c2lib.uniq(d["train"][sd])); trs = rekey.to_P2(tr_all[:N]); tes = rekey.to_P2(te)
            for cond in CONDS:
                cc = "C" if cond == "Cx" else cond
                r = pipeline(cond, trs, tr_full, tes, env, ls); r.update({"env": e, "seed": sd, "env_P": env.P, "env_Q": env.Q}); rows.append(r)
        with open(out, "a") as f:
            for r in rows: f.write(json.dumps(r, default=str) + "\n")
        return e, "ok"
    except Exception as ex:
        import traceback; return e, "ERR " + traceback.format_exc()[-400:]
if __name__ == "__main__":
    from multiprocessing import Pool
    out = sys.argv[1]; seeds = tuple(int(x) for x in sys.argv[2].split(",")); only = sys.argv[3:]
    if os.environ.get("C2SALT"): c2lib.SALT = os.environ["C2SALT"]
    envs = [e for e in (only or EXU) if os.path.exists(os.path.join(DATA, e + ".pkl"))]
    with Pool(8) as p:
        for r in p.imap_unordered(job, [(e, seeds, out) for e in envs], chunksize=1): print(*r, flush=True)
