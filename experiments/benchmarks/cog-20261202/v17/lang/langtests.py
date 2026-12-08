"""v17 : (a) tests de CONFORMITÉ du moteur ; (b) tests cognitifs LANG-01..12 (capacité) selon PREREGISTRATION_V17.md §4. Usage : python3 langtests.py [conf|lang] ."""
import sys, json, random, statistics, itertools
from multiprocessing import Pool
sys.dont_write_bytecode = True
import numpy as np
import world, lang, langbench as B

SEEDS = (1, 2, 3, 4, 5)

# ------------------------------------------------------------------------------------------------------------------------------ utilitaires
def stream(spec, iseed, evseed, n=3000, obs=False):
    w = B.Pair(dict(spec, iseed=iseed), iseed)
    return w, (B.obs_events(w, n, evseed) if obs else B.events(w, n, evseed))

def data(spec, iseed, ntr, nte=600):
    w, tr = stream(spec, iseed, 11); _, te = stream(spec, iseed, 12)
    w2 = B.Pair(dict(spec, iseed=iseed), iseed)
    tr, te = world.unique_split(tr, te, ntr, nte); return w2, tr, te

def Q(m, events, world_):
    d = lang.Dataset(events, m.lang); p = m.predict(d); gk = B.gate_slice(world_, events)
    s = np.array([e["click"] in gk and d.xvalid[i] for i, e in enumerate(events)])
    if s.sum() == 0 or d.y[s].sum() == 0 or (~d.y[s]).sum() == 0: return float("nan"), p, d, s
    return lang.balanced_acc(p[s], d.y[s])[0], p, d, s

def fit(events, L, library=None, budget=None):
    ds = lang.Dataset(events, L); seeds = lang.instantiate(library, ds) if library else None
    return lang.induce(ds, budget=budget or lang.EVAL_BUDGET, seeds=seeds)

def library_from(models, minlits=2):
    lib = []
    for m in models:
        for st in m.stages:
            h = st[0]
            if len(h.lits) >= minlits and h.probs[True] > 0.5: lib.append(lang.abstract_skeleton(h))
    return lib

def has(m, kinds):
    names = [n for st in m.stages for h in st[:1] for n in h.names()]
    return any(n[0] in kinds for n in names)

def attrs_of_eq(m): return {n[1] for st in m.stages for h in st[:1] for n in h.names() if n[0] == "eq"}

def mean(x): x = [v for v in x if v == v]; return float(np.mean(x)) if x else float("nan")

BASE = dict(pairing="shape", role="size", p=3)
PAIRINGS = ("shape", "size", "col")

# ------------------------------------------------------------------------------------------------------------------------------ tests LANG
def t01(seed):
    P = PAIRINGS[seed % 3]; spec = dict(BASE, pairing=P, role="size" if P != "size" else "col", p=3 if P != "size" else 2); w, tr, te = data(spec, seed, 300)   # correctif de banc (addendum) : 2 tailles seulement => p = 2 pour l'appariement par taille
    return {"seed": seed, "pairing": P, "Q_L1": Q(fit(tr, "L1"), te, w)[0], "Q_L0": Q(fit(tr, "L0"), te, w)[0]}

def t02(seed):
    spec = dict(BASE); wA, trA, _ = data(spec, seed, 300); wB, _, teB = data(spec, seed + 100, 300)
    out = {"seed": seed}
    for L in ("L1", "L0"):
        m = fit(trA, L); out["Q_B_" + L] = Q(m, teB, wB)[0]
    return out

def t03(seed): return _cond(seed, 1)
def t04(seed): return _cond(seed, 2)
def _cond(seed, k):
    spec = dict(BASE, cond=k); w, tr, te = data(spec, seed, 400); m = fit(tr, "L1"); names = [n for st in m.stages for h in st[:1] for n in h.names()]
    return {"seed": seed, "Q": Q(m, te, w)[0], "zR": sum(1 for n in names if n[0] == "zR"), "rule": [str(h[0].names()) for h in m.stages]}

def t05(seed):
    spec = dict(BASE, hidden=True); w, tr, te = data(spec, seed, 400); m = fit(tr, "L1")
    return {"seed": seed, "Q": Q(m, te, w)[0], "reg": has(m, ("regEq",)), "rule": [str(h[0].names()) for h in m.stages]}

def t06(seed):
    spec = dict(BASE, arm=True); w, tr, te = data(spec, seed, 400); m = fit(tr, "L1")
    return {"seed": seed, "Q": Q(m, te, w)[0], "temporal": has(m, ("Last", "regEq")), "rule": [str(h[0].names()) for h in m.stages]}

def libshape(seed, n=3, extra=None):
    ms = []
    for i in range(n):
        w, tr, te = data(dict(BASE, **(extra or {})), 1000 + 10 * seed + i, 300); ms.append(fit(tr, "L1"))
    return library_from(ms)

def t07(seed):
    lib = libshape(seed); wrong = _wronglib(seed); spec = dict(BASE, pairing="col"); w, tr, te = data(spec, seed, 60); out = {"seed": seed, "lib_size": len(lib)}
    for name, kw in (("L1", {}), ("L1C", dict(library=lib)), ("L1W", dict(budget=2 * lang.EVAL_BUDGET)), ("L1Cx", dict(library=wrong))): out["Q_" + name] = Q(fit(tr, "L1", **kw), te, w)[0]
    return out

def _wronglib(seed):
    ms = []
    for i in range(3):
        w, tr, te = data(dict(BASE, arm=True), 2000 + 10 * seed + i, 300); ms.append(fit(tr, "L1"))
    return library_from(ms)

def t08(seed):
    libA = libshape(seed); libB = []
    ms = []
    for i in range(3):
        w, tr, te = data(dict(BASE, cond=1, nopair=True), 3000 + 10 * seed + i, 300); ms.append(fit(tr, "L1"))
    libB = library_from(ms, minlits=1)
    lib = libA + libB; spec = dict(BASE, pairing="col", cond=1); w, tr, te = data(spec, seed, 80); out = {"seed": seed, "lib": len(lib)}
    for name, kw in (("L1", {}), ("L1C", dict(library=lib)), ("L1W", dict(budget=2 * lang.EVAL_BUDGET))):
        m = fit(tr, "L1", **kw); out["Q_" + name] = Q(m, te, w)[0]
        if name == "L1C": out["comp"] = has(m, ("zR",)) and bool(attrs_of_eq(m)); out["rule"] = [str(h[0].names()) for h in m.stages]
    return out

def t09(seed):
    spec = dict(BASE, decoy=True); w, trO, _ = data(spec, seed, 300)
    wO = B.Pair(dict(spec, iseed=seed), seed); obs = world.dedup(B.obs_events(wO, 900, 21))[:200]
    wR, rnd, te = data(spec, seed, 200); out = {"seed": seed}
    mO = fit(obs, "L1"); mI = fit(obs + rnd, "L1")
    dk = lambda m: any(n[0] in ("cY", "cX", "zR") and n[1] in ("n",) and False for n in [x for st in m.stages for h in st[:1] for x in h.names()])
    def uses_decoy(m):
        dec = B.Pair(dict(spec, iseed=seed), seed).decoy
        for st in m.stages:
            for n in st[0].names():
                if n[0] in ("cY", "cX", "zR") and n[1] in ("col", "shp", "x", "y", "shpn", "shpr", "w") and (n[2] in (dec["col"], dec["shp"], dec["x"], dec["y"], dec["shpn"], dec["shpr"]) if n[0] != "zR" else n[2] in (dec["col"], dec["shp"], dec["x"], dec["y"])):
                    return True
        return False
    out.update({"Q_obs": Q(mO, te, wR)[0], "Q_int": Q(mI, te, wR)[0], "decoy_obs": uses_decoy(mO), "decoy_int": uses_decoy(mI)}); return out

def t10(seed):
    lib = libshape(seed); spec = dict(BASE, pairing="col", same_shape=True); w = B.Pair(dict(spec, iseed=seed), seed)
    for g in list(w.gates.values()) + list(w.actors.values()): g["shp"] = B.H("shp", 0, g["sz"], 0); g["shpn"] = B.H("shpn", 0, 0); g["shpr"] = B.H("shpr", 0)    # formes identiques partout (analogie de forme sans valeur)
    w2 = w
    tr = world.dedup(B.events(w2, 4000, 11))[:300]; w3 = B.Pair(dict(spec, iseed=seed), seed)
    for g in list(w3.gates.values()) + list(w3.actors.values()): g["shp"] = B.H("shp", 0, g["sz"], 0); g["shpn"] = B.H("shpn", 0, 0); g["shpr"] = B.H("shpr", 0)
    ks = {e["_k"] for e in tr}; te = world.dedup(B.events(w3, 4000, 12), ks)[:500]
    m = fit(tr, "L1", library=lib); eq = attrs_of_eq(m)
    return {"seed": seed, "Q": Q(m, te, w3)[0], "eq_attrs": sorted(eq), "uses_col": "col" in eq}

def t11(seed):
    sp1 = dict(BASE, cond=1, prelit=True); sp2 = dict(BASE, cond=1)
    w1, tr1, te1 = data(sp1, seed, 250); w2, tr2, te2 = data(sp2, seed, 400)
    m = fit(tr1 + tr2, "L1"); out = {"seed": seed}
    lit = [e for e in te2 if e["_lit"]]; unlit = [e for e in te2 if not e["_lit"]]
    def spec_(mm, evs):    # correctif de métrique (addendum) : en contexte sans lampe aucune ouverture n'existe ; on mesure la spécificité (négatifs prédits négatifs) sur la tranche
        _, p, d, s = Q(mm, evs, w2); neg = s & ~d.y
        return float(np.mean(p[neg] < 0.5)) if neg.sum() else float("nan")
    out["Q_lit"] = Q(m, lit, w2)[0]; out["Q_unlit"] = spec_(m, unlit); m1 = fit(tr1, "L1"); out["Q_lit_phase1_only"] = Q(m1, lit, w2)[0]; out["Q_unlit_phase1_only"] = spec_(m1, unlit); return out

def t12(seed):
    lib = libshape(seed); spec = dict(BASE, pairing="col"); Ns = (20, 40, 80, 160, 320); out = {"seed": seed}
    w, trall, te = data(spec, seed, 320)
    for name, kw in (("L1", {}), ("L1C", dict(library=lib)), ("L1W", dict(budget=2 * lang.EVAL_BUDGET))):
        reach = None
        for n in Ns:
            q = Q(fit(trall[:n], "L1", **kw), te, w)[0]
            if q == q and q >= 0.9: reach = n; break
        out["N_" + name] = reach if reach else 10 ** 6
    return out

TESTS = {"LANG-01": t01, "LANG-02": t02, "LANG-03": t03, "LANG-04": t04, "LANG-05": t05, "LANG-06": t06, "LANG-07": t07, "LANG-08": t08, "LANG-09": t09, "LANG-10": t10, "LANG-11": t11, "LANG-12": t12}

def job(a): name, seed = a; return name, TESTS[name](seed)

def verdicts(R):
    V = {}
    g = lambda n, k: [r[k] for r in R[n]]
    V["LANG-01"] = (sum(q >= 0.9 for q in g("LANG-01", "Q_L1")) >= 4 and mean(g("LANG-01", "Q_L1")) - mean(g("LANG-01", "Q_L0")) >= 0.2, {"Q_L1": g("LANG-01", "Q_L1"), "Q_L0": g("LANG-01", "Q_L0")})
    V["LANG-02"] = (mean(g("LANG-02", "Q_B_L1")) >= 0.85 and mean(g("LANG-02", "Q_B_L0")) <= 0.65, {"Q_B_L1": mean(g("LANG-02", "Q_B_L1")), "Q_B_L0": mean(g("LANG-02", "Q_B_L0"))})
    V["LANG-03"] = (mean(g("LANG-03", "Q")) >= 0.85 and sum(z >= 1 for z in g("LANG-03", "zR")) >= 3, {"Q": g("LANG-03", "Q"), "zR": g("LANG-03", "zR")})
    V["LANG-04"] = (mean(g("LANG-04", "Q")) >= 0.80 and sum(z >= 2 for z in g("LANG-04", "zR")) >= 2, {"Q": g("LANG-04", "Q"), "zR": g("LANG-04", "zR")})
    V["LANG-05"] = (mean(g("LANG-05", "Q")) >= 0.85 and sum(g("LANG-05", "reg")) >= 3, {"Q": g("LANG-05", "Q"), "reg": g("LANG-05", "reg")})
    V["LANG-06"] = (mean(g("LANG-06", "Q")) >= 0.85 and sum(g("LANG-06", "temporal")) >= 1, {"Q": g("LANG-06", "Q"), "temporal": g("LANG-06", "temporal")})
    d = lambda n, a, b: mean(g(n, a)) - mean(g(n, b))
    V["LANG-07"] = (d("LANG-07", "Q_L1C", "Q_L1") >= 0.10 and d("LANG-07", "Q_L1C", "Q_L1W") >= 0.05 and d("LANG-07", "Q_L1Cx", "Q_L1") <= 0.03, {k: mean(g("LANG-07", k)) for k in ("Q_L1", "Q_L1C", "Q_L1W", "Q_L1Cx")})
    V["LANG-08"] = (sum(g("LANG-08", "comp")) >= 3 and d("LANG-08", "Q_L1C", "Q_L1") >= 0.10 and d("LANG-08", "Q_L1C", "Q_L1W") >= 0.05, {k: mean(g("LANG-08", k)) for k in ("Q_L1", "Q_L1C", "Q_L1W")} | {"comp": g("LANG-08", "comp")})
    V["LANG-09"] = (sum(not x for x in g("LANG-09", "decoy_int")) >= 4 and mean(g("LANG-09", "Q_int")) >= 0.85, {"decoy_obs": g("LANG-09", "decoy_obs"), "decoy_int": g("LANG-09", "decoy_int"), "Q_obs": mean(g("LANG-09", "Q_obs")), "Q_int": mean(g("LANG-09", "Q_int"))})
    V["LANG-10"] = (mean(g("LANG-10", "Q")) >= 0.85 and sum(g("LANG-10", "uses_col")) >= 4, {"Q": g("LANG-10", "Q"), "eq_attrs": g("LANG-10", "eq_attrs")})
    V["LANG-11"] = (mean(g("LANG-11", "Q_lit")) >= 0.90 and mean(g("LANG-11", "Q_unlit")) >= 0.85, {k: mean(g("LANG-11", k)) for k in ("Q_lit", "Q_unlit", "Q_lit_phase1_only", "Q_unlit_phase1_only")})
    mm = lambda k: statistics.median(g("LANG-12", k))
    V["LANG-12"] = (mm("N_L1C") / mm("N_L1") <= 0.6 and mm("N_L1C") <= mm("N_L1W"), {k: g("LANG-12", k) for k in ("N_L1", "N_L1C", "N_L1W")})
    return V

# ------------------------------------------------------------------------------------------------------------------------------ conformité
def conformity():
    ok = []
    def chk(name, c): ok.append((name, bool(c))); print(("OK  " if c else "FAIL"), name)
    w = B.Pair(dict(BASE, iseed=3), 3); ev = world.dedup(B.events(w, 2000, 5))[:300]; ds = lang.Dataset(ev, "L1"); ds.build(); by = {l["name"]: l for l in ds.lits}
    # eq évalué exactement
    l = by[("eq", "shpn", "shpn")]; i = 10; xi = ds.xi[i]; x = ev[i]["before"][xi]
    exp = np.array([(x["shpn"] == y["shpn"]) and j != xi for j, y in enumerate(ev[i]["before"])]); got = (l["arr"][i, :len(exp)] & ds.valid[i, :len(exp)])
    chk("eq(shpn) évalué exactement sur un événement", np.array_equal(exp, got & ds.notself[i, :len(exp)]) or np.array_equal(exp & ds.notself[i, :len(exp)], got & ds.notself[i, :len(exp)]))
    chk("L0 n'a ni eq ni registre", all(n[0] not in ("eq", "regEq", "lt", "neq", "zR") for n in (lang.Dataset(ev, "L0").__class__ and [l["name"] for l in (lambda d: (d.build(), d.lits)[1])(lang.Dataset(ev, "L0"))])))
    m = lang.induce(lang.Dataset(ev, "L1"), budget=5000)
    chk("budget respecté (≤ budget + une couche)", m.evals <= 5000 + 3 * len(ds.lits) + 2000)
    chk("registre vide n'active aucun regEq au premier événement d'une vie", all(not l["arr"][0].any() for n, l in by.items() if n[0] == "regEq"))
    chk("règles retenues sont positives (P(corps) > P(non corps))", all(st[0].probs[True] > st[0].probs[False] for st in m.stages if st[0].lits))
    p = m.predict(lang.Dataset(ev, "L1")); chk("prédictions dans [0,1]", np.all((p >= 0) & (p <= 1)))
    chk("dédoublonnage : aucune clé répétée", len({e["_k"] for e in world.dedup(B.events(w, 2000, 5))}) == len(world.dedup(B.events(w, 2000, 5))))
    return ok

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "lang"
    if mode == "rerun":
        names = sys.argv[2:]; R = json.load(open("langtests-results.json")); jobs = [(n, s) for n in names for s in SEEDS]
        with Pool(8) as pool: res = pool.map(job, jobs, chunksize=1)
        R.update({n: [] for n in names})
        for n, r in res: R[n].append(r)
        json.dump(R, open("langtests-results.json", "w"), indent=1, default=str); V = verdicts(R)
        for n in names: print(n, "CRITÈRE SATISFAIT" if V[n][0] else "CRITÈRE NON SATISFAIT", json.dumps(V[n][1], default=str))
        sys.exit(0)
    if mode == "conf": r = conformity(); sys.exit(0 if all(c for _, c in r) else 1)
    jobs = [(n, s) for n in TESTS for s in SEEDS]
    with Pool(8) as pool: res = pool.map(job, jobs, chunksize=1)
    R = {n: [] for n in TESTS}
    for n, r in res: R[n].append(r)
    json.dump(R, open("langtests-results.json", "w"), indent=1, default=str)
    V = verdicts(R); k = 0
    for n, (okv, det) in V.items(): print(n, "CRITÈRE SATISFAIT" if okv else "CRITÈRE NON SATISFAIT", json.dumps(det, default=str)); k += okv
    print("critères satisfaits :", k, "/ 12")
