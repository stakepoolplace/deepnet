"""v18 C4 / généralisation dans des mondes minimaux (langbench) : (i) identités différentes entre apprentissage et test ; (ii) monde à leurre d'apparence similaire (decoy). Conditions A, C, Cx."""
import sys, os, json, numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "v17", "lang"))
import world, lang, langbench as B, lang4
BASE = dict(pairing="shape", role="size", p=3)
def stream(spec, iseed, evseed, n=3000, ks=None):
    w = B.Pair(dict(spec, iseed=iseed), iseed); return w, world.dedup(B.events(w, n, evseed), ks)
def Qs(p, d, evs, w):
    gk = B.gate_slice(w, evs); s = np.array([e["click"] in gk and d.xvalid[i] for i, e in enumerate(evs)])
    return lang.balanced_acc(p[s], d.y[s])[0] if s.sum() and d.y[s].sum() and (~d.y[s]).sum() else float("nan")
def fit(cond, tr):
    ds = lang.Dataset(tr, "L1"); ds.build()
    if cond == "A": return lambda d: lang.induce(lang.Dataset(tr, "L1")).predict(d), None
    pms, cls = lang4.induce_decomposed(ds, "J", mult=(cond == "Cx")); return (lambda d, pms=pms: lang4.predict_y(pms, d, "J")), pms
def run(seed):
    out = {"seed": seed}
    for kind, spec in (("transfer", BASE), ("decoy", dict(BASE, decoy=True))):
        wA, trA = stream(spec, seed, 11); trA = trA[:300]; wB, teB = stream(spec, seed + 100, 12) if kind == "transfer" else stream(spec, seed, 12, ks={e["_k"] for e in trA})
        teB = teB[:500]
        for cond in ("A", "C", "Cx"):
            f, pms = fit(cond, trA); d = lang.Dataset(teB, "L1"); p = f(d); out[kind + "_" + cond] = Qs(p, d, teB, wB if kind == "transfer" else wA)
    return out
if __name__ == "__main__":
    from multiprocessing import Pool
    with Pool(8) as p: rows = p.map(run, list(range(1, 13)))
    json.dump(rows, open("c4-synth.json", "w"))
    for k in ("transfer", "decoy"): print(k, {c: round(float(np.nanmean([r[k + "_" + c] for r in rows])), 3) for c in ("A", "C", "Cx")})
