"""C5a″ : référence d'induction alternative — espace de versions « règles cohérentes » exhaustif borné (≤ 3 littéraux L1, mêmes primitives que le moteur).
Une règle (corps B) est COHÉRENTE si elle ne produit aucun faux positif (aucun événement d'entraînement où B est vrai et la réponse locale fausse) et couvre ≥ θc des positifs observés (θc = 0,8 ; ≥ 3).
Énumération exhaustive des conjonctions de ≤ 3 littéraux parmi ceux qui couvrent ≥ θc des positifs, avec élagage anti-monotone (la couverture ne peut que décroître) ; budget d'évaluations borné ; aucune information du monde ; aucun poids appris : coût descriptif = bits de structure.
Aucune notion de probabilité de la réponse : une règle prédit « la réponse se produit » lorsque son corps est vrai, sinon elle ne dit rien (0)."""
import sys, os, itertools, time
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "c5")); sys.path.insert(0, os.path.join(HERE, "..", "..", "v17", "lang"))
import numpy as np
import lang as L
from lang import lit_cost
TC = 0.8; MAXRULES = 20000; BUDGET = 1_500_000
def vs_mine(events, seed=0, thr=TC, ignore_click=None):
    t0 = time.time(); ds = L.Dataset(events, "L1"); ds.build(); ok = ds.xvalid.copy()
    if ignore_click is not None: ok = ok & np.array([e["click"] != ignore_click for e in events])
    y = ds.y & ok; P = int(y.sum())
    if P < 3: return [], {"P": P, "evals": 0, "secs": 0.0}, ds
    need = max(3, int(np.ceil(thr * P))); lits = ds.lits; N, M = ds.N, ds.M
    base = ds.notself.copy(); cand = []; ev = 0
    for l in lits:
        b = (base & l["arr"]).any(1); ev += 1
        if (b & y).sum() >= need: cand.append((l, b))
    rules = []; cache = {}
    def body(idx):
        m = base.copy()
        for i in idx: m &= cand[i][0]["arr"]
        return m.any(1)
    consistent = lambda b: not (b & ok & ~y).any()
    S = len(cand); singles = []
    for i in range(S):
        b = cand[i][1]
        if consistent(b): rules.append(((i,), b))
        else: singles.append(i)
    pairs = []
    for a in range(S):
        for c in range(a + 1, S):
            if ev >= BUDGET: break
            if (a,) in [r[0] for r in rules[:0]]: pass
            m = base & cand[a][0]["arr"] & cand[c][0]["arr"]; b = m.any(1); ev += 1
            if (b & y).sum() < need: continue
            if consistent(b): rules.append(((a, c), b))
            else: pairs.append((a, c))
    cons_sets = [set(r[0]) for r in rules]
    for (a, c) in pairs:
        for d in range(c + 1, S):
            if ev >= BUDGET or len(rules) >= MAXRULES: break
            m = base & cand[a][0]["arr"] & cand[c][0]["arr"] & cand[d][0]["arr"]; b = m.any(1); ev += 1
            if (b & y).sum() < need: continue
            if consistent(b):
                s = {a, c, d}
                if not any(cs <= s for cs in cons_sets): rules.append(((a, c, d), b))
    out = []
    for idx, b in rules:
        lt = [cand[i][0] for i in idx]; out.append({"lits": lt, "names": [l["name"] for l in lt], "bits": sum(lit_cost(l) + 1.0 for l in lt), "ext": b.tobytes(), "cover": int((b & y).sum())})
    return out, {"P": P, "need": need, "n_cand_lits": S, "evals": ev, "secs": round(time.time() - t0, 1), "n_rules": len(out), "exhausted": ev >= BUDGET or len(rules) >= MAXRULES}, ds
