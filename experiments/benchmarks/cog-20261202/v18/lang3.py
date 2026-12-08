"""v18 C3 : variantes de l'objectif et de la sélection d'induction, à langage L1, perception et primitives constants (le module v17 `lang.py` n'est PAS modifié).
 - Objectif O (pondération générique des événements) : w_i = max(0,05 ; 1 − |2 p_sig(i) − 1|), p_sig = taux de réponse lissé des événements d'entraînement de même signature de l'entité cliquée
   (col, shp, n). Un événement dont la signature de l'entité cliquée prédit déjà l'issue (toujours/jamais) pèse peu ; un événement dont l'issue dépend du contexte pèse davantage.
   Calculé sur les seuls événements d'acquisition (aucune méta-donnée du générateur, aucune catégorie de mécanisme).
 - Sélection S : parmi les KCAND meilleures hypothèses MDL de chaque étage et leurs variantes à un littéral retiré, score = code hors échantillon (2 plis par blocs d'événements)
   + coût des littéraux ; les poids bayésiens de la prédiction utilisent ce score.
 - Contrôles : W (budget ×4, pool ×3, objectif et sélection v17), gate (étiquette restreinte aux portes : privilégié, plafond de l'objectif), B (rééquilibrage générique des données).
Même `Dataset`, mêmes littéraux, même `Model.predict` que v17."""
import sys, os, math
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "v17", "lang"))
import numpy as np
import lang as L
from lang import Hyp, body_true, mdl_of, lit_cost, NLIT_KIND, BEAM, DEPTH, KBMA, EVAL_BUDGET, STAGES
FLOOR = 0.05; KCAND = 16; NFOLD_BLOCK = 7

def weights(ds):
    """Poids génériques (objectif O) calculés sur les événements d'acquisition du jeu `ds`."""
    N = ds.N; sig = []
    for i in range(N):
        if not ds.xvalid[i]: sig.append(None); continue
        j = ds.xi[i]; sig.append((int(ds.attr["col"][i, j]), int(ds.attr["shp"][i, j]), int(ds.attr["n"][i, j])))
    cnt = {}; 
    for i, s in enumerate(sig):
        if s is None: continue
        c = cnt.setdefault(s, [0.0, 0.0]); c[0] += 1; c[1] += float(ds.y[i])
    w = np.ones(N)
    for i, s in enumerate(sig):
        if s is None: continue
        n, k = cnt[s]; p = (k + 0.5) / (n + 1.0); w[i] = max(FLOOR, 1 - abs(2 * p - 1))
    return w

def mdl_w(ds, lits, mask, w):
    if w is None: return mdl_of(ds, lits, mask)
    b = body_true(ds, lits); y = ds.y; ok = ds.xvalid if mask is None else ds.xvalid & mask
    bits = sum(lit_cost(l) for l in lits) + 1.0 * len(lits); probs = {}
    for val in (True, False):
        s = (b == val) & ok; n = float(w[s].sum()); k = float(w[s & y].sum()); p = (k + 0.5) / (n + 1.0); probs[val] = p
        if n > 0: bits += -(k * math.log2(p) + (n - k) * math.log2(1 - p))
    bits += math.log2(max(2.0, float(w[ok].sum()) + 1)); return bits, probs, b

def cv_bits(ds, b, ok, w, lits):
    """Code hors échantillon : probabilités ajustées sur un pli, code sur l'autre ; plis = blocs d'événements consécutifs (pairs/impairs)."""
    fold = (np.arange(ds.N) // NFOLD_BLOCK) % 2; ww = np.ones(ds.N) if w is None else w; y = ds.y; tot = sum(lit_cost(l) for l in lits) + 1.0 * len(lits)
    for f in (0, 1):
        for val in (True, False):
            tr = (b == val) & ok & (fold != f); te = (b == val) & ok & (fold == f)
            n = float(ww[tr].sum()); k = float(ww[tr & y].sum()); p = (k + 0.5) / (n + 1.0)
            nt = float(ww[te].sum()); kt = float(ww[te & y].sum()); tot += -(kt * math.log2(p) + (nt - kt) * math.log2(1 - p))
    return tot

def induce_stage3(ds, budget, mask, w=None, nlit_kind=NLIT_KIND, select=False):
    evals = 0; best = {}
    if ds.lits is None: ds.build()
    def ev(lits):
        nonlocal evals
        evals += 1; bits, probs, b = mdl_w(ds, lits, mask, w); h = Hyp(lits, bits, probs, b)
        if lits and probs[True] <= probs[False] + 0.05: return h
        if h.ext not in best or best[h.ext].bits > bits: best[h.ext] = h
        return h
    root = ev([]); first = []
    for l in ds.lits:
        if evals >= budget: break
        first.append((ev([l]), l))
    first.sort(key=lambda t: t[0].bits); pool = []; perkind = {}
    for h, l in first:
        kd = l["name"][0][:2] if l["kind"] != "const" else l["name"][0]
        if kd in ('eq', 'ne', 'lt', 'Re', 'No', 'La', 'Ch', 'Se') or perkind.get(kd, 0) < nlit_kind: perkind[kd] = perkind.get(kd, 0) + 1; pool.append(l)
    frontier = []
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
    if not select: return sorted(best.values(), key=lambda h: h.bits)[:KBMA], evals
    cands = sorted(best.values(), key=lambda h: h.bits)[:KCAND]; ok = ds.xvalid if mask is None else ds.xvalid & mask; seen = {}
    pool_h = list(cands)
    for h in cands:                      # variantes à un littéral retiré (élagage arrière)
        if len(h.lits) >= 2:
            for i in range(len(h.lits)): pool_h.append(ev(h.lits[:i] + h.lits[i + 1:]))
    out = []
    for h in pool_h:
        if h.lits and h.probs[True] <= h.probs[False] + 0.05: continue
        sc = cv_bits(ds, h.b, ok, w, h.lits)
        if h.ext not in seen or seen[h.ext].bits > sc: seen[h.ext] = Hyp(h.lits, sc, h.probs, h.b)
    return sorted(seen.values(), key=lambda h: h.bits)[:KBMA], evals

def induce3(ds, objective="old", selection="old", budget=EVAL_BUDGET, stages=STAGES, nlit_kind=NLIT_KIND, mask0=None):
    w = weights(ds) if objective == "new" else None
    mask = np.ones(ds.N, bool) if mask0 is None else mask0.copy(); st = []; tot = 0; per = budget // stages
    for s in range(stages):
        if mask.sum() < 8: break
        hs, ev = induce_stage3(ds, per, mask, w, nlit_kind, selection == "new"); tot += ev
        if not hs or not hs[0].lits: break
        st.append(hs); mask = mask & ~hs[0].b
    if not st:
        hs, ev = induce_stage3(ds, per, mask0, w, nlit_kind, selection == "new"); tot += ev; st = [hs]
    return L.Model(ds, st, tot)
