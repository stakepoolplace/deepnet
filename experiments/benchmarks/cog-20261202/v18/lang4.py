"""v18 C4 : décomposition générique des événements en problèmes d'induction. Langage L1, perception P1, primitives, `Dataset`, `Model.predict` de v17 inchangés.
Conséquences d'un clic (calculées sur before/after perçus, sans catégorie sémantique) : sort de l'entité cliquée (inchangée / changée / disparue), apparition d'autres entités,
disparition d'autres entités, changement d'autres entités, passage de niveau. Classe jointe = (sort, apparition, disparition, changement, niveau).
Granularités : A global (v17) ; Bm cibles séparées par type de changement (4 cibles binaires non exclusives) ; J classes jointes exclusives (une cible « classe = c » par classe fréquente).
Budget : le budget total (EVAL_BUDGET) est réparti à égalité entre les problèmes (condition comparable) ; `mult` donne EVAL_BUDGET à chaque problème (condition à budget multiplié).
Génération du pool « composition » : les constantes sont classées par min(score seul, meilleur score en conjonction avec l'un des 12 meilleurs littéraux relationnels/temporels) — vectorisé.
Prédiction du clic « l'entité cliquée change » : somme (bornée) des probabilités des classes/cibles dont le sort ≠ inchangé."""
import sys, os, math, copy, collections
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "v17", "lang")); sys.path.insert(0, HERE)
import numpy as np
import lang as L, lang3
from lang import Hyp, body_true, mdl_of, lit_cost, NLIT_KIND, BEAM, DEPTH, KBMA, EVAL_BUDGET, STAGES
MINC = 8; KMAX = 6; NREL = 12
def consequences(events):
    """Classe jointe locale (L, A, V, C, niveau) de chaque événement P2 (voir rekey.local_response)."""
    import rekey
    return [rekey.local_response(e) for e in events]

def screen_ranks(ds, y, mask, first, ok):
    """Score en composition des littéraux de type constante/registre : min sur les NREL meilleurs relationnels/temporels r de bits(l ∧ r), vectorisé. Retourne {nom: bits}."""
    rel = [(h.bits, l) for h, l in first if l["kind"] != "const" and l["name"][0] != "regEq" and h.lits and h.probs[True] > h.probs[False] + 0.05]; rel.sort(key=lambda t: t[0]); rel = [l for _, l in rel[:NREL]]
    cons = [l for h, l in first if l["kind"] == "const" or l["name"][0] == "regEq"]
    if not rel or not cons: return {}, 0
    C = np.stack([np.asarray(l["arr"]) for l in cons], 0); cost_c = np.array([lit_cost(l) + 1.0 for l in cons]); best = np.full(len(cons), np.inf); okf = ok; nok = int(ok.sum()); ysel = y & ok
    base = math.log2(max(2, nok + 1))
    for r in rel:
        body = ((C & (ds.notself & np.asarray(r["arr"]))[None]).any(axis=2)) & okf[None]
        n1 = body.sum(1).astype(float); k1 = (body & y[None]).sum(1).astype(float); n0 = nok - n1; k0 = ysel.sum() - k1
        p1 = (k1 + .5) / (n1 + 1); p0 = (k0 + .5) / (n0 + 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            code = -(np.where(n1 > 0, k1 * np.log2(p1) + (n1 - k1) * np.log2(1 - p1), 0) + np.where(n0 > 0, k0 * np.log2(p0) + (n0 - k0) * np.log2(1 - p0), 0))
        bits = cost_c + lit_cost(r) + 1.0 + code + base; bits = np.where(p1 > p0 + 0.05, bits, np.inf); best = np.minimum(best, bits)
    return {l["name"]: float(b) for l, b in zip(cons, best)}, len(cons) * len(rel)

def induce_stage4(ds, budget, mask, pool="marg", targets=None, nlit_kind=NLIT_KIND):
    evals = 0; best = {}; rec = {}; ok = ds.xvalid if mask is None else ds.xvalid & mask; targets = targets or set()
    if ds.lits is None: ds.build()
    def ev(lits):
        nonlocal evals
        evals += 1; bits, probs, b = mdl_of(ds, lits, mask); h = Hyp(lits, bits, probs, b)
        if targets:
            nm = tuple(sorted((l["name"] for l in lits), key=str))
            if nm in targets: rec[nm] = {"bits": bits, "pos_ok": bool(probs[True] > probs[False] + 0.05)}
        if lits and probs[True] <= probs[False] + 0.05: return h
        if h.ext not in best or best[h.ext].bits > bits: best[h.ext] = h
        return h
    root = ev([]); first = []
    for l in ds.lits:
        if evals >= budget: break
        first.append((ev([l]), l))
    screen = {}; sev = 0
    if pool == "comp": screen, sev = screen_ranks(ds, ds.y, mask, first, ok)
    key = lambda t: min(t[0].bits, screen.get(t[1]["name"], np.inf)) if pool == "comp" else t[0].bits
    first.sort(key=key); P = []; perkind = {}
    for h, l in first:
        kd = l["name"][0][:2] if l["kind"] != "const" else l["name"][0]
        if kd in ('eq', 'ne', 'lt', 'Re', 'No', 'La', 'Ch', 'Se') or perkind.get(kd, 0) < nlit_kind: perkind[kd] = perkind.get(kd, 0) + 1; P.append(l)
    names_pool = {l["name"] for l in P}; frontier = []
    for i, l1 in enumerate(P):
        for l2 in P[i + 1:]:
            if evals >= budget: break
            frontier.append(ev([l1, l2]))
    frontier.sort(key=lambda h: h.bits); frontier = frontier[:BEAM]
    for d in range(2, DEPTH):
        nxt = []
        for h in frontier:
            used = set(h.names())
            for l in P:
                if l["name"] in used: continue
                if evals >= budget: break
                nxt.append(ev(h.lits + [l]))
        nxt.sort(key=lambda h: h.bits); frontier = nxt[:BEAM]
        if evals >= budget: break
    hs = sorted(best.values(), key=lambda h: h.bits)[:KBMA]
    return hs, evals, {"rec": rec, "pool": names_pool, "null_bits": root.bits, "screen": sev, "budget_exhausted": evals >= budget}

def induce4(ds, pool="marg", budget=EVAL_BUDGET, stages=STAGES, targets=None, nlit_kind=NLIT_KIND, mask0=None):
    """Séparer-et-conquérir v17, avec génération de pool configurable et trace d'audit."""
    mask = np.ones(ds.N, bool) if mask0 is None else mask0.copy(); st = []; tot = 0; per = budget // stages; trace = []
    for s in range(stages):
        if mask.sum() < 8: break
        hs, ev, tr = induce_stage4(ds, per, mask, pool, targets, nlit_kind); tot += ev + tr["screen"]; trace.append(tr)
        if not hs or not hs[0].lits: break
        st.append(hs); mask = mask & ~hs[0].b
    if not st:
        hs, ev, tr = induce_stage4(ds, per, mask0, pool, targets, nlit_kind); tot += ev + tr["screen"]; st = [hs]; trace.append(tr)
    return L.Model(ds, st, tot), trace

def problems(ds, granularity, cls):
    """Liste de (nom, y binaire) à induire. cls : classes jointes des événements d'entraînement."""
    if granularity == "J":
        cnt = collections.Counter(c for c, v in zip(cls, ds.xvalid) if v); keep = [c for c, n in cnt.most_common(KMAX) if n >= MINC]
        return [("J" + str(c), np.array([cc == c for cc in cls]), c) for c in keep]
    if granularity == "Bm":
        a = np.array(cls)
        return [("self_change", a[:, 0] == 1, None), ("self_vanish", a[:, 0] == 2, None), ("other_appear", a[:, 1] == 1, None), ("other_vanish", a[:, 2] == 1, None), ("other_change", a[:, 3] == 1, None)]
    raise ValueError(granularity)

def induce_decomposed(ds, granularity, pool="marg", mult=False, targets=None):
    cls = consequences(ds.ev); ds.build(); P = problems(ds, granularity, cls); k = max(1, len(P)); per = EVAL_BUDGET if mult else EVAL_BUDGET // k; out = []
    for name, y, c in P:
        if y.sum() < 3: continue
        d2 = copy.copy(ds); d2.y = y; m, tr = induce4(d2, pool=pool, budget=per, targets=targets); out.append({"name": name, "cls": c, "model": m, "trace": tr, "n_pos": int((y & ds.xvalid).sum()), "budget": per})
    return out, cls

def predict_y(problem_models, test_ds, granularity):
    """P(l'entité cliquée change) = somme bornée des probabilités des problèmes dont le sort ≠ inchangé."""
    N = test_ds.N; tot = np.zeros(N)
    for pm in problem_models:
        selfchange = (pm["cls"] is not None and (pm["cls"][0] != 0 or pm["cls"][4] == 1)) if granularity == "J" else pm["name"] in ("local_change",)
        if selfchange: tot += pm["model"].predict(test_ds)
    return np.clip(tot, 0, 1)
