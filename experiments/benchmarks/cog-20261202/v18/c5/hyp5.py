"""C5 : ensembles d'hypothèses concurrentes. Langage L1, `Dataset`, MDL (`mdl_of`) et pool de v17 INCHANGÉS ; seule la RÉTENTION diffère.
mine() parcourt le même espace que v17 (littéraux seuls, paires du pool, faisceau de profondeur 3) sur les événements réels, avec en plus des SONDES : interventions réalisables non effectuées
(état déjà observé × autre entité cliquable), sans étiquette, hors du masque MDL. Chaque hypothèse positive a :
  ext   = sa signature sur les événements réels (équivalence observationnelle)
  psig  = sa signature sur les sondes (équivalence sur les interventions réalisables)
R0 (rétention actuelle) : une hypothèse par ext (la plus courte en bits ; égalité tirée au hasard, graine fixée), K=8 classes. Même parcours, même agrégation que R1.
R1 (rétention multiple) : classes d'ext dans Δ bits de la meilleure ; dans chaque classe, au plus MP modèles de psig distincts (le plus simple d'abord) ; au plus K classes.
Les hypothèses de même ext et de même psig sont fusionnées (équivalence prédictive sur les situations réalisables, pas seulement syntaxique)."""
import sys, os, math, random, time
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "v17", "lang")); sys.path.insert(0, HERE)
import numpy as np
import lang as L
sys.path.insert(0, os.path.join(HERE, ".."))
import lang4
from lang import Hyp, body_true, mdl_of, lit_cost, NLIT_KIND, BEAM, DEPTH, EVAL_BUDGET, ghost
DELTA = 6.0; K = 8; MP = 4; MAXKEEP = 2500; NSTATE = 60
def fam_of(h):
    f = set()
    for n in h.names():
        if n[0] == "eq": f.add(n[1] if n[1] == n[2] else n[1] + "/" + n[2])
        elif n[0] == "regEq": f.add(n[3])
    return frozenset(f)
def probes(events, nstate=NSTATE, perturb=False):
    seen = set(); out = []; clicked = {}
    for e in events:
        sk = frozenset((x["key"], x["col"], x["shp"], x["n"]) for x in e["before"]); clicked.setdefault(sk, set()).add(e["click"])
    for e in reversed(events):
        sk = frozenset((x["key"], x["col"], x["shp"], x["n"]) for x in e["before"])
        if sk in seen: continue
        seen.add(sk)
        for x in e["before"]:
            if x["key"] not in clicked[sk]: out.append({"eid": "probe", "level": 0, "life": 10 ** 6 + len(out), "before": e["before"], "click": x["key"], "after": (events[0]["after"] if perturb else e["before"]), "levelup": False, "state": "NOT_FINISHED"})
        if len(seen) >= nstate: break
    return out
class Models:
    """Ensemble de modèles : liste de dict(h, cls, cbits, nl)."""
    def __init__(self, items, evals, secs, info): self.items = items; self.evals = evals; self.secs = secs; self.info = info
    def weights(self):
        cl = {}
        for m in self.items: cl.setdefault(m["cls"], []).append(m)
        b0 = min(m["cbits"] for m in self.items); w = np.zeros(len(self.items)); idx = {id(m): i for i, m in enumerate(self.items)}
        for c, ms in cl.items():
            for m in ms: w[idx[id(m)]] = 2.0 ** (-(m["cbits"] - b0)) / len(ms)
        return w / w.sum()
    def predict_matrix(self, cds):
        """Prédiction binaire de chaque modèle sur chaque événement de `cds` (Dataset de candidats/test) -> (n_models, N) booléens, et P(y=1) agrégée."""
        if cds.lits is None: cds.build()
        tn = {l["name"]: l for l in cds.lits}; N = cds.N; Y = np.zeros((len(self.items), N), bool); Pm = np.zeros((len(self.items), N))
        for i, m in enumerate(self.items):
            h = m["h"]; lits = []; ok = True
            for n in h.names():
                l = tn.get(n) or ghost(cds, n)
                if l is None: ok = False; break
                lits.append(l)
            b = body_true(cds, lits) if ok else np.zeros(N, bool); p = np.where(b, h.probs[True], h.probs[False]); Pm[i] = p; Y[i] = p >= .5
        return Y, Pm
    def predict(self, cds):
        if not self.items: return np.full(cds.N, .5)
        Y, Pm = self.predict_matrix(cds); w = self.weights(); return (w[:, None] * Pm).sum(0)
    def fams(self):
        out = set()
        for m in self.items:
            f = frozenset(n[1] for n in m["h"].names() if n[0] == "eq"); out.add(f)
        return out
def mine(events, mode, seed, budget=EVAL_BUDGET, use_probes=True, T=None, prev=None, perturb=False):
    """T : INSTRUMENT d'audit seulement (jamais utilisé par la recherche). prev : modèles d'une induction précédente (R2 : persistance) ; mode R2 = R1 + réévaluation des hypothèses antérieures."""
    t0 = time.time(); pr = probes(events, perturb=perturb) if (use_probes and mode in ("R1", "R1w", "R2")) else []; allev = events + pr; Nr = len(events)
    ds = L.Dataset(allev, "L1"); ds.build(); mask = np.zeros(ds.N, bool); mask[:Nr] = True; rng = random.Random(seed)
    evals = 0; store = {}
    root_bits = mdl_of(ds, [], mask)[0]
    def ev(lits):
        nonlocal evals
        evals += 1; bits, probs, b = mdl_of(ds, lits, mask); h = Hyp(lits, bits, probs, b)
        if lits and probs[True] > probs[False] + 0.05 and bits < root_bits:
            k = tuple(sorted((l["name"] for l in lits), key=str))
            if k not in store: store[k] = h
            if len(store) > MAXKEEP * 2: prune()
        return h
    def prune():
        keep = sorted(store.items(), key=lambda kv: kv[1].bits)[:MAXKEEP]; store.clear(); store.update(keep)
    if ds.lits is None: ds.build()
    lits = list(ds.lits); rng.shuffle(lits)          # ordre des littéraux tiré (graine fixe) : pas de biais d'ordre d'attributs à égalité
    first = []
    for l in lits:
        if evals >= budget: break
        first.append((ev([l]), l))
    ok = ds.xvalid & mask; screen, sev = lang4.screen_ranks(ds, ds.y, mask, first, ok); evals += sev     # pool « composition » (C4) : identique pour toutes les conditions
    first.sort(key=lambda t: min(t[0].bits, screen.get(t[1]["name"], np.inf))); pool = []; perkind = {}
    for h, l in first:
        kd = l["name"][0][:2] if l["kind"] != "const" else l["name"][0]
        if kd in ('eq', 'ne', 'lt', 'Re', 'No', 'La', 'Ch', 'Se') or perkind.get(kd, 0) < NLIT_KIND: perkind[kd] = perkind.get(kd, 0) + 1; pool.append(l)
    frontier = []
    for i, l1 in enumerate(pool):
        for l2 in pool[i + 1:]:
            if evals >= budget: break
            if l1["name"] == l2["name"]: continue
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
    if prev:
        byn = {l["name"]: l for l in ds.lits}
        for m_ in prev:
            nm = m_["h"].names()
            if all(n in byn for n in nm): ev([byn[n] for n in nm])
    hs = sorted(store.values(), key=lambda h: h.bits)
    gen_true = (any(fam_of(h) == frozenset({T}) for h in hs) if T else None)
    if not hs: return Models([], evals, time.time() - t0, {"n_hyp": 0})
    dl, kk = {"R0": (float("inf"), K), "R1": (DELTA, K), "R1w": (16.0, 16), "R2": (16.0, 16)}[mode]
    b0 = hs[0].bits; cls = {}
    for h in hs:
        if h.bits > b0 + dl: break
        cls.setdefault(h.b[:Nr].tobytes(), []).append(h)
    order = sorted(cls.values(), key=lambda c: c[0].bits)[:kk]; items = []; nsyn = sum(len(c) for c in cls.values())
    for ci, c in enumerate(order):
        cb = c[0].bits
        if mode == "R0":
            tie = [h for h in c if h.bits <= cb + 1e-9]; h = rng.choice(tie); items.append({"h": h, "cls": ci, "cbits": h.bits, "nl": len(h.lits)})
        else:
            seen = set(); mem = sorted(c, key=lambda h: (len(h.lits), h.bits))
            for h in mem:
                ps = h.b[Nr:].tobytes()
                if ps in seen: continue
                seen.add(ps); items.append({"h": h, "cls": ci, "cbits": cb, "nl": len(h.lits)})
                if len(seen) >= MP: break
    info = {"n_hyp": len(hs), "n_syntactic_in_delta": nsyn, "n_classes": len(order), "n_models": len(items), "n_probe": len(pr), "gen_true": gen_true}
    return Models(items, evals, time.time() - t0, info)
def cand_events(state, life_events=None):
    """Candidats d'une expérience à une action dans l'état courant : un événement par entité cliquable (historique de la vie courante non propagé : approximation signalée)."""
    return [{"eid": "cand", "level": 0, "life": 10 ** 7 + i, "before": state, "click": x["key"], "after": state, "levelup": False, "state": "NOT_FINISHED"} for i, x in enumerate(state)]
def disagreement(M, cds):
    """D = part minoritaire des modèles (un vote par modèle) : 0 si accord total. Retourne (D par candidat, entropie pseudo-pondérée par candidat)."""
    Y, Pm = M.predict_matrix(cds); n1 = Y.sum(0); n = Y.shape[0]; D = np.minimum(n1, n - n1) / n
    w = M.weights(); P = (w[:, None] * (Pm >= .5)).sum(0); Hh = np.where((P > 0) & (P < 1), -(P * np.log2(np.clip(P, 1e-12, 1)) + (1 - P) * np.log2(np.clip(1 - P, 1e-12, 1))), 0)
    return D, Hh, np.minimum(P, 1 - P)
def adequacy(M, events):
    """Adéquation : précision équilibrée de la meilleure classe sur les événements d'entraînement (diagnostic : toutes les hypothèses sont-elles insuffisantes ?)."""
    if not M.items: return 0.0
    ds = L.Dataset(events, "L1"); ds.build(); best = min(M.items, key=lambda m: m["h"].bits)
    p = M.predict_matrix(ds)[1][M.items.index(best)]; y = ds.y
    return L.balanced_acc(p, y)[0] if y.sum() and (~y).sum() else float("nan")
