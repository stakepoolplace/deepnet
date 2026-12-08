"""v17 : langage relationnel minimal (L1) et induction minimale par MDL, avec le langage actuel (L0) comme restriction.

Cible prédite : R(X) = « l'entité cliquée X répond (changement local) ». Hypothèse = règle  R(X) <= corps,  corps = conjonction de littéraux sur X
(entité cliquée) et un Y existentiel (autre entité du même état).
Littéraux :
  L0 (langage actuel) : Const(a,X,v), Const(a,Y,v) sur a in {col,shp,w,h} ; Resp(Y) (Y a déjà répondu dans la vie courante)
  L1 (enrichi, générique, sans sémantique de jeu) : en plus Const sur n,x,y ; Eq(a,b) : X.a = Y.b ; Neq(a) : X.a != Y.a ; Lt(a) : X.a < Y.a ;
      temporels : NotResp(Y), Last(Y) (dernier clic), Seen(X) (X déjà cliqué dans la vie), NotSeen(X), Chg1(Y) (Y a changé à l'événement précédent) ;
      registre latent Reg(Pi,Sigma) : mémorise l'entité cliquée la plus récente satisfaisant Pi (constante), vidé par un clic sur Sigma ; littéraux
      RegEq(a,X) : registre non vide et X.a = registre.a.  Pi et Sigma sont induits (jamais nommés « clé » ou « main »).
      Concept appris : littéral Concept(i) = relation de paires extraite d'une règle acquise (bibliothèque), réutilisable dans de nouveaux corps.
Sélection : longueur de description (bits) = coût des littéraux + code des étiquettes sous un modèle à deux feuilles (corps vrai/faux, Laplace 0,5).
Posterior sur les hypothèses ~ 2^-MDL ; prédiction = moyenne bayésienne des K meilleures hypothèses d'extensions distinctes. Budget : nombre
d'évaluations de corps (EVAL_BUDGET) fixé a priori ; compteur rapporté."""
import math, itertools
import numpy as np

A0 = ("col", "shp", "w", "h")
INV = ("shpn", "shpr", "ori", "sz")
A1 = A0 + ("n", "x", "y") + INV
LANGS = {"L0": (A0, False), "L0i": (A0 + INV, False), "L1r": (A0 + ("n", "x", "y"), True), "L1": (A1, True)}   # (attributs, relationnel)
ORD = ("w", "h", "n", "x", "y", "sz", "ori")
EVAL_BUDGET = 150000
LIB_BITS = 4.0; LIB_SLOT = 3.0   # coût d'un concept de la bibliothèque réutilisé : référence + liaison de chaque fente
NLIT_KIND = 30          # littéraux retenus pour l'expansion après le premier niveau (classés par MDL du littéral seul)
BEAM = 20
DEPTH = 3
KBMA = 8
LIT_BITS = {"const": 7.0, "eq": 6.0, "neq": 4.5, "lt": 4.5, "temp": 3.0, "reg": 9.0, "concept": 4.0}

def logc(n, k): return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)

class Dataset:
    """Événements d'une même partie/environnement, avec historique par vie. Calcule les tableaux de littéraux."""
    def __init__(self, events, lang="L1"):
        self.lang = lang; self.ev = events; N = len(events); self.N = N; self.AT, self.REL = LANGS[lang]
        self.M = max((len(e["before"]) for e in events), default=1)
        M = self.M; self.valid = np.zeros((N, M), bool); self.xi = np.zeros(N, int); self.y = np.zeros(N, bool)
        self.attr = {a: np.zeros((N, M), np.int64) for a in A1}
        self.resp_in = np.zeros((N, M), bool); self.last_in = np.zeros((N, M), bool); self.seen_x = np.zeros(N, bool); self.chg1 = np.zeros((N, M), bool)
        self.clicked_ent = []; self.reg_cache = {}
        life = None; resp_keys = set(); lastk = None; clicked = set(); prev_changed = set(); self.hist = []
        for i, e in enumerate(events):
            lk = (e["eid"], e["level"], e["life"])
            if lk != life: life = lk; resp_keys = set(); lastk = None; clicked = set(); prev_changed = set()
            keys = [x["key"] for x in e["before"]]
            for j, x in enumerate(e["before"]):
                self.valid[i, j] = True
                for a in A1: self.attr[a][i, j] = x[a]
                self.resp_in[i, j] = x["key"] in resp_keys; self.last_in[i, j] = x["key"] == lastk; self.chg1[i, j] = x["key"] in prev_changed
            xi = keys.index(e["click"]) if e["click"] in keys else -1; self.xi[i] = xi
            before = {x["key"]: (x["col"], x["shp"], x["n"], x["w"], x["h"]) for x in e["before"]}; after = {x["key"]: (x["col"], x["shp"], x["n"], x["w"], x["h"]) for x in e["after"]}
            resp = bool(e["click"] in before and (e["levelup"] or before[e["click"]] != after.get(e["click"])))
            self.y[i] = resp; self.seen_x[i] = e["click"] in clicked
            ch = {k for k in before if before[k] != after.get(k)} | {k for k in after if k not in before}
            if resp: resp_keys.add(e["click"])
            clicked.add(e["click"]); lastk = e["click"]; prev_changed = ch
        self.xvalid = self.xi >= 0
        self.lits = None

    # -- construction des tableaux de littéraux ---------------------------------------------------------------------------------------------
    def xattr(self, a):
        N = self.N; out = np.full(N, -1, np.int64); idx = np.arange(N)[self.xvalid]; out[idx] = self.attr[a][idx, self.xi[idx]]; return out

    def build(self):
        N, M = self.N, self.M; L = []; attrs = self.AT
        notself = self.valid.copy(); idx = np.arange(N)[self.xvalid]; notself[idx, self.xi[idx]] = False
        self.notself = notself & self.xvalid[:, None]
        def add(kind, name, arr, ytype): L.append({"kind": kind, "name": name, "arr": arr, "y": ytype})
        # constantes sur X et sur Y
        for a in attrs:
            xa = self.xattr(a)
            for v in sorted(set(xa[self.xvalid].tolist())):
                if (xa == v).sum() >= 2: add("const", ("cX", a, v), np.broadcast_to((xa == v)[:, None], (N, M)), False)
            for v in sorted(set(self.attr[a][self.valid].tolist())):
                add("const", ("cY", a, v), (self.attr[a] == v) & self.valid, True)
        add("temp", ("Resp",), self.resp_in, True)
        if self.REL:
            for a in ("x", "y"):
                if a not in attrs: continue
                vals = sorted(set(self.attr[a][self.valid].tolist())); cuts = [(vals[i] + vals[i + 1]) / 2 for i in range(len(vals) - 1)]
                if len(cuts) > 12: cuts = cuts[::max(1, len(cuts) // 12)]
                xa = self.xattr(a)
                for c in cuts:
                    add("const", ("tX", a, c), np.broadcast_to((xa < c)[:, None], (N, M)), False); add("const", ("tY", a, c), (self.attr[a] < c) & self.valid, True)
        if not self.REL: self.lits = L; return
        for a in attrs:
            xa = self.xattr(a)
            add("neq", ("neq", a), (xa[:, None] != self.attr[a]) & self.valid, True)
            for b in attrs: add("eq", ("eq", a, b), (xa[:, None] == self.attr[b]) & self.valid, True)
            if a in ORD: add("lt", ("lt", a), (xa[:, None] < self.attr[a]) & self.valid, True)
        add("temp", ("NotResp",), (~self.resp_in) & self.valid, True); add("temp", ("Last",), self.last_in, True); add("temp", ("Chg1",), self.chg1, True)
        add("temp", ("Seen",), np.broadcast_to(self.seen_x[:, None], (N, M)), False); add("temp", ("NotSeen",), np.broadcast_to((~self.seen_x)[:, None], (N, M)), False)
        self.add_registers(add)
        self.add_zresp(add)
        self.lits = L

    def add_zresp(self, add):
        """Préconditions sur une autre entité : zR(a,v) = il existe une entité de classe (a=v) ayant déjà répondu dans la vie (variable Z, unaire)."""
        N, M = self.N, self.M; cnt = {}
        for i in range(N):
            for j in range(M):
                if self.valid[i, j] and self.resp_in[i, j]:
                    for a in self.AT: cnt[(a, int(self.attr[a][i, j]))] = cnt.get((a, int(self.attr[a][i, j])), 0) + 1
        for (a, v), c in sorted(cnt.items(), key=lambda kv: -kv[1])[:20]:
            arr = ((self.attr[a] == v) & self.resp_in & self.valid).any(axis=1)
            add("temp", ("zR", a, v), np.broadcast_to(arr[:, None], (N, M)), False)

    def add_registers(self, add):
        """Registres latents : pour Pi parmi les constantes d'entités cliquées fréquentes, Sigma parmi {aucun} U quelques constantes."""
        N, M = self.N, self.M; ev = self.ev
        cl = []
        for e in ev:
            ent = next((x for x in e["before"] if x["key"] == e["click"]), None); cl.append(ent)
        cnt = {}
        for ent in cl:
            if ent is None: continue
            for a in self.AT: cnt[("c", a, ent[a])] = cnt.get(("c", a, ent[a]), 0) + 1
        cands = [k for k, c in sorted(cnt.items(), key=lambda kv: -kv[1]) if 3 <= c][:14]
        for a in ("x", "y"):
            if a not in self.AT: continue
            vals = sorted({ent[a] for ent in cl if ent is not None})
            cuts = [(vals[i] + vals[i + 1]) / 2 for i in range(len(vals) - 1)]
            if len(cuts) > 8: cuts = cuts[::max(1, len(cuts) // 8)][:8]
            for c in cuts: cands += [("t", a, c, -1), ("t", a, c, 1)]
        def mp(ent, p): return ent[p[1]] == p[2] if p[0] == "c" else ((ent[p[1]] < p[2]) if p[3] < 0 else (ent[p[1]] >= p[2]))
        sig_c = [None] + cands[:6]
        for pi in cands:
            for sg in sig_c:
                if sg == pi: continue
                reg = [None] * N; cur = None; life = None
                for i, e in enumerate(ev):
                    lk = (e["eid"], e["level"], e["life"])
                    if lk != life: life = lk; cur = None
                    reg[i] = cur; ent = cl[i]
                    if ent is not None:
                        if sg is not None and mp(ent, sg): cur = None
                        if mp(ent, pi): cur = ent
                have = np.array([r is not None for r in reg])
                for a in self.AT:
                    xa = self.xattr(a); rv = np.array([r[a] if r is not None else -999 for r in reg], np.int64)
                    arr = have & self.xvalid & (rv == xa)
                    if arr.sum() >= 2: add("reg", ("regEq", pi, sg, a), np.broadcast_to(arr[:, None], (N, M)), False)

def lit_cost(lit): return LIT_BITS[lit["kind"]]

def body_true(ds, lits):
    """body[e] = existe Y (autre que X) tel que tous les littéraux sont vrais (X-littéraux diffusés)."""
    m = ds.notself.copy()
    for l in lits: m = m & l["arr"]
    return m.any(axis=1)

def mdl_of(ds, lits, mask=None):
    b = body_true(ds, lits); y = ds.y; ok = ds.xvalid
    if mask is not None: ok = ok & mask
    bits = sum(lit_cost(l) for l in lits) + 1.0 * len(lits)
    probs = {}
    for val in (True, False):
        s = (b == val) & ok; n = int(s.sum()); k = int((y & s).sum()); p = (k + 0.5) / (n + 1.0); probs[val] = p
        if n: bits += -(k * math.log2(p) + (n - k) * math.log2(1 - p))
    # coût des paramètres des deux feuilles
    bits += math.log2(max(2, ok.sum() + 1))
    return bits, probs, b

class Hyp:
    def __init__(self, lits, bits, probs, b): self.lits = lits; self.bits = bits; self.probs = probs; self.b = b; self.ext = b.tobytes()
    def names(self): return [l["name"] for l in self.lits]

def induce_stage(ds, budget=EVAL_BUDGET, beam=BEAM, depth=DEPTH, seeds=None, mask=None):
    def lcost(n): return LIT_BITS[('const' if n[0] in ('cX', 'cY', 'tX', 'tY') else 'reg' if n[0] == 'regEq' else n[0] if n[0] in ('eq', 'neq', 'lt') else 'temp')]
    seed_sets = sorted([(frozenset(sd), sum(lcost(n) + 1.0 for n in sd) - (LIB_BITS + LIB_SLOT * len(sd))) for sd in (seeds or [])], key=lambda t: -len(t[0]))
    def reuse_discount(names):
        """Réutilisation compositionnelle : somme des économies des concepts de la bibliothèque contenus (disjoints) dans l'hypothèse."""
        rest = set(names); tot = 0.0
        for st, d in seed_sets:
            if d > 0 and st <= rest: tot += d; rest -= st
        return tot
    if ds.lits is None: ds.build()
    evals = 0; best = {}; byname = {l["name"]: l for l in ds.lits}
    def ev(lits):
        nonlocal evals
        evals += 1; bits, probs, b = mdl_of(ds, lits, mask); bits -= reuse_discount([x['name'] for x in lits]) if seed_sets else 0.0; h = Hyp(lits, bits, probs, b)
        k = h.ext
        if lits and probs[True] <= probs[False] + 0.05: return h            # règles positives seulement (le corps prédit la réponse)
        if k not in best or best[k].bits > bits: best[k] = h
        return h
    root = ev([]); frontier = [root]
    for sd in (seeds or []):
        if all(n in byname for n in sd): ev([byname[n] for n in sd])
    # niveau 1 : tous les littéraux seuls (comptés), puis expansion avec les NLIT meilleurs littéraux
    first = []
    for l in ds.lits:
        if evals >= budget: break
        first.append((ev([l]), l))
    first.sort(key=lambda t: t[0].bits); pool = []; perkind = {}
    for h, l in first:                       # pool diversifié : au plus NLIT_KIND littéraux par type (const, seuil, eq, neq, lt, temp, reg)
        kd = l["name"][0][:2] if l["kind"] != "const" else l["name"][0]
        if kd in ('eq', 'ne', 'lt', 'Re', 'No', 'La', 'Ch', 'Se') or perkind.get(kd, 0) < NLIT_KIND: perkind[kd] = perkind.get(kd, 0) + 1; pool.append(l)   # relations et temporels : tous ; constantes, seuils, registres : les meilleurs
    # les littéraux d'une graine restent éligibles
    for sd in (seeds or []):
        for n in sd:
            if n in byname and byname[n] not in pool: pool.append(byname[n])
    # niveau 2 : toutes les paires du pool ; niveau 3 : faisceau des meilleures paires étendu par le pool
    frontier = []
    for i, l1 in enumerate(pool):
        for l2 in pool[i + 1:]:
            if evals >= budget: break
            if l1["name"] == l2["name"]: continue
            frontier.append(ev([l1, l2]))
    frontier.sort(key=lambda h: h.bits); frontier = frontier[:beam]
    for d in range(2, depth):
        nxt = []
        for h in frontier:
            used = set(h.names())
            for l in pool:
                if l["name"] in used: continue
                if evals >= budget: break
                nxt.append(ev(h.lits + [l]))
        nxt.sort(key=lambda h: h.bits); frontier = nxt[:beam]
        if evals >= budget: break
    hs = sorted(best.values(), key=lambda h: h.bits)[:KBMA]
    return hs, evals

STAGES = 3

def induce(ds, budget=EVAL_BUDGET, beam=BEAM, depth=DEPTH, seeds=None, stages=STAGES):
    """Séparer-et-conquérir : chaque étage induit sur les exemples non couverts par les étages précédents (budget d'évaluations réparti)."""
    mask = np.ones(ds.N, bool); st = []; tot = 0; per = budget // stages
    for s in range(stages):
        if mask.sum() < 8: break
        hs, ev = induce_stage(ds, per, beam, depth, seeds, mask); tot += ev
        if not hs or not hs[0].lits: break
        st.append(hs); mask = mask & ~hs[0].b
    if not st:
        hs, ev = induce_stage(ds, per, beam, depth, seeds, None); tot += ev; st = [hs]
    return Model(ds, st, tot)

class Model:
    def __init__(self, ds, stages, evals): self.ds = ds; self.stages = stages; self.hyps = stages[0]; self.evals = evals; self.lang = ds.lang
    @staticmethod
    def weights_of(hyps):
        b0 = hyps[0].bits; w = np.array([2.0 ** (-(h.bits - b0)) for h in hyps]); return w / w.sum()
    def predict(self, test_ds):
        """P(R=1) par événement de test : liste de décision ; étage s actif si le poids bayésien des hypothèses dont le corps est vrai >= 0,5.
        Les littéraux sont reconstruits par nom sur le jeu de test (registres inclus)."""
        if test_ds.lits is None: test_ds.build()
        tn = {l["name"]: l for l in test_ds.lits}; N = test_ds.N; P = np.full(N, np.nan); done = np.zeros(N, bool)
        last_default = None
        for hyps in self.stages:
            w = self.weights_of(hyps); mt = np.zeros(N); pt = np.zeros(N); pf = np.zeros(N); used = 0.0
            for wi, h in zip(w, hyps):
                lits = []; ok = True
                for n in h.names():
                    l = tn.get(n) or ghost(test_ds, n)
                    if l is None: ok = False; break
                    lits.append(l)
                if not ok: continue
                b = body_true(test_ds, lits); mt += wi * b; pt += wi * b * h.probs[True]; pf += wi * (~b) * h.probs[False]; used += wi
            if used == 0: continue
            act = (mt / used >= 0.5) & ~done
            P[act] = (pt / np.maximum(mt, 1e-12))[act]; done |= act; last_default = pf / used
        if last_default is None: return np.full(N, 0.5)
        rest = ~done; P[rest] = last_default[rest]; return P
    def best_rule(self): return self.hyps[0]
    def rules(self): return [h[0] for h in self.stages]

def ghost(ds, name):
    """Littéral absent du jeu de test (constante jamais vue) : calcul direct si possible."""
    N, M = ds.N, ds.M
    k = name[0]
    if k == "cX": xa = ds.xattr(name[1]); return {"kind": "const", "name": name, "arr": np.broadcast_to((xa == name[2])[:, None], (N, M)), "y": False}
    if k == "tX": xa = ds.xattr(name[1]); return {"kind": "const", "name": name, "arr": np.broadcast_to((xa < name[2])[:, None], (N, M)), "y": False}
    if k == "tY": return {"kind": "const", "name": name, "arr": (ds.attr[name[1]] < name[2]) & ds.valid, "y": True}
    if k == "cY": return {"kind": "const", "name": name, "arr": (ds.attr[name[1]] == name[2]) & ds.valid, "y": True}
    if k == "zR": arr = ((ds.attr[name[1]] == name[2]) & ds.resp_in & ds.valid).any(axis=1); return {"kind": "temp", "name": name, "arr": np.broadcast_to(arr[:, None], (N, M)), "y": False}
    if k == "regEq": return None
    return None

# ---------------------------------------------------------------------------------------------------------------------------------------
def abstract_skeleton(h):
    """Squelette réutilisable d'une hypothèse : on retire les constantes propres à l'environnement (valeurs) et les registres Pi/Sigma ; on garde la
    structure relationnelle (Eq/Neq/Lt avec attributs, littéraux temporels). Les attributs restent des fentes à lier par les données."""
    sk = []
    for n in h.names():
        if n[0] in ("eq", "neq", "lt") or n[0] in ("Resp", "NotResp", "Last", "Chg1", "Seen", "NotSeen"): sk.append(("fixed", n))
        elif n[0] == "regEq": sk.append(("regEq-slot", n[3]))
        elif n[0] in ("cX", "cY"): sk.append(("const-slot", n[0], n[1]))
        elif n[0] == "zR": sk.append(("zR-slot", n[1]))
    return sk

def instantiate(skel_list, ds):
    """Instancie les squelettes (listes de gabarits) sur un nouveau jeu de données : liaison des fentes d'attributs et de constantes par les données.
    Retourne des listes de noms de littéraux présents dans ds."""
    if ds.lits is None: ds.build()
    names = {l["name"] for l in ds.lits}; out = []
    for sk in skel_list:
        cands = []
        for part in sk:
            if part[0] == "fixed": cands.append([part[1]] if part[1] in names else [])
            elif part[0] == "zR-slot": cands.append([n for n in names if n[0] == "zR" and n[1] == part[1]][:20])
            elif part[0] == "regEq-slot": cands.append([n for n in names if n[0] == "regEq" and n[3] == part[1]][:40])
            else: cands.append([n for n in names if n[0] == part[1] and n[1] == part[2]][:12])
        if any(not c for c in cands): continue
        for combo in itertools.islice(itertools.product(*cands), 200): out.append(list(combo))
    return out

def balanced_acc(p, y, thr=0.5):
    pred = p >= thr; pos = y.sum(); neg = (~y).sum()
    tpr = (pred & y).sum() / pos if pos else float("nan"); tnr = ((~pred) & (~y)).sum() / neg if neg else float("nan")
    return float(np.nanmean([tpr, tnr])), float(tpr), float(tnr)

def brier(p, y): return float(np.mean((p - y.astype(float)) ** 2))
