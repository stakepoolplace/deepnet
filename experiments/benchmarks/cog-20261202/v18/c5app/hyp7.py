"""C5a″ : registres R0/R1/R2 et trois désaccords (D0 binaire p≥0,5 ; D1 applicabilité = corps ; D2 divergence probabiliste) sur le MÊME parcours de recherche que hyp6/hyp5 (inchangés).
Une hypothèse = (corps B = applicabilité ; conséquence = réponse locale ; fiabilité = P(y|B) et P(y|¬B) estimées par Laplace sur les événements d'entraînement). Les familles, les poids de famille (2^-bits de la meilleure variante)
et la fusion des variantes (même extension ET même signature d'intervention) sont ceux de hyp6.
R0 = plafond actuel (Δ=16 bits, ≤ 12 familles, ≤ 6 variantes) ; R1 = registre complet (toutes les hypothèses compressives conservées par la recherche, ≤ 2500, aucune limite de familles ; plafond DIAGNOSTIQUE) ;
R2 = rétention adaptative : familles par plausibilité jusqu'à 95 % de masse, puis familles de signature d'intervention nouvelle, au plus 24 familles.
D2 = Σ_{f<g} w_f w_g · JS(p_f, p_g) : divergence de Jensen-Shannon entre les prédictions Bernoulli des familles (p = P(y|B) si B vrai, P(y|¬B) sinon), pondérée par les pseudo-poids de famille (non calibrés)."""
import sys, os, time, random, collections
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "c5ap")); sys.path.insert(0, os.path.join(HERE, "..", "c5")); sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "..", "v17", "lang"))
import numpy as np
import lang as L, lang4, hyp6 as H6
from lang import Hyp, mdl_of, lit_cost, NLIT_KIND, BEAM, DEPTH, EVAL_BUDGET, ghost, body_true
MAXKEEP = 2500
def mine_all(events, seed, budget=EVAL_BUDGET):
    """Parcours identique à H6.mine6 ; retourne toutes les hypothèses positives compressives conservées (triées par bits), le jeu de données (événements + sondes), Nr."""
    t0 = time.time(); pr = H6.probes6(events); allev = events + pr; Nr = len(events); ds = L.Dataset(allev, "L1"); ds.build(); mask = np.zeros(ds.N, bool); mask[:Nr] = True; rng = random.Random(seed); evals = 0; store = {}
    root_bits = mdl_of(ds, [], mask)[0]
    def ev(lits):
        nonlocal evals
        evals += 1; bits, probs, b = mdl_of(ds, lits, mask); h = Hyp(lits, bits, probs, b)
        if lits and probs[True] > probs[False] + 0.05 and bits < root_bits:
            k = tuple(sorted((l["name"] for l in lits), key=str)); store.setdefault(k, h)
            if len(store) > MAXKEEP * 2:
                keep = sorted(store.items(), key=lambda kv: kv[1].bits)[:MAXKEEP]; store.clear(); store.update(keep)
        return h
    lits = list(ds.lits); rng.shuffle(lits); first = []
    for l in lits:
        if evals >= budget: break
        first.append((ev([l]), l))
    ok = ds.xvalid & mask; screen, sev = lang4.screen_ranks(ds, ds.y, mask, first, ok); evals += sev
    first.sort(key=lambda t: min(t[0].bits, screen.get(t[1]["name"], np.inf))); pool = []; perkind = {}
    for h, l in first:
        kd = l["name"][0][:2] if l["kind"] != "const" else l["name"][0]
        if kd in ('eq', 'ne', 'lt', 'Re', 'No', 'La', 'Ch', 'Se', 'zR') or perkind.get(kd, 0) < NLIT_KIND: perkind[kd] = perkind.get(kd, 0) + 1; pool.append(l)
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
    return sorted(store.values(), key=lambda h: h.bits), ds, Nr, evals, time.time() - t0
def registry(hs, ds, Nr, events, mode, audit_fn=None, vsrules=None):
    if not hs: return H6.Reg([], {"n_hyp": 0, "n_fam": 0, "n_models": 0, "mem_bytes": 0}, 0, 0.0)
    b0 = hs[0].bits; y = ds.y[:Nr]; fam = collections.OrderedDict(); delta = 16.0 if mode == "R0" else (1e9 if mode == "R1" else 1e9)
    sel = [h for h in hs if h.bits <= b0 + delta]
    for h in sel: fam.setdefault(H6.core_of(h), []).append(h)
    fams = []
    for core, mem in fam.items():
        mem.sort(key=lambda h: (h.bits, len(h.lits))); seen = set(); vars_ = []
        for h in mem:
            key = (h.b[:Nr].tobytes(), h.b[Nr:].tobytes())
            if key in seen: continue
            seen.add(key); vars_.append(h)
            if len(vars_) >= H6.MAXVAR: break
        best = mem[0]; bb = best.b[:Nr]; fp = bb & ~y; fn = (~bb) & y & ds.xvalid[:Nr]
        fams.append({"core": core, "bits": best.bits, "struct": sum(lit_cost(l) + 1.0 for l in best.lits), "n_cx": int((fp | fn).sum()), "n_variants_in_delta": len(mem), "vars": [{"h": h, "bits": h.bits} for h in vars_], "ext_best": bb.tobytes(), "psig": best.b[Nr:].tobytes()})
    fams.sort(key=lambda f: f["bits"]); nall = len(fams)
    if mode == "R0": fams = fams[:H6.MAXFAM]
    elif mode == "R2":
        w = np.array([2.0 ** (-(f["bits"] - fams[0]["bits"])) for f in fams]); w = w / w.sum(); out = []; mass = 0.0; seenp = set()
        for f, wf in zip(fams, w):
            if len(out) >= 24: break
            if mass < 0.95 or f["psig"] not in seenp: out.append(f); mass += wf; seenp.add(f["psig"])
        fams = out
    mem_b = sum(h.b.nbytes for f in fams for v in f["vars"] for h in [v["h"]])
    R = H6.Reg(fams, {"n_hyp": len(hs), "n_fam_all": nall, "n_fam": len(fams), "n_models": sum(len(f["vars"]) for f in fams), "mem_bytes": int(mem_b)}, 0, 0.0)
    R.good = [h for h in sel if audit_fn(h)] if audit_fn else []; R.sel = sel; return R
def vs_registry(rules, ds, Nr, events):
    """Registre issu de l'espace de versions : règles cohérentes regroupées par cœur relationnel ; coût = bits de structure ; probabilités P(y|B), P(y|¬B) estimées sur les événements d'entraînement."""
    y = ds.y; ok = ds.xvalid; fams = collections.OrderedDict(); items = []
    for r in rules:
        b = np.frombuffer(r["ext"], dtype=bool).copy(); k1 = int((b & y & ok).sum()); n1 = int((b & ok).sum()); k0 = int((~b & y & ok).sum()); n0 = int((~b & ok).sum())
        probs = {True: (k1 + .5) / (n1 + 1), False: (k0 + .5) / (n0 + 1)}; h = Hyp(r["lits"], r["bits"], probs, np.concatenate([b, np.zeros(0, bool)]))
        fams.setdefault(H6.core_of(h), []).append(h)
    out = []
    for core, mem in fams.items():
        mem.sort(key=lambda h: (h.bits, len(h.lits))); seen = set(); vars_ = []
        for h in mem:
            if h.b.tobytes() in seen: continue
            seen.add(h.b.tobytes()); vars_.append(h)
            if len(vars_) >= H6.MAXVAR: break
        out.append({"core": core, "bits": mem[0].bits, "struct": mem[0].bits, "n_cx": 0, "n_variants_in_delta": len(mem), "vars": [{"h": h, "bits": h.bits} for h in vars_], "ext_best": mem[0].b.tobytes()})
    out.sort(key=lambda f: f["bits"]); R = H6.Reg(out[:H6.MAXFAM], {"n_rules": len(rules), "n_fam_all": len(out), "n_fam": len(out[:H6.MAXFAM]), "n_models": sum(len(f["vars"]) for f in out[:H6.MAXFAM]), "mem_bytes": 0}, 0, 0.0); return R
def js(p, q):
    m = (p + q) / 2
    def kl(a, b):
        a = np.clip(a, 1e-12, 1 - 1e-12); b = np.clip(b, 1e-12, 1 - 1e-12); return a * np.log2(a / b) + (1 - a) * np.log2((1 - a) / (1 - b))
    return (kl(p, m) + kl(q, m)) / 2
def disagree3(reg, cds, kind, scheme="fam"):
    """kind : D0 (Y = p≥0,5, vote de famille pondéré), D1 (Y = corps), D2 (JS probabiliste). Retourne un score par événement de cds."""
    if cds.lits is None: cds.build()
    tn = {l["name"]: l for l in cds.lits}; N = cds.N; w = H6.weights(reg, scheme) if reg.fams else np.array([]); fid = []; Yb = []; Bd = []; Pp = []
    for fi, f in enumerate(reg.fams):
        for v in f["vars"]:
            h = v["h"]; lits = []; ok = True
            for n in h.names():
                l = tn.get(n) or ghost(cds, n)
                if l is None: ok = False; break
                lits.append(l)
            b = body_true(cds, lits) if ok else np.zeros(N, bool); p = np.where(b, h.probs[True], h.probs[False]); fid.append(fi); Bd.append(b); Pp.append(p); Yb.append(p >= .5)
    if not fid: return np.zeros(N)
    fid = np.array(fid); nf = len(reg.fams); fw = np.array([w[fid == f].sum() for f in range(nf)])
    if kind in ("D0", "D1"):
        Y = np.array(Yb if kind == "D0" else Bd); P1 = np.zeros(N)
        for f in range(nf):
            m = fid == f
            if m.any(): wf = w[m] / w[m].sum(); P1 += fw[f] * (((wf[:, None] * Y[m]).sum(0)) >= .5)
        return np.minimum(P1, 1 - P1)
    Pf = np.zeros((nf, N))
    for f in range(nf):
        m = fid == f
        if m.any(): wf = w[m] / w[m].sum(); Pf[f] = (wf[:, None] * np.array(Pp)[m]).sum(0)
    D = np.zeros(N)
    for f in range(nf):
        for g in range(f + 1, nf): D += fw[f] * fw[g] * js(Pf[f], Pf[g])
    return D
