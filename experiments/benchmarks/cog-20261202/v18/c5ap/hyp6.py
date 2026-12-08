"""C5a′ : registre d'hypothèses hiérarchique. Parcours de recherche, langage L1, MDL, pool « composition » : IDENTIQUES à C5 (`hyp5.mine`). Ce module ne change que l'organisation et le poids du registre.
Cœur relationnel (générique, aucune catégorie sémantique) : ensemble des littéraux de comparaison entre attributs (`eq`, `lt`, `regEq`), les attributs apparaissant comme variables ; les autres littéraux (constantes, seuils, `neq`, temporels, `zR`) sont des conditions d'application.
Famille syntaxique = cœur relationnel ; sans cœur : famille « const » indexée par les attributs contraints. Variantes d'une famille : conditions différentes ; fusionnées si elles ont la même extension ET la même signature d'intervention (psig), conservées sinon.
Poids : famille ∝ 2^-(bits de sa meilleure variante) (invariant au nombre de variantes) ; variantes ∝ 2^-(Δbits) normalisées dans la famille. Pseudo-poids, pas des probabilités calibrées.
Contre-exemples (condition D) : poids de famille ∝ 2^-(bits de structure + n_cx), n_cx = nombre de contre-exemples DISTINCTS (clé d'événement unique, plafonné) de la meilleure variante : faux positifs (corps vrai, réponse fausse) + faux négatifs ; le terme de code d'étiquettes n'est pas ajouté (pas de double comptage). Une absence de confirmation n'est pas un contre-exemple."""
import sys, os, math, random, time, collections
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "c5")); sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "..", "v17", "lang"))
import numpy as np
import lang as L, lang4
from lang import Hyp, mdl_of, lit_cost, NLIT_KIND, BEAM, DEPTH, EVAL_BUDGET, ghost, body_true
import hyp5 as H5
DELTA = 16.0; MAXFAM = 12; MAXVAR = 6; MAXKEEP = 2500; NSTATE = 40; CXCAP = 16
def core_of(h):
    c = set(); const_attrs = set()
    for n in h.names():
        if n[0] == "eq": c.add(("eq", n[1], n[2]))
        elif n[0] == "lt": c.add(("lt", n[1]))
        elif n[0] == "regEq": c.add(("regEq", n[3]))
        elif n[0] in ("cX", "cY", "tX", "tY"): const_attrs.add(n[1])
    return frozenset(c) if c else frozenset({("const",) + tuple(sorted(const_attrs))})
def probes6(events, nstate=NSTATE, prefix=3, perturb=False):
    """Sondes avec historique : pour chaque état récent, les clics non effectués, précédés des (≤ prefix) événements réels de la même vie (copie en vie fraîche)."""
    out = []; seen = set(); clicked = {}
    for e in events:
        sk = frozenset((x["key"], x["col"], x["shp"], x["n"]) for x in e["before"]); clicked.setdefault((sk, e["life"]), set()).add(e["click"])
    nid = 10 ** 6
    for i in range(len(events) - 1, -1, -1):
        e = events[i]; sk = frozenset((x["key"], x["col"], x["shp"], x["n"]) for x in e["before"])
        if sk in seen: continue
        seen.add(sk); pre = [x for x in events[max(0, i - prefix):i] if x["life"] == e["life"]]
        for x in e["before"]:
            if x["key"] in clicked[(sk, e["life"])]: continue
            nid += 1; seq = [dict(p, life=nid) for p in pre] + [{"eid": "probe", "level": 0, "life": nid, "before": e["before"], "click": x["key"], "after": (events[0]["after"] if perturb else e["before"]), "levelup": False, "state": "NOT_FINISHED", "_probe": True}]
            out += seq
        if len(seen) >= nstate: break
    return out
class Reg:
    def __init__(self, fams, info, evals, secs): self.fams = fams; self.info = info; self.evals = evals; self.secs = secs
    good = []; sel = []
    def items(self): return [(fi, v) for fi, f in enumerate(self.fams) for v in f["vars"]]
def mine6(events, seed, audit_fn=None, budget=EVAL_BUDGET, perturb=False, shuffle=True):
    """Retourne un registre de familles. `audit_fn(h)` : INSTRUMENT (jamais utilisé par la recherche) : renseigne `reg.good` (hypothèses fonctionnellement correctes dans Δ) et `info['gen_func']`."""
    t0 = time.time(); pr = probes6(events, perturb=perturb); allev = events + pr; Nr = len(events)
    ds = L.Dataset(allev, "L1"); ds.build(); mask = np.zeros(ds.N, bool); mask[:Nr] = True; rng = random.Random(seed); evals = 0; store = {}
    root_bits = mdl_of(ds, [], mask)[0]
    def ev(lits):
        nonlocal evals
        evals += 1; bits, probs, b = mdl_of(ds, lits, mask); h = Hyp(lits, bits, probs, b)
        if lits and probs[True] > probs[False] + 0.05 and bits < root_bits:
            k = tuple(sorted((l["name"] for l in lits), key=str)); store.setdefault(k, h)
            if len(store) > MAXKEEP * 2:
                keep = sorted(store.items(), key=lambda kv: kv[1].bits)[:MAXKEEP]; store.clear(); store.update(keep)
        return h
    lits = list(ds.lits)
    if shuffle: rng.shuffle(lits)
    first = []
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
    hs = sorted(store.values(), key=lambda h: h.bits)
    if not hs: return Reg([], {"n_hyp": 0}, evals, time.time() - t0)
    b0 = hs[0].bits; sel = [h for h in hs if h.bits <= b0 + DELTA]
    # événements réels distincts (clé d'unicité) pour les contre-exemples
    ukeys = [None] * Nr
    for i, e in enumerate(events): ukeys[i] = (frozenset((x["key"], x["col"], x["shp"], x["n"]) for x in e["before"]), e["click"], e["life"] if False else 0)
    y = ds.y[:Nr]
    fam = collections.OrderedDict()
    for h in sel: fam.setdefault(core_of(h), []).append(h)
    fams = []
    for core, mem in fam.items():
        mem.sort(key=lambda h: (h.bits, len(h.lits))); best = mem[0]; seen = set(); vars_ = []
        for h in mem:
            key = (h.b[:Nr].tobytes(), h.b[Nr:].tobytes())
            if key in seen: continue
            seen.add(key); vars_.append(h)
            if len(vars_) >= MAXVAR: break
        bb = best.b[:Nr]; fp = bb & ~y; fn = (~bb) & y & ds.xvalid[:Nr]
        cx = {ukeys[i] for i in np.where(fp | fn)[0]}; struct = sum(lit_cost(l) + 1.0 for l in best.lits)
        fams.append({"core": core, "bits": best.bits, "struct": struct, "n_cx": len(cx), "n_variants_in_delta": len(mem), "vars": [{"h": h, "bits": h.bits} for h in vars_], "ext_best": bb.tobytes()})
    fams.sort(key=lambda f: f["bits"]); n_fam_all = len(fams); fams = fams[:MAXFAM]
    good = [h for h in sel if audit_fn(h)] if audit_fn else []
    info = {"n_hyp": len(hs), "n_in_delta": len(sel), "n_fam_all": n_fam_all, "n_fam": len(fams), "n_models": sum(len(f["vars"]) for f in fams), "n_probe": len(pr), "budget_exhausted": evals >= budget, "gen_func": (bool(good) if audit_fn else None)}
    R = Reg(fams, info, evals, time.time() - t0); R.good = good; R.sel = sel; return R
def predict_family_matrix(reg, cds):
    """Pour chaque modèle (famille, variante) : prédiction binaire sur chaque événement de cds. Retourne liste de (famille, variante, Y, P)."""
    if cds.lits is None: cds.build()
    tn = {l["name"]: l for l in cds.lits}; N = cds.N; out = []; ghosts = 0; tot = 0
    for fi, f in enumerate(reg.fams):
        for v in f["vars"]:
            h = v["h"]; lits = []; ok = True; tot += 1
            for n in h.names():
                l = tn.get(n) or ghost(cds, n)
                if l is None: ok = False; break
                lits.append(l)
            if not ok: ghosts += 1
            b = body_true(cds, lits) if ok else np.zeros(N, bool); p = np.where(b, h.probs[True], h.probs[False]); out.append((fi, v, p >= .5, p))
    return out, ghosts / max(1, tot)
def weights(reg, scheme):
    """Poids par modèle. scheme : 'class' (C5a : poids de classe d'extension partagé) n'est pas réutilisé ici ; 'flat' : 2^-Δbits normalisé sur les modèles (aucune normalisation par famille) ;
    'fam' : famille ∝ 2^-bits_meilleure, variantes ∝ 2^-Δbits dans la famille ; 'famcx' : comme 'fam' avec bits_famille = struct + n_cx (contre-exemples distincts)."""
    items = reg.items()
    if not items: return np.array([])
    if scheme == "flat":
        b0 = min(v["bits"] for _, v in items); w = np.array([2.0 ** (-(v["bits"] - b0)) for _, v in items]); return w / w.sum()
    if scheme == "famflat":
        b0 = min(v["bits"] for _, v in items); w = []
        for f in reg.fams:
            fw = [2.0 ** (-(v["bits"] - b0)) for v in f["vars"]]; w += fw
        w = np.array(w); return w / w.sum()
    fb = [f["bits"] if scheme == "fam" else f["struct"] + min(f["n_cx"], CXCAP) for f in reg.fams]; m = min(fb); fw = np.array([2.0 ** (-(b - m)) for b in fb]); fw = fw / fw.sum(); w = []
    for fi, f in enumerate(reg.fams):
        vb = np.array([v["bits"] for v in f["vars"]]); vw = 2.0 ** (-(vb - vb.min())); vw = vw / vw.sum(); w += list(fw[fi] * vw)
    return np.array(w)
def disagree(reg, cds, scheme):
    """Retourne (D1 entre familles, D2 interne aux familles, D_flat) par candidat. D1 : masse minoritaire des prédictions de famille (prédiction de famille = vote pondéré de ses variantes) ;
    D2 : Σ_f w_f · min(part pondérée de variantes à 1, à 0) ; D_flat : masse minoritaire sur les modèles pondérés (pour 'flat')."""
    pm, gh = predict_family_matrix(reg, cds); N = cds.N; w = weights(reg, scheme)
    if not pm: return np.zeros(N), np.zeros(N), np.zeros(N), gh
    Y = np.array([y for _, _, y, _ in pm]); fid = np.array([fi for fi, _, _, _ in pm])
    Dflat = np.minimum((w[:, None] * Y).sum(0), (w[:, None] * (~Y)).sum(0))
    if scheme == "flat": return Dflat, np.zeros(N), Dflat, gh
    nf = len(reg.fams); fw = np.array([w[fid == f].sum() for f in range(nf)]); P1 = np.zeros(N); D2 = np.zeros(N)
    for f in range(nf):
        m = fid == f
        if not m.any(): continue
        wf = w[m] / w[m].sum(); pf = (wf[:, None] * Y[m]).sum(0); P1 += fw[f] * (pf >= .5); D2 += fw[f] * np.minimum(pf, 1 - pf)
    return np.minimum(P1, 1 - P1), D2, Dflat, gh

def with_oracle(reg):
    """INSTRUMENT (contrôle « oracle de conservation ») : ajoute au registre la meilleure hypothèse correcte si aucune n'y est ; le moteur ne sait pas laquelle est correcte."""
    import copy
    r = copy.copy(reg); r.fams = list(reg.fams); gid = {id(v["h"]) for f in reg.fams for v in f["vars"]}
    if reg.good and not any(id(h) in gid for h in reg.good):
        h = reg.good[0]; r.fams.append({"core": core_of(h), "bits": h.bits, "struct": sum(lit_cost(l) + 1.0 for l in h.lits), "n_cx": 0, "n_variants_in_delta": 1, "vars": [{"h": h, "bits": h.bits}], "ext_best": b"", "oracle_added": True})
    return r
