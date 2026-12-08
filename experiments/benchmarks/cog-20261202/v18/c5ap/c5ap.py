"""C5a′ : états construits, structures eq / conj / ctx, registres R0, R1w (C5a, code inchangé) et hiérarchique (hyp6). Voir PREREGISTRATION_V18_C5AP.md.
Usage : python3 c5ap.py <sortie.jsonl> <struct> <graine_min> <graine_max> ; THETA lu dans theta.json si présent."""
import sys, os, json, random, collections
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "c5")); sys.path.insert(0, os.path.join(HERE, "..", "..", "v17", "lang"))
import numpy as np
import lang as L, world5 as W5, world6 as W6, hyp5 as H5, hyp6 as H6
from lang import ghost, body_true
TS = ("col", "shpr", "ori"); N0 = 150
def auc(score, lab):
    s = np.asarray(score, float); l = np.asarray(lab, bool)
    if l.all() or (~l).all(): return float("nan")
    pos = s[l]; neg = s[~l]; return float(np.mean([(p > n) + .5 * (p == n) for p in pos for n in neg]))
def make_world(struct, T, sd, nch=None):
    nch = (2 if struct == "ctx" else 1) if nch is None else nch
    return W6.Chim6(T, sd, struct=struct, T2=TS[(TS.index(T) + 1) % 3], nch=nch)
def stream(struct, T, sd, nch=None):
    w = make_world(struct, T, sd, nch); env = W5.Env(w); r = random.Random(sd + 1000); evs = [env.step(r.choice(w.render())["key"]) for _ in range(N0 + 60)]
    return w, [e for e in evs if not e["_dissoc"]][:N0]
def build_states(w):
    """États construits (main = acteur j ; lampe allumée ou non pour conj) avec préfixe réel ; candidats = un événement par entité, chacun dans sa vie (préfixe copié)."""
    evs = []; states = []; nid = 5 * 10 ** 5
    lits = (False, True) if w.struct == "conj" else (False,)
    for lit in lits:
        for j in range(w.p):
            w.reset(); env = W5.Env(w, life_len=99); pre = []
            if lit: pre.append(env.step(w.lamp_key()))
            pre.append(env.step((w.actors[j]["x"] // 4, w.actors[j]["y"] // 4))); st = w.render(); rows = []; dis = []; gate = []; truth = []
            for x in st:
                nid += 1; k = x["key"]; evs += [dict(p, life=nid) for p in pre]; evs.append({"eid": "cand", "level": 0, "life": nid, "before": st, "click": k, "after": st, "levelup": False, "state": "NOT_FINISHED"}); rows.append(len(evs) - 1)
                dis.append(bool(w.dissoc(k))); isg = k in w.gate_keys(); gate.append(isg)
                truth.append(bool(w._true(w.actors[j], next(g for g in w.gates.values() if (g["x"] // 4, g["y"] // 4) == k))) if isg else False)
            states.append({"hand": j, "lit": lit, "rows": np.array(rows), "dis": np.array(dis), "gate": np.array(gate), "truth": np.array(truth)})
    cds = L.Dataset(evs, "L1"); cds.build(); return cds, states
def make_correct(cds, states):
    tn = {l["name"]: l for l in cds.lits}; gr = np.concatenate([s["rows"][s["gate"]] for s in states]); gt = np.concatenate([s["truth"][s["gate"]] for s in states])
    def correct(h):
        lits = []
        for n in h.names():
            l = tn.get(n) or ghost(cds, n)
            if l is None: return False
            lits.append(l)
        b = body_true(cds, lits); p = np.where(b, h.probs[True], h.probs[False]); return bool(((p >= .5)[gr] == gt).all())
    return correct
def metrics(D, st, avail_gate=None):
    d = D[st["rows"]]; dis = st["dis"]; mx = float(d.max()) if len(d) else 0.0; top = np.where(d >= mx - 1e-12)[0] if mx > 1e-12 else np.array([], int); pos = d > 1e-12
    return {"maxD": mx, "active": bool(mx > 1e-12), "top1": float(dis[top].mean()) if len(top) else 0.0, "auc": auc(d, dis) if dis.any() else float("nan"), "par": float((~dis[pos]).mean()) if pos.any() else float("nan"),
            "n_dis": int(dis.sum()), "n_cand": int(len(dis)), "rand_top1": float(dis.mean())}
def holdout_ba(reg, events):
    """Détection autonome d'insuffisance : précision équilibrée de la famille de tête sur le dernier tiers (par vies) des événements de l'agent."""
    lives = sorted({e["life"] for e in events}); cut = lives[int(len(lives) * .7)] if len(lives) > 3 else None
    if cut is None or not reg.fams: return float("nan")
    ho = [e for e in events if e["life"] >= cut]; ds = L.Dataset(ho, "L1"); ds.build()
    if not ds.y.any() or ds.y.all(): return float("nan")
    pm, _ = H6.predict_family_matrix(type("R", (), {"fams": reg.fams[:1]})(), ds)
    if not pm: return float("nan")
    p = np.array([pp for _, _, _, pp in pm]).mean(0); return L.balanced_acc(p, ds.y)[0]
def evaluate_world(struct, T, sd, nch, theta):
    res = {"nch": nch}
    w, ev = stream(struct, T, sd, nch); cds, states = build_states(w); correct = make_correct(cds, states); arms = {}
    for nm, mode, sc in (("A", "R0", "Du"), ("B", "R1w", "Dw")):
        M = H5.mine(ev, mode, sd, T=T); Du, He, Dw = H5.disagreement(M, cds); D = Du if sc == "Du" else Dw
        arms[nm] = {"retained_func": any(correct(m["h"]) for m in M.items), "retained_fam": any(H5.fam_of(m["h"]) == frozenset({T}) for m in M.items), "n_models": len(M.items), "evals": M.evals, "secs": round(M.secs, 1), "gen_fam": M.info.get("gen_true"),
                    "states": [metrics(D, st) for st in states]}
    reg = H6.mine6(ev, sd, audit_fn=correct); regO = H6.with_oracle(reg)
    def run6(nm, rg, scheme, key):
        D1, D2, Df, gh = H6.disagree(rg, cds, scheme); D = {"D1": D1, "Df": Df}[key]
        arms[nm] = {"retained_func": any(correct(v["h"]) for f in rg.fams for v in f["vars"]), "n_models": len(rg.items()), "n_fam": len(rg.fams), "states": [metrics(D, st) for st in states], "ghost": gh,
                    "D2mass": [float(D2[st["rows"]].max()) for st in states], "fam_variants": [f["n_variants_in_delta"] for f in rg.fams], "fam_core": [str(sorted(f["core"])) for f in rg.fams], "evals": rg.evals, "secs": round(rg.secs, 1)}
    run6("Z", reg, "flat", "Df"); run6("G", reg, "famflat", "D1"); run6("C", reg, "fam", "D1"); run6("D", reg, "famcx", "D1"); run6("Dor", regO, "famcx", "D1"); run6("Cor", regO, "fam", "D1")
    arms["info"] = dict(reg.info); res["arms"] = arms; res["holdout_ba"] = holdout_ba(reg, ev); res["gen_func"] = reg.info["gen_func"]
    res["dis_any"] = [bool(st["dis"].any()) for st in states]; res["n_gate_pos"] = int(sum(1 for e in ev if e["click"] in w.gate_keys() and e["after"] != e["before"]))
    D1, _, _, _ = H6.disagree(reg, cds, "famcx"); res["selection_oracle_resolvable"] = [bool((D1[st["rows"]][st["dis"]] > 1e-12).any()) if st["dis"].any() else None for st in states]
    return res
def job(a):
    struct, sd, theta = a; T = TS[sd % 3]; res = {"seed": sd, "T": T, "struct": struct, "theta": theta}
    res["main"] = evaluate_world(struct, T, sd, None, theta)
    if struct in ("eq", "and"): res["noch"] = evaluate_world(struct, T, sd, 0, theta)
    return res
if __name__ == "__main__":
    from multiprocessing import Pool
    out, struct, s0, s1 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    theta = json.load(open(os.path.join(HERE, "theta.json"))) if os.path.exists(os.path.join(HERE, "theta.json")) else {"C": 0.05, "D": 0.05}
    with Pool(int(os.environ.get("NP", 8))) as p, open(out, "a") as f:
        for r in p.imap_unordered(job, [(struct, sd, theta) for sd in range(s0, s1 + 1)]): f.write(json.dumps(r, default=str) + "\n"); f.flush(); print("ok", r["seed"], flush=True)
