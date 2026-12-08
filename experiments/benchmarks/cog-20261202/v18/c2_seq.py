"""v18 C2 / H10 : évaluation stratifiée de SEQ (catégories fixées dans PREREGISTRATION_V18_C2.md). Moteur P1 inchangé, L0 et L1, N=400, 3 graines."""
import sys, os, json, collections
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import c2lib, lang
from c2_run import load, prep_env, SEEDS
from c2_gen import SEQ, DATA
def job(e):
    try:
        d = load(e); ls, env, sets = prep_env(e, d); out = []
        for sd in SEEDS:
            tr_all, te = sets[sd]
            for L in ("L0", "L1"):
                ds = lang.Dataset([x["P1"] for x in tr_all[:400]], L); m = lang.induce(ds); dte = lang.Dataset([x["P1"] for x in te], L); p = m.predict(dte) >= .5; y = dte.y
                idx = [i for i, ev in enumerate(te) if ev["truth"]["role"] == "item" and dte.xvalid[i]]
                if not idx: out.append({"env": e, "seed": sd, "L": L, "n": 0}); continue
                T = [te[i]["truth"] for i in idx]; Y = np.array([bool(y[i]) for i in idx]); Pp = np.array([bool(p[i]) for i in idx])
                attrs = [tuple(dte.attr[a][i, dte.xi[i]] for a in ("col", "shp", "n")) for i in idx]; byx = collections.defaultdict(set)
                for a, yy in zip(attrs, Y): byx[a].add(bool(yy))
                rep = lambda ev: frozenset((x["key"], x["col"], x["shp"], x["n"]) for x in ev["P1"]["before"]); hh = collections.defaultdict(set)
                for ev in te: hh[(rep(ev), ev["truth"]["click"])].add(ev["truth"]["hist"])
                share = Y.mean()
                strata = {"ordre_correct": np.array([t["prog"] == 1 for t in T]), "ordre_incorrect": np.array([t["pen"] == 1 for t in T]), "sans_effet": np.array([t["prog"] == 0 and t["pen"] == 0 for t in T]),
                          "premier_element": np.array([te[i]["truth"]["state"][te[i]["truth"]["mod"]] == 0 for i in idx]), "elements_suivants": np.array([te[i]["truth"]["state"][te[i]["truth"]["mod"]] > 0 for i in idx]),
                          "changement": Y, "absence_changement": ~Y, "rare": (Y == (share < .5)) & (min(share, 1 - share) < .10), "discriminant": np.array([len(byx[a]) > 1 for a in attrs]),
                          "memes_etats_historiques_differents": np.array([len(hh[(rep(te[i]), te[i]["truth"]["click"])]) > 1 for i in idx])}
                row = {"env": e, "seed": sd, "L": L, "n": len(idx), "mag": env.mag, "rule": str(m.stages[0][0].names()), "acc": float((Pp == Y).mean()), "base_majorite": float(max(share, 1 - share))}
                for k, mk in strata.items(): row["s_" + k] = [int(mk.sum()), float((Pp[mk] == Y[mk]).mean()) if mk.sum() else None]
                from lang import balanced_acc
                row["Q"] = balanced_acc(Pp.astype(float), Y)[0] if Y.sum() and (~Y).sum() else float("nan"); out.append(row)
        return out
    except Exception as ex: return [{"env": e, "error": repr(ex)[:300]}]
if __name__ == "__main__":
    from multiprocessing import Pool
    envs = [e for e in SEQ if os.path.exists(os.path.join(DATA, e + ".pkl"))]
    with Pool(8) as p, open(os.path.join(HERE, "results-c2-seq.jsonl"), "w") as f:
        for rows in p.imap_unordered(job, envs, chunksize=1):
            for r in rows: f.write(json.dumps(r) + "\n")
            f.flush(); print(rows[0]["env"], "ok" if "error" not in rows[0] else rows[0]["error"], flush=True)
