"""DEV-01″ §3 : entonnoir d'acquisition de la compétence d'allumage en W1 (diagnostic). Usage : python3 funnel.py <graine_min> <graine_max> [T1]"""
import sys, random; sys.path.insert(0, '.')
import numpy as np, dev_run as R
from dev_world import Grid
from dev_agent import Reach, Lib
from multiprocessing import Pool
def job(a):
    seed, T1 = a; rng = random.Random(seed * 1009 + sum(map(ord, "C"))); reach = Reach(rng); reach.mastered = False; lib = Lib(reach); mem = R.Mem(); state = {}; g = Grid("W1", seed)
    core = R.develop("C", g, rng, T1, lib, mem, "W1", 10 ** 9, None, state); padshape = g.shape["pad"]; blockshape = g.shape["block"]
    lit_sk = [s for s in lib.skills.values() if s.event == "lit"]; fun = state.get("funnel", []); litf = [f for f in fun if f[0] == "lit"]
    pending_lit = [p for p in state.get("pending", {}).values() if p["event"][0] == "lit"]
    enc = getattr(core, "first_caused", None); ident = core.stats.controllable(("lit", padshape, 1)) if hasattr(core.stats, "controllable") else None
    if lit_sk: cat = "promue"
    elif enc is None: cat = "effet_jamais_rencontre_par_l_agent"
    elif not litf and not pending_lit and not any(k[0] for k in []): cat = "effet_rencontre_aucun_candidat_compile"
    elif litf and all(f[2] < 4 for f in litf): cat = "candidat_verifie_echoue"
    elif pending_lit: cat = "candidat_en_attente_non_termine"
    else: cat = "autre"
    return {"seed": seed, "cat": cat, "enc": enc, "ident": bool(ident), "n_cand_lit": len(litf) + len(pending_lit), "ver": litf, "lit_nslots": [s.nslots for s in lit_sk], "acq": [x for x in state.get("acq", [])], "grip_acq": any(s.event == "grip" for s in lib.skills.values()), "rej": len(state.get("rejected", ()))}
if __name__ == "__main__":
    s0, s1 = int(sys.argv[1]), int(sys.argv[2]); T1 = int(sys.argv[3]) if len(sys.argv) > 3 else 8000
    with Pool(8) as p: rows = p.map(job, [(s, T1) for s in range(s0, s1 + 1)])
    import collections; print(collections.Counter(r["cat"] for r in rows))
    for r in rows[:12]: print(r["seed"], r["cat"], "rencontre à", r["enc"], "contrôlable", r["ident"], "candidats", r["n_cand_lit"], "vérifs (n,ok,t_cand,t_fin,len)", [(f[1], f[2], f[3], f[4], f[5]) for f in r["ver"]], "rej", r["rej"])
    print("moyenne candidats d'allumage par graine %.2f ; longueur des chemins candidats" % np.mean([r["n_cand_lit"] for r in rows]), collections.Counter(f[5] for r in rows for f in r["ver"]))
    print("réussites de vérification (ok sur 5) :", collections.Counter(f[2] for r in rows for f in r["ver"]))
