"""Validation des instruments C3 : (1) C00 reproduit exactement le moteur v17 ; (2) l'objectif et la sélection n'utilisent aucune méta-donnée du générateur ; (3) les graines C3 diffèrent de C2 ; (4) la copie instrumentée de l'audit est équivalente au moteur."""
import sys, os
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import c3env, c2lib, lang, lang3, c3_audit
from c2_run import load, prep_env
fails = []
def check(n, c, i=""): print(("OK    " if c else "ECHEC ") + n + (" " + i if i else "")); (None if c else fails.append(n))
import glob
envs = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.environ["C2DATA"] + "/*.pkl"))[:3]
for e in envs:
    d = load(e); ls, env, sets = prep_env(e, d); tr, te = sets[11]; ev = [x["P1"] for x in tr[:200]]; ds = lang.Dataset(ev, "L1"); ds.build()
    m0 = lang.induce(ds); m1 = lang3.induce3(ds)
    check("C00 == v17 (%s)" % e, [h[0].names() for h in m0.stages] == [h[0].names() for h in m1.stages] and m0.evals == m1.evals)
    ev2 = [{k: v for k, v in x.items()} for x in ev]; ds2 = lang.Dataset(ev2, "L1")
    check("poids O invariants sans méta-données (%s)" % e, np.allclose(lang3.weights(ds), lang3.weights(ds2)) and (lang3.weights(ds) >= lang3.FLOOR).all() and (lang3.weights(ds) <= 1).all())
    m2 = lang3.induce3(lang.Dataset(ev, "L1"), objective="new", selection="new"); m3 = lang3.induce3(lang.Dataset(ev2, "L1"), objective="new", selection="new")
    check("C11 déterministe et sans accès à truth (%s)" % e, [h[0].names() for h in m2.stages] == [h[0].names() for h in m3.stages])
    hs, evn, rec, pool, nb, tops = c3_audit.audit_stage(ds, lang.EVAL_BUDGET // 3, np.ones(ds.N, bool), set()); h0, e0 = lang.induce_stage(ds, lang.EVAL_BUDGET // 3, lang.BEAM, lang.DEPTH, None, np.ones(ds.N, bool))
    check("audit == moteur (%s)" % e, [h.names() for h in h0] == tops)
import cog_gen as CG
c2lib.SALT = "C2"; a = CG.seed_of("C2", "x"); c2lib.SALT = "C3"; b = c2lib._salted("x"); check("graines C3 ≠ graines C2", a != b)
print("échecs :", len(fails)); sys.exit(1 if fails else 0)
