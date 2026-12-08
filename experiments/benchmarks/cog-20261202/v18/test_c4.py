"""Validation des instruments C4 (données C4)."""
import sys, os, glob
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import c4env, c2lib, lang, lang4, rekey, c4_run
from c2_run import load, prep_env
fails = []
def check(n, c, i=""): print(("OK    " if c else "ECHEC ") + n + (" " + i if i else "")); (None if c else fails.append(n))
envs = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.environ["C2DATA"] + "/*.pkl"))[:2]
for e in envs:
    d = load(e); ls, env, sets = prep_env(e, d); tr, te = sets[11]; full = rekey.to_P2(c2lib.uniq(d["train"][11])); trs = rekey.to_P2(tr[:200]); ds = c4_run.mk(trs)
    m0 = lang.induce(ds); m1, _ = lang4.induce4(ds); check("A == v17 sur y_loc (%s)" % e, [h[0].names() for h in m0.stages] == [h[0].names() for h in m1.stages] and m0.evals == m1.evals)
    stripped = [{"P2": x["P2"]} for x in trs]; cl1 = lang4.consequences([x["P2"] for x in trs]); cl2 = lang4.consequences([x["P2"] for x in stripped]); check("classes jointes sans méta-données (%s)" % e, cl1 == cl2)
    pms, cls = lang4.induce_decomposed(ds, "J"); k = len(pms); check("budget total C comparable (%s)" % e, sum(pm["budget"] for pm in pms) <= lang.EVAL_BUDGET + k and k >= 2, "problèmes %d budgets %s" % (k, [pm["budget"] for pm in pms][:3]))
    pmx, _ = lang4.induce_decomposed(ds, "J", mult=True); check("Cx : budget par problème = 150000 (%s)" % e, all(pm["budget"] == lang.EVAL_BUDGET for pm in pmx))
    cls_full = lang4.consequences([x["P2"] for x in full]); idx = c4_run.balanced(full, cls_full, 400); check("E/F : ensemble d'entraînement rééquilibré différent de C (%s)" % e, [full[i]["P2"]["click"] for i in idx][:50] != [x["P2"]["click"] for x in rekey.to_P2(c2lib.uniq(d["train"][11])[:50])])
    pd_, _ = lang4.induce_decomposed(ds, "J", pool="comp"); check("D : pool corrigé actif (%s)" % e, any(pm["trace"][0]["screen"] > 0 for pm in pd_))
check("graines C4 ≠ C3", c2lib._salted("x") != __import__("cog_gen").seed_of("C3", "x"))
print("échecs :", len(fails)); sys.exit(1 if fails else 0)
