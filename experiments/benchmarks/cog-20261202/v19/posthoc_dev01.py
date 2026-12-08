"""POST-HOC (diagnostique, non préenregistré) : pourquoi C (bibliothèque W1) est-il moins bon que Cnolib en W2 ? Reproduit le pipeline de C (graines 101–112) et inspecte la bibliothèque à la fin de W2."""
import sys, random, copy; sys.path.insert(0, '.')
import numpy as np, dev_run as R
from dev_world import Grid
from dev_agent import Reach, Lib, Core
from multiprocessing import Pool
def job(seed):
    rng = random.Random(seed * 1009 + sum(map(ord, "C"))); reach = Reach(rng); reach.mastered = False; lib = Lib(reach); mem = R.Mem(); state = {}
    core1 = R.develop("C", Grid("W1", seed), rng, 8000, lib, mem, "W1", 10 ** 9, None, state); w1 = {k: (s.event, s.nslots) for k, s in lib.skills.items()}
    rng2 = random.Random(seed * 77 + sum(map(ord, "C"))); g2 = Grid("W2", seed); core2 = R.develop("C", g2, rng2, 12000, lib, mem, "W2", 10 ** 9, None, state)
    lit = [s for s in lib.skills.values() if s.event == "lit"]; res = {"seed": seed, "w1": w1, "n_skills_w2": len(lib.skills), "acq2": [a for a in state["acq"] if a[1] <= 12000][-6:]}
    best = 0.0
    for sk in lit:
        for k in range(3):
            ok = 0
            for i in range(20):
                c = Core(Grid("W2", seed), random.Random(i + 100 * k), 10 ** 9); c.layout(); c.caused = set(); b = (g2.shape["block"], g2.shape["pad"]) if sk.nslots == 2 else None
                if b: lib.run_macro(c, ("S", sk.name, b)); ok += int(c.g.goal("lit"))
            best = max(best, ok / 20)
    res["correct_binding_success"] = best
    res["classes_contain_w2"] = [(sk.name, [bool(cl & set(g2.shape.values())) for cl in sk.classes]) for sk in lit]
    res["n_macro_instances_w2"] = len(lib.macro_actions(sorted(g2.shape.values())))
    return res
if __name__ == "__main__":
    with Pool(8) as p: rows = p.map(job, range(101, 109))
    for r in rows: print(r)
