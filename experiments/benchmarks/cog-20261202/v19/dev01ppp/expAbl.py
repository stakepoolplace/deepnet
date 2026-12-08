"""V19 ablations des prédispositions (séparées de B′). Usage : python3 expAbl.py <sortie.jsonl> <graine_min> <graine_max> [T1]"""
import sys, os, json, random, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, dev_world, dev_run as R, dev_agent
from dev_world import Grid
from dev_agent import Reach, Lib, Core, Stats
CONDS = {"full": {}, "no_contact": {"ablate": ["no_contact"]}, "abs_coords": {"reach": {"absolute": True}}, "nopref": {"reach": {"nopref": True}}, "random_start": {"cfg": {"random_start": True}}, "ctx_action_only": {"ctx": True}}
VARS = {"V0": {}, "Vs": {"hist": 1, "simp": 1}}
def one(seed, T1, flags, spec):
    dev_world.CFG["random_start"] = bool(spec.get("cfg", {}).get("random_start")); keep = Stats.ctxs
    if spec.get("ctx"): Stats.ctxs = lambda self, o0, a: [("a", a)]
    try:
        rng = random.Random(seed * 1009 + sum(map(ord, "C"))); reach = Reach(rng, **spec.get("reach", {})); reach.mastered = False; lib = Lib(reach); mem = R.Mem(); state = {"flags": dict(flags), "ablate": spec.get("ablate", [])}; g = Grid("W1", seed)
        core = R.develop("C", g, rng, T1, lib, mem, "W1", 10 ** 9, None, state); lit = [s for s in lib.skills.values() if s.event == "lit"]; grip = [s for s in lib.skills.values() if s.event == "grip"]
        rec = {"reach": bool(lib.reach.mastered), "grip": bool(grip), "lit": bool(lit), "cls": R.classify(core, g)}
        if lit:
            sk = lit[0]; fshapes = {g.shape["block"], g.shape["pad"]}; own = tuple(sorted(c)[0] for c in sk.classes) if all(sk.classes) else None; ok = 0
            if own:
                dev_world.CFG["random_start"] = False
                for i in range(20):
                    c = Core(Grid("W1", seed), random.Random(i), 10 ** 9); c.layout(); c.caused = set()
                    try: lib.run_macro(c, ("S", sk.name, own)); ok += int(c.g.goal("lit"))
                    except Exception: pass
            rec.update({"lit_own_success": ok / 20, "lit_domain_exact": bool(all(set(c) <= fshapes for c in sk.classes))})
        return rec
    finally:
        Stats.ctxs = keep; dev_world.CFG["random_start"] = False
def job(a):
    seed, T1 = a
    try: return {"seed": seed, **{f"{cn}|{vn}": one(seed, T1, fl, spec) for cn, spec in CONDS.items() for vn, fl in VARS.items()}}
    except Exception:
        import traceback; return {"seed": seed, "ERR": traceback.format_exc()[-600:]}
if __name__ == "__main__":
    from multiprocessing import Pool
    outf = sys.argv[1]; s0, s1 = int(sys.argv[2]), int(sys.argv[3]); T1 = int(sys.argv[4]) if len(sys.argv) > 4 else 8000
    with Pool(8) as p, open(outf, "a") as f:
        for r in p.imap_unordered(job, [(sd, T1) for sd in range(s0, s1 + 1)]): f.write(json.dumps(r, default=str) + "\n"); f.flush()
