"""DEV-01″ Expérience A : acquisition autonome en W1 (aucun but fourni), variantes de consolidation. Usage : python3 expA.py <sortie.jsonl> <graine_min> <graine_max> [T1]"""
import sys, os, json, random, time, copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, dev_run as R
from dev_world import Grid
from dev_agent import Reach, Lib, Core
VARS = {"V0": {}, "Vh": {"hist": 1}, "Vs": {"hist": 1, "simp": 1}, "Vr": {"rel": 1}, "Vcu": {"rel": 1, "cons": "unif"}, "Vcp": {"rel": 1, "cons": "prog"}, "Vall": {"hist": 1, "simp": 1, "rel": 1, "cons": "prog"}, "Vp": {"pure": 1}, "Vsp": {"hist": 1, "simp": 1, "pure": 1}, "Vallp": {"hist": 1, "simp": 1, "rel": 1, "cons": "prog", "pure": 1}}
def run(seed, T1=8000, only=None):
    out = {"seed": seed}
    for vk, fl in VARS.items():
        if only and vk not in only: continue
        rng = random.Random(seed * 1009 + sum(map(ord, "C"))); reach = Reach(rng); reach.mastered = False; lib = Lib(reach); mem = R.Mem(); state = {"flags": dict(fl)}; g = Grid("W1", seed); t0 = time.time()
        core = R.develop("C", g, rng, T1, lib, mem, "W1", 10 ** 9, None, state)
        lit = [s for s in lib.skills.values() if s.event == "lit"]; grip = [s for s in lib.skills.values() if s.event == "grip"]; rec = {"grip": bool(grip), "lit": bool(lit), "acq": [list(a) for a in state.get("acq", [])], "secs": round(time.time() - t0, 1), "steps": core.steps}
        if lit:
            sk = lit[0]; ok = 0; own = tuple(sorted(c)[0] for c in sk.classes) if all(sk.classes) else None; ok_own = 0; fshapes = {g.shape["block"], g.shape["pad"]}
            for i in range(20):
                if own:
                    c = Core(Grid("W1", seed), random.Random(i), 10 ** 9); c.layout(); c.caused = set()
                    try: lib.run_macro(c, ("S", sk.name, own)); ok_own += int(c.g.goal("lit"))
                    except Exception: pass
            rec.update({"lit_nslots": sk.nslots, "lit_proglen": len(sk.prog), "lit_own_success": ok_own / 20, "lit_domain_exact": bool(all(set(c) <= fshapes for c in sk.classes)), "lit_time": next((a[1] for a in state["acq"] if len(a) > 2 and a[2] == "lit"), None)})
        rec["funnel"] = [(f[0], f[1], f[2], f[5]) for f in state.get("funnel", [])]; rec["soft"] = len(state.get("soft", {})); rec["rej"] = len(state.get("rejected", ()))
        out[vk] = rec
    return out
def job(a):
    try: return run(a[0], a[1], os.environ.get('VARS').split(',') if os.environ.get('VARS') else None)
    except Exception:
        import traceback; return {"seed": a[0], "ERR": traceback.format_exc()[-500:]}
if __name__ == "__main__":
    from multiprocessing import Pool
    outf = sys.argv[1]; s0, s1 = int(sys.argv[2]), int(sys.argv[3]); T1 = int(sys.argv[4]) if len(sys.argv) > 4 else 8000
    with Pool(8) as p, open(outf, "a") as f:
        for r in p.imap_unordered(job, [(sd, T1) for sd in range(s0, s1 + 1)]): f.write(json.dumps(r, default=str) + "\n"); f.flush()
