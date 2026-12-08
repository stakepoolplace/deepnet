"""v14 ground truth of cogd-* (generator side only; never read by the agent except through the oracle file written by make_oracle.py).
For each level: modules (type, actor cells, gate cells, matching actor->gate pairs), goal cell, decoy cells. Cells are generator grid cells (cx, cy)."""
import sys, os
sys.path.insert(0, "/home/eric/git/deepnet/scripts")
import cogd_gen as g
def level_truth(lv):
    mods = []; goal = None; decoys = []
    for mi, m in enumerate(lv.mods):
        n = type(m).__name__
        if n == "Goal": goal = m.c
        elif n == "Decoy": decoys += list(m.cells)
        elif n == "Key":
            gates = [m.tc[t] for t in range(m.p)]; pairs = [(m.ac[a], m.tc[t]) for a in range(m.na) for t in range(m.p) if m.match(a, t)]
            mods.append(dict(idx=mi, type=n, actors=list(m.ac), gates=gates, pairs=pairs, any=bool(m.any), te=m.te))
        else: mods.append(dict(idx=mi, type=n, cells=list(getattr(m, "cells", []))))
    return dict(mods=mods, goal=goal, decoys=decoys, opt=lv.opt)
def env_truth(eid):
    G = g.DGame(eid); return [level_truth(lv) for lv in G.levels]
def key_only(T): return all(all(m["type"] == "Key" for m in L["mods"]) and L["goal"] is not None for L in T)
if __name__ == "__main__":
    out = []
    for t in range(1, 17):
        for i in range(12):
            e = "cogd-%02d-%d" % (t, i)
            try: T = env_truth(e)
            except Exception as ex: print(e, "ERR", ex); continue
            kinds = sorted({m["type"] for L in T for m in L["mods"]}); nd = sum(len(L["decoys"]) for L in T)
            out.append((e, kinds, nd, key_only(T)))
    ko = [e for e, k, nd, ok in out if ok]; print(len(out), "envs;", len(ko), "all-Key:", ko)
    import json; json.dump(out, open(os.path.dirname(os.path.abspath(__file__)) + "/inventory.json", "w"))
