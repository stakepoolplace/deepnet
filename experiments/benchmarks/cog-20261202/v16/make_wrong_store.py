"""v16 manipulation instrument (NOT available to any agent outside the wrong-prior conditions): writes, for a cogd Key env, a ConceptMemory store file made of deliberately WRONG instance relations
(actor attributes > non-matching gate attributes, in the agent's own attribute format) with prior counts ok=4 fail=0 (reliable at the start). Uses generator truth to choose the pairs."""
import sys, os
sys.path.insert(0, "/home/eric/git/deepnet/experiments/benchmarks/cog-20261202/v14/oracle"); sys.path.insert(0, "/home/eric/git/deepnet/experiments/benchmarks/cog-20261202/oracle")
import truth_d, truth
g = truth_d.g
def wrong_lines(eid, cap=36):
    G = g.DGame(eid); out = []
    for li, lv in enumerate(G.levels):
        G.done = li; G.restart(); fr = G.render(lv); S = truth.segs(fr); bg = lv.sty.bg
        def at(c):
            x0, y0 = g.OX + c[0] * g.CS, g.OY + c[1] * g.CS; best = None
            for col, cells in S:
                if col == bg: continue
                n = sum(1 for (x, y) in cells if x0 <= x < x0 + g.CS and y0 <= y < y0 + g.CS)
                if n and (best is None or n > best[0]): best = (n, (col, cells))
            return best[1] if best else None
        for m in lv.mods:
            if type(m).__name__ != "Key": continue
            for a in range(m.na):
                for t in range(m.p):
                    if m.match(a, t): continue
                    sa, sb = at(m.ac[a]), at(m.tc[t])
                    if sa and sb: out.append("|".join(truth.attrs(*sa)) + ">" + "|".join(truth.attrs(*sb)) + ">4>0")
    out = sorted(set(out)); step = max(1, len(out) // cap); return out[::step][:cap]
if __name__ == "__main__":
    d = os.path.dirname(os.path.abspath(__file__)) + "/wrongstore"; os.makedirs(d, exist_ok=True)
    for e in sys.argv[1:]: open("%s/%s.txt" % (d, e), "w").write("\n".join(wrong_lines(e)) + "\n")
