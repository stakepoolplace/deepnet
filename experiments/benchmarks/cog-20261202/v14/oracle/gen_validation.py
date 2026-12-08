"""v14 §3: independent validation sequences on the REAL cogd generator (in-process DGame, same rules as the protocol). Writes a text log replayed by OracleCheck.java:
  S <env> <nlevels>           new env
  C <level> <x> <y> <role> <idxlist>   click at pixel (x,y); role = truth role of the clicked cell a/g/o/n (n = no visible object); idxlist = comma-separated indices of pixels
                                        (y*64+x) that changed between the frames before/after; the frame BEFORE the click follows on the next line (4096 hex)
  R <level>  restart of the level (or after GAME_OVER)     L <level>  the level was completed (next records belong to level+1)
Seeds are drawn from a stream distinct from the experiment's (1..5 are the agent's seeds; here 1001+)."""
import sys, os, random, truth_d
g = truth_d.g
OX, OY, CS = g.OX, g.OY, g.CS
def run(eid, seed, out, nclicks=34):
    G = g.DGame(eid); rnd = random.Random(hash((eid, seed)) & 0xffffffff); out.write("S %s %d\n" % (eid, G.NL)); T = truth_d.env_truth(eid)
    def roles(lv_i):
        lv = G.levels[lv_i]; R = {}
        for m in lv.mods:
            n = type(m).__name__
            if n == "Key":
                for c in m.ac: R[tuple(c)] = "a"
                for c in m.tc: R[tuple(c)] = "g"
                if m.te: R[tuple(m.te)] = "o"
            elif n in ("Goal", "Decoy") or hasattr(m, "cells"):
                for c in getattr(m, "cells", []): R[tuple(c)] = "o"
        return R
    while G.state == "NOT_FINISHED":
        li = G.done; lv = G.lvl(); R = roles(li); n = 0
        def click(cell):
            nonlocal li, lv
            x, y = g.ccenter(cell); vis = tuple(cell) in {tuple(c) for c in lv.vis(G.cur)}; r = R.get(tuple(cell), "n") if vis else "n"
            before = G.render(); lvl0 = G.done; o = G.step("C %d %d" % (x, y))
            if G.done > lvl0 or G.state == "WIN": out.write("L %d\n" % li); return "up"
            after = o["grid"]; b = "".join("%x" % v for row in before for v in row); idx = [i for i in range(4096) if b[i] != after[i]]
            out.write("C %d %d %d %s %s\n%s\n" % (li, x, y, r, ",".join(map(str, idx)), b))
            if G.state == "GAME_OVER": G.step("R"); out.write("R %d\n" % li); return "go"
            return None
        def vis_cells(kind): return [c for c in lv.vis(G.cur) if R.get(tuple(c)) == kind]
        up = False
        while n < nclicks and not up:
            r = rnd.random(); acts = vis_cells("a"); gates = vis_cells("g"); others = vis_cells("o"); allv = list(lv.vis(G.cur))
            if r < 0.04:
                G.step("R"); out.write("R %d\n" % li); n += 1
                if G.state == "GAME_OVER": G.step("R"); out.write("R %d\n" % li)
                continue
            seq = []
            if r < 0.34 and acts: a = rnd.choice(acts); m = [m for m in lv.mods if type(m).__name__ == "Key" and a in m.ac]; m = m[0] if m else None; ai = m.ac.index(a) if m else 0
            if r < 0.34 and acts and m:
                ok = [m.tc[t] for t in range(m.p) if m.match(ai, t) and m.tc[t] in gates]; seq = [a] + ([rnd.choice(ok)] if ok else [])
            elif r < 0.49 and acts and gates:
                a = rnd.choice(acts); m = [m for m in lv.mods if type(m).__name__ == "Key" and a in m.ac]; ai = m[0].ac.index(a) if m else 0
                bad = [c for c in gates if m and not (c in m[0].tc and c in m[0].tc[:m[0].p] and m[0].match(ai, m[0].tc.index(c)))]; seq = [a] + ([rnd.choice(bad)] if bad else [])
            elif r < 0.59 and len(acts) >= 2 and gates: seq = [rnd.choice(acts), rnd.choice(acts), rnd.choice(gates)]
            elif r < 0.69 and gates: seq = [rnd.choice(gates)]
            elif r < 0.74: seq = [(rnd.randrange(g.GX), rnd.randrange(g.GY))]
            elif r < 0.79 and others: seq = [rnd.choice(others)]
            elif allv: seq = [rnd.choice(allv)]
            for c in seq:
                res = click(c); n += 1
                if res == "up": up = True; break
                if res == "go": break
        if up or G.state != "NOT_FINISHED": continue
        # force progress: restart until alive, then play the internal optimum
        while True:
            G.step("R"); out.write("R %d\n" % li)
            if G.state == "NOT_FINISHED": break
        R = roles(li)
        for c in lv.path:
            if click(c) == "up": break
SEEDS = tuple(int(v) for v in os.environ.get("VAL_SEEDS", "1001,1002").split(","))
def main():
    d = os.path.dirname(os.path.abspath(__file__)); envs = sys.argv[2:]; out = open(sys.argv[1], "w")
    for e in envs:
        for seed in SEEDS: run(e, seed, out)
    out.close()
if __name__ == "__main__": main()
