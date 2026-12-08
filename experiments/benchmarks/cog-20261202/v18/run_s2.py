import sys; sys.path.insert(0, "."); import devval; devval.patch("val")
import diag_s, world18, cogd_gen as G
for e in sys.argv[1:]:
    g = G.DGame("cogd-" + e); fams = sorted({type(m).__name__ for lv in g.levels for m in lv.mods}); succ = [getattr(m, "succ", None) for lv in g.levels for m in lv.mods if hasattr(m, "succ")]
    evs = diag_s.trace(world18, e, 1500, 1); r0 = diag_s.conflicts(evs, False, False); r1 = diag_s.conflicts(evs, False, True)
    print(e, g.env.label(), fams, "succ par niveau", succ, "| conflits %d/%d | avec historique %d/%d" % (r0[0], r0[1], r1[0], r1[1]), flush=True)
