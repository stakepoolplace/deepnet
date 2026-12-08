"""v18 / diagnostic S (représentation de l'état), DEV uniquement, exploratoire. Cherche des contre-exemples minimaux : deux événements dont la représentation
(état perçu avant + entité cliquée [+ historique]) est identique et dont le résultat réel diffère (progression, pénalité). Résultat réel lu dans le générateur
(instrument). Joueur uniforme aléatoire, R après GAME_OVER. Perceiver choisi par argument (v17 | v18)."""
import sys, os, random, collections, json
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "v17", "lang")); sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "..", "scripts"))
import cogd_gen as G
def trace(world, e, n, seed):
    rr = random.Random(seed); g = G.DGame("cogd-" + e); evs = []; hist = []; life = 0
    while len(evs) < n:
        if g.state == "GAME_OVER": g.step("R"); hist = []; life += 1; continue
        if g.state == "WIN": break
        ents = world.perceive(g.render())
        if not ents: g.step("R"); hist = []; continue
        c = rr.choice(ents); lv = g.lvl(); lvl0 = g.done; u0 = g.used
        pr0 = sum(m.prog(s) for m, s in zip(lv.mods, g.cur)); st0 = g.cur
        g.step("C %d %d" % c["click"]); pen = g.used - u0 - 1 if g.done == lvl0 else 0
        pr1 = sum(m.prog(s) for m, s in zip(lv.mods, g.cur)) if g.done == lvl0 else pr0 + 1
        cell = lv.cell_at(*c["click"])
        out = (min(pr1 - pr0, 1), int(pen > 0))
        rep = frozenset((x["key"], x["col"], x["shp"], x["n"]) for x in ents)
        evs.append({"lvl": lvl0, "rep": rep, "click": c["key"], "out": out, "hist": tuple(hist[-2:]), "state": st0, "cell": cell, "ents": ents})
        hist.append(c["key"])
        if g.done != lvl0: hist = []
    return evs
def conflicts(evs, lvl_in_rep, with_hist):
    d = collections.defaultdict(set); ex = {}
    for e in evs:
        k = (e["rep"], e["click"], e["lvl"] if lvl_in_rep else None, e["hist"] if with_hist else None)
        d[k].add(e["out"]); ex.setdefault(k, {}).setdefault(e["out"], e)
    bad = [k for k, v in d.items() if len(v) > 1]
    return len(bad), len(d), [ex[k] for k in bad[:2]]
if __name__ == "__main__":
    import world, world18
    which = sys.argv[1]; w = world if which == "v17" else world18
    tot = collections.Counter()
    for e in sys.argv[2:]:
        evs = trace(w, e, 1500, 1)
        r0 = conflicts(evs, False, False); r1 = conflicts(evs, False, True)
        print(which, e, "événements", len(evs), "| conflits (état perçu + clic) %d/%d" % r0[:2], "| avec 2 clics d'historique %d/%d" % r1[:2], flush=True)
