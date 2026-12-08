"""v18 / diagnostic P (perception), DEV uniquement. Pour chaque niveau : état générateur « acteur j en main » posé directement ; comparaison de l'entité perçue
dans la case de la main avec l'entité perçue de l'acteur j au repos, attribut par attribut. Argument 1 : v17 (coupe à 60) ou v18 (coupe à 62). Instrument privilégié."""
import sys, os, collections
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "v17", "lang"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "..", "scripts"))
import cogd_gen as G
ATT = ("col", "shp", "w", "h", "n", "shpn", "shpr", "ori", "sz")
def near(ents, cx, cy): return min(ents, key=lambda e: (e["x"] + e["w"] / 2 - cx) ** 2 + (e["y"] + e["h"] / 2 - cy) ** 2)
def cellc(c): return G.OX + c[0] * G.CS + G.CS // 2, G.OY + c[1] * G.CS + G.CS // 2
def audit(world, envs):
    out = collections.defaultdict(lambda: [0, 0])
    for e in envs:
        g = G.DGame("cogd-" + e)
        for i, lv in enumerate(g.levels):
            g.done = i; ms0 = lv.init(); g.cur = ms0; ents0 = world.perceive(g.render())
            for k, m in enumerate(lv.mods):
                if type(m).__name__ != "Key": continue
                for j, c in enumerate(m.ac):
                    ms = list(ms0); ms[k] = (j,) + tuple(ms0[k][1:]); g.cur = tuple(ms); ents = world.perceive(g.render())
                    hand = [x for x in ents if x["y"] >= 50]; act = near(ents0, *cellc(c))
                    for a in ATT:
                        out[(e, a)][1] += 1; out[(e, a)][0] += int(len(hand) == 1 and hand[0][a] == act[a])
    return out
if __name__ == "__main__":
    import world, world18
    envs = sys.argv[1:]
    for name, w in (("v17 coupe=60", world), ("v18 coupe=62", world18)):
        o = audit(w, envs); print(name)
        for e in envs: print("  ", e, " ".join("%s %.2f" % (a, o[(e, a)][0] / o[(e, a)][1]) for a in ATT))
