"""Tests de régression du perceur v18 (world18.perceive) et documentation de ses hypothèses codées en dur. Les tests marqués LIMITE documentent un comportement connu,
pas un comportement souhaité. Usage : python3 test_perceiver.py (code de sortie ≠ 0 si un test de régression échoue)."""
import sys, os
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "v17", "lang")); sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "..", "scripts"))
import cogd_gen as G, cog_gen as CG, world as W17, world18 as W18
fails = []; limits = []
def check(name, cond, info=""):
    print(("OK    " if cond else "ECHEC ") + name + (" " + info if info else "")); 
    if not cond: fails.append(name)
def limit(name, observed, info): print("LIMITE " + name + " : " + info + " -> " + str(observed)); limits.append((name, observed))
def blank(): return [[0] * 64 for _ in range(64)]
def draw(g, px, py, col, shape, size, rot):
    d = G.DDrawer.__new__(G.DDrawer); d.g = g; d.sty = None; o = 1 if size == 2 else 2
    for (x, y) in CG.cmask(shape, size, rot): g[py + o + y][px + o + x] = col
ENT = lambda g: [e for e in W18.perceive(g)]
SH = list(CG.CSH)
# 1. toutes formes x tailles x rotations, à la position de la main (rangées 55-61) : masque perçu complet
bad = 0; n = 0
for sh in SH:
    for sz in (1, 2):
        for rot in range(4):
            g = blank(); draw(g, 2, 55, 5, sh, sz, rot); es = ENT(g); n += 1; exp = CG.cmask(sh, sz, rot)
            if len(es) != 1 or es[0]["n"] != len(exp): bad += 1
check("main : %d combinaisons forme×taille×rotation perçues en entier (coupe 62)" % n, bad == 0, "écarts : %d" % bad)
# 2. régression du défaut : l'ancien perceur tronque au moins un objet de taille 2 à la rangée 55
t17 = 0
for sh in SH:
    g = blank(); draw(g, 2, 55, 5, sh, 2, 0); es = W17.perceive(g)
    if len(es) != 1 or es[0]["n"] != len(CG.cmask(sh, 2, 0)): t17 += 1
check("régression : l'ancien perceur (coupe 60) tronque la main de taille 2", t17 > 0, "formes tronquées : %d/%d" % (t17, len(SH)))
# 3. la jauge (rangées 62-63) n'est jamais une entité, même collée à la main
g = blank(); draw(g, 2, 55, 5, "tee", 2, 0)
for x in range(2, 40):
    g[62][x] = 7; g[63][x] = 7
es = ENT(g); check("jauge exclue (rangées 62-63) et non fusionnée avec la main", len(es) == 1 and es[0]["n"] == len(CG.cmask("tee", 2, 0)))
# 4. invariants : rotation (formes chirales), échelle
for sh in G.CH:
    imgs = []; oris = []; norm = []
    for rot in range(4):
        g = blank(); draw(g, 8, 8, 5, sh, 1, rot); e = ENT(g)[0]; imgs.append(e["shpr"]); oris.append(e["ori"]); norm.append(e["shpn"])
    check("rotation %s : shpr constant, ori et shp distincts (4 rotations)" % sh, len(set(imgs)) == 1 and len(set(oris)) == 4 and len(set(norm)) == 4)
    g1 = blank(); draw(g1, 8, 8, 5, sh, 1, 0); g2 = blank(); draw(g2, 8, 8, 5, sh, 2, 0); a, b = ENT(g1)[0], ENT(g2)[0]
    check("échelle %s : shpn identique entre taille 1 et 2, sz distinct" % sh, a["shpn"] == b["shpn"] and a["sz"] != b["sz"])
# 5. objets multicolores : un seul composant, couleur majoritaire (hypothèse codée en dur)
g = blank(); draw(g, 8, 8, 5, "tee", 2, 0)
ys = sorted({y for y in range(64) for x in range(64) if g[y][x] == 5}); ytop = ys[0]
for y in range(64):
    for x in range(64):
        if g[y][x] == 5 and y == ytop: g[y][x] = 9
es = ENT(g); check("multicolore : un seul objet", len(es) == 1)
limit("multicolore : un objet = une couleur (majoritaire), l'identité par motif est conservée", es[0]["col"], "une bande d'une autre couleur n'est pas perçue comme partie distincte")
# 6. bords : objet collé au bord gauche / haut / bas du plateau
for (px, py) in ((0, 0), (62 - 6, 4), (0, 55)):
    g = blank(); 
    for (x, y) in CG.cmask("plus", 2, 0):
        if 0 <= py + y < 64 and 0 <= px + x < 64: g[py + y][px + x] = 5
    es = ENT(g); check("bord (%d,%d) : objet perçu" % (px, py), len(es) == 1 and es[0]["n"] == len(CG.cmask("plus", 2, 0)))
# 7. transformations sans changement d'identité (effets visuels du générateur) : LIMITES documentées
g = blank(); draw(g, 8, 8, 5, "tee", 1, 0); a = ENT(g)[0]
g2 = blank(); draw(g2, 8, 8, 9, "tee", 1, 0); b = ENT(g2)[0]
check("recoloration : forme identique, couleur différente", a["shp"] == b["shp"] and a["col"] != b["col"])
g3 = blank(); draw(g3, 8, 8, 5, "tee", 1, 0)
for x in range(8, 16):
    for y in (8, 15): g3[y][x] = 7
for y in range(8, 16):
    for x in (8, 15): g3[y][x] = 7
c = ENT(g3); limit("cadre d'activation : l'objet et son cadre deviennent deux entités perçues (l'objet reste le même fonctionnellement)", (len(c), c[0]["w"], c[0]["h"]), "identité fonctionnelle non conservée par la forme")
g4 = blank(); es0 = ENT(g4); limit("disparition (effet « vanish ») : l'objet n'existe plus ; aucun lien d'identité avec la case vide", len(es0), "identité individuelle = clé de case (cx//4, cy//4)")
# 8. changement d'identité sans grande modification : formes distinctes distinguées au pixel près
hs = {}
for sh in SH:
    g = blank(); draw(g, 8, 8, 5, sh, 1, 0); hs.setdefault(ENT(g)[0]["shp"], []).append(sh)
check("formes de la banque distinguées par shp", all(len(v) == 1 for v in hs.values()), "collisions : " + str({k: v for k, v in hs.items() if len(v) > 1}))
# 9. fidélité réelle main/acteur sur des environnements de développement variés (instrument de v18 phase 1)
import diag_p
envs = ["%02d-%d" % (t, i) for t in (1, 2, 6, 8) for i in (0, 3)]
o = diag_p.audit(W18, envs); worst = min(o[(e, "shp")][0] / o[(e, "shp")][1] for e in envs)
check("générateur : fidélité de forme main/acteur = 1,00 sur %d environnements de développement" % len(envs), worst == 1.0, "min %.2f" % worst)
print("\nHYPOTHÈSES CODÉES EN DUR (world18.perceive) : fond = couleur la plus fréquente ; composantes 8-connexes de pixels non-fond ; rangées ≥ 62 ignorées (jauge 62-63) ;"
      " une entité = une composante ; couleur = majoritaire ; clé d'identité = case 4×4 du centre de la boîte englobante (identité individuelle seulement tant que l'objet ne bouge pas) ;"
      " invariants : échelle entière 2/3, rotation à 4 classes. Dépendances : la coupe à 62 est une correction locale liée à la géométrie du générateur (jauge), pas une segmentation fonctionnelle générale.")
print("limites documentées :", len(limits), "| échecs :", len(fails))
sys.exit(1 if fails else 0)
