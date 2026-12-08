"""Validation des instruments DEV-01 (avant préenregistrement) : dynamique du monde, détecteur d'événements, spontanés vs contrôlables, apprentissage de REACH, plafond P, base aléatoire."""
import random, numpy as np, collections
from dev_world import Grid
from dev_agent import Core, Reach, Done, detect
ok = True
def check(name, cond, info=""):
    global ok; ok &= bool(cond); print("%-70s %s %s" % (name, "OK" if cond else "ÉCHEC", info))
# 1 dynamique : saisie, portage, lâcher sur plot, portail
g = Grid("W2", 3); c = Core(g, random.Random(0), 10 ** 6); c.layout(); R = Reach(random.Random(0), optimal=True)
b = g.shape["block"]; pad = g.shape["pad"]; R.run(c, b); c.act(4); check("saisie d'un bloc", c.o["grip"])
R.run(c, pad); blk = [e for e in g.ents if e["id"] == c.o["gripid"]][0]; check("le bloc suit la main", (blk["x"], blk["y"]) == c.o["hand"]); c.act(4); check("lâcher sur un plot l'allume", any(e["lit"] for e in g.ents if e["kind"] == "pad"))
for _ in range(2):
    R.run(c, b); c.act(4)
    pads = [e for e in c.o["ents"] if e["shape"] == pad and not e["lit"]]
    if pads: R.run(c, pad); c.act(4)
check("deux plots allumés ouvrent le portail (W2)", g.goal("open"), "")
# 2 spontanés : taux
g = Grid("W1", 5); c = Core(g, random.Random(1), 10 ** 6); n_l = n_c = n_w = 0; N = 6000; c.layout(); rr = random.Random(2)
for i in range(N):
    if i % 80 == 0: c.layout()
    ev = c.act(rr.randrange(5))
    n_l += sum(1 for e in ev if e[0] == "lit" and e[1] == g.shape["lamp"]); n_c += sum(1 for e in ev if e[0] == "color" and e[1] == g.shape["ticker"])
check("lampe : taux ≈ 0,06 par pas", abs(n_l / N - 0.06) < 0.02, "%.3f" % (n_l / N)); check("horloge : changement tous les 5 pas (≈ 0,2)", abs(n_c / N - 0.2) < 0.03, "%.3f" % (n_c / N))
# 3 contrôlabilité sur exploration aléatoire (classification par le détecteur statistique)
from dev_run import classify
tp = fp = fn = tn = 0
for sd in range(1, 9):
    g = Grid("W1", sd); c = Core(g, random.Random(sd), 10 ** 6); rr = random.Random(sd + 50)
    for i in range(3000):
        if i % 80 == 0: c.layout()
        c.act(rr.randrange(5))
    k = classify(c, g); tp += k["tp"]; fp += k["fp"]; fn += k["fn"]; tn += k["tn"]
print("INFORMATIF (non bloquant) : classification contrôlable/spontané sous exploration aléatoire 3000 pas : rappel %.2f (rareté des événements contrôlables : la puissance de détection est limitée par l'exploration)  tp=%d fn=%d fp=%d tn=%d" % (tp / max(1, tp + fn), tp, fn, fp, tn)); check("faux contrôlables sur spontanés ≤ 0,2", fp / max(1, fp + tn) <= 0.2)
# 4 REACH apprenable
rng = random.Random(0); R = Reach(rng); g = Grid("W1", 2); c = Core(g, rng, 10 ** 7); win = collections.deque(maxlen=20)
for t in range(300):
    c.layout(); sh = rng.choice(sorted({e["shape"] for e in c.o["ents"]})); win.append(R.run(c, sh, eps=0.2, learn=True))
    if t >= 20 and np.mean(win) >= 0.85: break
check("REACH appris par essais (≥ 0,85 sur 20 situations)", np.mean(win) >= 0.85, "essais %d" % (t + 1))
# 5 plafond P et base aléatoire (mêmes sondes que l'expérience) : voir pilotes ; ici uniquement le plafond direct
from dev_run import probe
from dev_agent import Lib
from dev_run import Skill
lib = Lib(Reach(random.Random(0), optimal=True)); lib.reach.mastered = True; g1 = Grid("W1", 4)
sk = Skill("P2", [("R", 0), ("G",), ("R", 1), ("G",)], 2, "lit"); sk.verified = True; sk.classes[0].add(g1.shape["block"]); sk.classes[1].add(g1.shape["pad"]); lib.skills["P2"] = sk
check("plafond (compétence connue, domaines connus) : sonde lit ≥ 0,9", probe("P", lib, None, "W1", 4, 1, "lit") >= 0.9)
check("hasard : sonde lit ≤ 0,15", probe("A", Lib(Reach(random.Random(0))), None, "W1", 4, 1, "lit") <= 0.15)
print("TOUS LES TESTS :", "OK" if ok else "ÉCHEC")
