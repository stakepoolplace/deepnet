"""V20 : faisabilité de la représentation (longueurs de séquences) — mesure sur DevGrid, sans entraînement. Deux niveaux : macro (action de compétence + événements) et primitif (action + jetons relatifs par entité)."""
import sys, random; sys.path.insert(0, '../v19')
import numpy as np
from dev_world import Grid
from dev_agent import Core, Reach, detect
rng = random.Random(0); L_macro = []; L_prim = []; L_prim_change = []
for seed in range(1, 41):
    g = Grid("W1", seed); core = Core(g, rng, 10 ** 9); core.layout(); R = Reach(rng, optimal=True)
    # tentative experte : REACH(bloc) G REACH(plot) G  (niveau macro : 4 actions ; chaque action → 1 jeton action + 1..3 jetons événements)
    n_macro = 0; n_prim = 0; n_chg = 0
    for act in (("R", g.shape["block"]), ("G",), ("R", g.shape["pad"]), ("G",)):
        s0 = core.steps
        if act[0] == "R": R.run(core, act[1])
        else: core.act(4)
        ev = [e for (st, es) in core.log[s0:] for e in es]; n_macro += 1 + min(3, len(set(ev)))
        k = core.steps - s0; n_prim += k * (1 + 3 * len(core.o["ents"]) + 1)      # action + (forme, sgn dx, sgn dy) par entité + saisie
        n_chg += k * (1 + 2)                                                       # action + jetons de changement (≈ 2 en moyenne)
    L_macro.append(n_macro); L_prim.append(n_prim); L_prim_change.append(n_chg)
print("tentative experte (4 macro-actions) : jetons niveau macro %.0f ; niveau primitif complet %.0f ; primitif avec jetons de changement seulement %.0f" % (np.mean(L_macro), np.mean(L_prim), np.mean(L_prim_change)))
print("contexte de 3 démonstrations + requête (4 tentatives) : macro ≈ %.0f jetons ; primitif complet ≈ %.0f ; primitif-changements ≈ %.0f" % (4 * np.mean(L_macro), 4 * np.mean(L_prim), 4 * np.mean(L_prim_change)))
print("vocabulaire : actions 5 + formes anonymisées par séquence (pool 60) + événements (≈ 8 types) + positions relatives signées (3) + drapeaux : ≈ 100 jetons")
