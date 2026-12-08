"""DIAGNOSTIC POST-HOC (non préenregistré) : l'espace de L1 contient-il une règle à 2 littéraux [Y à l'emplacement de la main, égalité d'attribut] de bonne précision ?
Sépare représentabilité (D1) et défaut de recherche. Énumération exhaustive sur les données d'entraînement, mesure sur le test indépendant."""
import sys, itertools, numpy as np
sys.dont_write_bytecode = True
import world, lang, exp1
out = []
for e in sys.argv[1:]:
    tr, te = exp1.get_data(e, 101, 900); dtr = lang.Dataset(tr, "L1"); dtr.build(); dte = lang.Dataset(te, "L1"); dte.build()
    gk = world.gate_keys("cogd-" + e); s = np.array([ev["click"] in gk and dte.xvalid[i] for i, ev in enumerate(te)])
    by = {l["name"]: l for l in dtr.lits}; best = (0, None)
    hy = [n for n in by if n[0] == "cY" and n[1] == "y" and n[2] >= 50]
    for hn in hy:
        for a in lang.A1:
            n2 = ("eq", a, a)
            if n2 not in by: continue
            m = lang.Model(dtr, [[lang.Hyp([by[hn], by[n2]], 0, {True: 0.9, False: 0.02}, np.zeros(dtr.N, bool))]], 0)
            tn = {l["name"]: l for l in dte.lits}
            if hn not in tn or n2 not in tn: continue
            b = lang.body_true(dte, [tn[hn], tn[n2]]); p = np.where(b, .9, .02)
            if s.sum() and dte.y[s].sum() and (~dte.y[s]).sum():
                q = lang.balanced_acc(p[s], dte.y[s])[0]
                if q > best[0]: best = (q, (hn, a))
    print(e, "meilleure règle [main, égalité]  Q = %.2f" % best[0], best[1], "tranche", int(s.sum()), int(dte.y[s].sum()), flush=True)
