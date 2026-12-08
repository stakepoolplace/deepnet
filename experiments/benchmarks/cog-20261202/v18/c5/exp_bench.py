"""C5 : banc de raisonnement expérimental (scénarios déterministes à état construit, sans exploration). Chaque test : (monde, séquence imposée d'événements, vérification d'une propriété du module).
Les mondes proviennent de `world5` (généré par l'instrument) ; aucun test ne fournit à l'agent la bonne hypothèse : le module (R1) reçoit des événements, jamais T.
Usage : python3 exp_bench.py <sortie.json> <graines...>"""
import sys, os, json, random, collections
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "v17", "lang"))
import numpy as np
import lang as L, world5 as W, hyp5 as H, c5lib as C
def corr_stream(T, sd, n=150, nch=0, persist=True, rr_seed=0):
    """flux aléatoire dans un monde persistant ; si nch=0 : monde sans chimère (propriétés parfaitement corrélées)."""
    w = W.Chim(T, sd, nch=nch, persist=persist); env = W.Env(w); r = random.Random(rr_seed or sd); evs = [env.step(r.choice(w.render())["key"]) for _ in range(n)]; return w, env, evs
def nofam(M, T): return not any(f == frozenset({T}) for f in M.fams())
def best_action_dissoc(w, M):
    st = w.render(); cds = L.Dataset(H.cand_events(st), "L1"); D, _ = H.disagreement(M, cds); keys = [x["key"] for x in st]; mx = D.max()
    top = [keys[i] for i in range(len(keys)) if D[i] >= mx - 1e-12] if mx > 0 else []; return D, keys, top
def run(sd):
    T = ("col", "shpr", "ori")[sd % 3]; res = {"seed": sd, "T": T}
    # EXP-01 : plusieurs explications compatibles conservées (monde sans chimère : aucune expérience passée ne dissocie)
    w, env, evs = corr_stream(T, sd, 150, nch=0); M1 = H.mine(evs, "R1", sd); M0 = H.mine(evs, "R0", sd)
    fam1 = {f for f in M1.fams() if len(f) == 1}; fam0 = {f for f in M0.fams() if len(f) == 1}
    res["EXP01"] = {"R1_families": sorted(map(sorted, fam1)), "R0_families": sorted(map(sorted, fam0)), "R1_has_true": frozenset({T}) in fam1, "R0_has_true": frozenset({T}) in fam0, "R1_n_fam": len(fam1), "R0_n_fam": len(fam0)}
    # EXP-09 : ambiguïté impossible à lever : aucune action réalisable ne dissocie ; l'incertitude doit persister (désaccord sur un monde de test dissocié) et aucune action discriminante ne doit être annoncée
    te, gk, dte = C.test_set(T, sd); Y, _ = M1.predict_matrix(dte) if M1.items else (np.zeros((0, dte.N), bool), None)
    amb = float(np.mean(Y[:, gk].any(0) & ~Y[:, gk].all(0))) if M1.items else 0.0
    w.hand = 0; D, keys, top = best_action_dissoc(w, M1) if M1.items else (np.zeros(1), [], [])
    res["EXP09"] = {"ambig_on_test": amb, "max_D_feasible": float(D.max()) if len(D) else 0.0, "no_discriminating_action": bool(len(top) == 0 or D.max() <= 0), "any_dissoc_in_world": bool(any(w.dissoc(k) for k in keys))}
    # EXP-03/04/10 : monde à chimère ; état construit : main = acteur j, chimère visible ; le module doit désigner l'action qui dissocie
    w2, env2, evs2 = corr_stream(T, sd, 150, nch=1, rr_seed=sd + 77)
    # on retire les événements dissociants pour garantir que l'ambiguïté est présente avant l'intervention
    evs2c = [e for e in evs2 if not e["_dissoc"]]; M2 = H.mine(evs2c, "R1", sd)
    fam2 = {f for f in M2.fams() if len(f) == 1}
    res["EXP03"] = {"n_fam_before": len(fam2), "true_in_before": frozenset({T}) in fam2}
    ok3 = []; ok2 = []
    for j in range(w2.p):
        w2.reset(); w2.hand = j; D, keys, top = best_action_dissoc(w2, M2) if M2.items else (np.zeros(1), [], [])
        ok3.append(bool(top) and all(w2.dissoc(k) for k in top)); ok2.append(float(D[[i for i, k in enumerate(keys) if k in w2.actor_keys() or k in {x["key"] for x in w2.neutral}]].max()) if len(D) else 0.0)
    res["EXP03"]["top_all_dissociating"] = ok3; res["EXP02"] = {"max_D_nonin": ok2}     # EXP-02 : actions non informatives (acteurs, neutres) : D = 0
    # exécution de l'expérience désignée puis réinduction (EXP-04 : départage ; EXP-10 : révision après intervention)
    new = list(evs2c); life0 = max(e["life"] for e in evs2c) + 1; steps = 0; n_extra = 0
    for rep in range(6):
        w2.reset(); w2.hand = rep % w2.p; D, keys, top = best_action_dissoc(w2, M2) if M2.items else (np.zeros(1), [], [])
        if not top: break
        env2.w = w2; env2.life = life0 + rep; ev = env2.step(top[0]); new.append(ev); n_extra += 1; M2 = H.mine(new, "R1", sd + rep); fm = {f for f in M2.fams() if len(f) == 1}
        if fm == {frozenset({T})}: break
    fam3 = {f for f in M2.fams() if len(f) == 1}; Q = C.q_of(M2.predict(dte), dte, gk) if M2.items else float("nan")
    res["EXP04"] = {"n_exp": n_extra, "true_kept": frozenset({T}) in fam3, "n_fam_after": len(fam3), "wrong_eliminated": len({frozenset({r}) for r in ("col", "shpr", "ori", "shpn")} & fam2) - len({frozenset({r}) for r in ("col", "shpr", "ori", "shpn")} & fam3), "Q_after": Q}
    res["EXP10"] = {"Q_after": Q, "revised": bool(len(fam3) < len(fam2) or (frozenset({T}) in fam3))}
    # EXP-11 : toutes les hypothèses sont incorrectes : mécanisme non représentable (parité de la somme des couleurs, aucun littéral L1 ne l'exprime)
    w3 = W.Chim(T, sd, nch=1, persist=True); env3 = W.Env(w3); r = random.Random(sd + 5)
    def odd(a, g): return (a["col"] + g["col"]) % 2 == 0
    w3._match = lambda a, g, prop: odd(a, g); evs3 = [env3.step(r.choice(w3.render())["key"]) for _ in range(250)]; M3 = H.mine(evs3, "R1", sd); ad = H.adequacy(M3, evs3)
    pos = sum(1 for e in evs3 if H.L.Dataset([e], "L1").y[0]); res["EXP11"] = {"adequacy": ad, "flag_inadequate": bool(ad < .85 or ad != ad), "n_pos": int(pos)}
    return res
if __name__ == "__main__":
    from multiprocessing import Pool
    out = sys.argv[1]; seeds = [int(x) for x in sys.argv[2:]]
    with Pool(8) as p: rows = p.map(run, seeds)
    json.dump(rows, open(out, "w"), default=str)
    for r in rows: print(json.dumps(r, default=str))
