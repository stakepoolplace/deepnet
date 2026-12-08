"""v15 analysis (docs/ARC3_V15_PREREGISTRATION_2026-12-02.md; written before the main runs). Coût censuré = actions utilisées / niveaux de l'environnement. Unité = paire (environnement, graine)."""
import json, os, collections, statistics, random
d = os.path.dirname(os.path.abspath(__file__)); R = collections.defaultdict(dict)
for l in open(d + "/results.jsonl"):
    if l.startswith("{"): r = json.loads(l); R[r["label"]][(r["game"], r["seed"])] = r
LB = ("A", "X00", "X01", "X10", "X11", "Xw1"); cost = lambda r: r["actionsUsed"] / r["winLevels"]
K = sorted(set.intersection(*[set(R[l]) for l in LB])); C = {l: [cost(R[l][k]) for k in K] for l in LB}
def boot(f, n=5000):
    rnd = random.Random(0); idx = range(len(K)); est = f(list(idx)); bs = sorted(f([rnd.choice(idx) for _ in idx]) for _ in range(n)); return est, bs[int(.025 * n)], bs[int(.975 * n)]
mean = lambda l, ix: sum(C[l][i] for i in ix) / len(ix)
c = lambda l: (lambda ix: mean(l, ix))
mP = lambda ix: .5 * ((mean("X00", ix) - mean("X10", ix)) + (mean("X01", ix) - mean("X11", ix)))
mC = lambda ix: .5 * ((mean("X00", ix) - mean("X01", ix)) + (mean("X10", ix) - mean("X11", ix)))
I = lambda ix: (mean("X00", ix) - mean("X10", ix)) - (mean("X01", ix) - mean("X11", ix))
allix = list(range(len(K))); print("paires", len(K))
print("cout censure par niveau :", {l: round(mean(l, allix), 1) for l in LB})
print("taux de resolution (niveaux resolus / niveaux) :", {l: round(statistics.mean(R[l][k]["levels"] / R[l][k]["winLevels"] for k in K), 3) for l in LB}, "| parties non terminees :", {l: sum(R[l][k]["levels"] < R[l][k]["winLevels"] for k in K) for l in LB})
print("actions par niveau resolu (v13) :", {l: (round(statistics.mean(statistics.mean(b - a for a, b in zip([0] + R[l][k]["actionsAtLevelUps"], R[l][k]["actionsAtLevelUps"])) for k in K if R[l][k]["actionsAtLevelUps"]), 1) if any(R[l][k]["actionsAtLevelUps"] for k in K) else None) for l in LB})
ok = lambda b: "CONFIRMEE" if b else "REFUTEE"
e, lo, hi = boot(mP); rel = e / (.5 * (mean("X00", allix) + mean("X01", allix))); print(f"H-P : {ok(rel >= .25 and lo > 0)} (effet principal de P {e:.1f} [{lo:.1f} ; {hi:.1f}], relatif {rel:.2f} ; seuil 0,25)"); eP = e
e, lo, hi = boot(mC); rel = e / (.5 * (mean("X00", allix) + mean("X10", allix))); print(f"H-C : {ok(rel >= .25 and lo > 0)} (effet principal de C {e:.1f} [{lo:.1f} ; {hi:.1f}], relatif {rel:.2f} ; seuil 0,25)"); eC = e
e, lo, hi = boot(I); print(f"H-I : {ok(lo > 0 or hi < 0)} (interaction I = {e:.1f} [{lo:.1f} ; {hi:.1f}] ; I>0 : P compte plus sous contexte pauvre)")
e, lo, hi = boot(lambda ix: abs(mP(ix)) - abs(mC(ix))); print(f"H-principal : {'P' if lo > 0 else 'C' if hi < 0 else 'non determine'} (|mP|-|mC| = {e:.1f} [{lo:.1f} ; {hi:.1f}])")
e, lo, hi = boot(lambda ix: mean("X00", ix) - 1.5 * mean("A", ix)); print(f"H-X00 : {ok(lo > 0)} (c00 {mean('X00', allix):.1f} contre 1,5 x A = {1.5 * mean('A', allix):.1f} ; difference {e:.1f} [{lo:.1f} ; {hi:.1f}])")
print(f"H-X11 : {ok(mean('X11', allix) <= .2 * mean('A', allix))} (c11 {mean('X11', allix):.1f} ; 0,2 x A = {.2 * mean('A', allix):.1f})")
print(f"H-S : {ok(statistics.mean(R['X11'][k]['levels'] / R['X11'][k]['winLevels'] for k in K) >= .99)}")
print("\nIC95 des differences a A (cout) :", {l: tuple(round(v, 1) for v in boot(lambda ix, l=l: mean(l, ix) - mean("A", ix))) for l in LB[1:]})
print("\nplans (somme ; par partie) :")
for l in LB[1:]:
    ps = [R[l][k]["planStats"] for k in K]; S = lambda f: sum(p[f] for p in ps); ex = S("exec")
    print(f"  {l}: plans {S('plans')} suivis {S('tracked')} executes {ex} ouverts {S('opened')} (reussite {S('opened') / max(1, ex):.3f}) penalises {S('penalty')} interrompus {S('broken')} repetes {S('repeatOfAttempted')} apres echec {S('repeatAfterFail')} | vies perdues {S('livesLost')} (avec plan penalise {S('livesLostWithPenaltyPlan')}) clics dans vies perdues {S('clicksInLostLives')} / actions {sum(R[l][k]['actionsUsed'] for k in K)} | confMonte {S('confUp')} confBaisse {S('confDown')} schemaAbandonne {S('schemaDroppedAfter')}")
print("\nsuiveur d'etat (exactitude en partie) :", {l: round(sum(R[l][k]['oracle']['posOk'] + R[l][k]['oracle']['negOk'] + R[l][k]['oracle']['actorOk'] for k in K) / max(1, sum(R[l][k]['oracle']['pos'] + R[l][k]['oracle']['neg'] + R[l][k]['oracle']['actorPred'] for k in K)), 4) for l in LB[1:]})
print("calcul (cpu s / partie) :", {l: round(statistics.mean(R[l][k].get("cpuSeconds", 0) for k in K), 1) for l in LB})
print("\ncout censure par tache :"); T = collections.defaultdict(lambda: collections.defaultdict(list))
for l in LB:
    for k in K: T[k[0].split("-")[1]][l].append(cost(R[l][k]))
[print(" ", t, {l: round(statistics.mean(v), 1) for l, v in T[t].items()}) for t in sorted(T)]
print("\ncout censure par graine :", {s: {l: round(statistics.mean(cost(R[l][k]) for k in K if k[1] == s), 1) for l in LB} for s in range(1, 6)})
