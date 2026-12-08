"""v14 analysis (docs/ARC3_V14_PREREGISTRATION_2026-12-02.md; written before the main runs). Primary metric = censored cost per level = actions used / levels of the env (an unsolved
level costs the remaining budget). Secondary: actions per solved level (v13 metric), levels solved fraction. Pairs are (env, seed)."""
import json, os, collections, statistics, random
d = os.path.dirname(os.path.abspath(__file__)); R = collections.defaultdict(dict)
for l in open(d + "/results.jsonl"):
    if l.startswith("{"): r = json.loads(l); R[r["label"]][(r["game"], r["seed"])] = r
LB = ("A", "D", "Do", "X", "Xo")
cost = lambda r: r["actionsUsed"] / r["winLevels"]
def per_level(r): a = r["actionsAtLevelUps"]; return [x - y for x, y in zip(a, [0] + a[:-1])]
solved_apl = lambda r: statistics.mean(per_level(r)) if r["actionsAtLevelUps"] else None
frac = lambda r: r["levels"] / r["winLevels"]
def boot(a, b, n=5000):
    ks = sorted(k for k in a if k in b and a[k] is not None and b[k] is not None); diff = [a[k] - b[k] for k in ks]; rnd = random.Random(0)
    bs = sorted(sum(rnd.choice(diff) for _ in diff) / len(diff) for _ in range(n)); return sum(diff) / len(diff), bs[int(.025 * n)], bs[int(.975 * n)], len(ks)
M = {l: {k: cost(r) for k, r in R[l].items()} for l in R}; mean = lambda l: statistics.mean(M[l].values())
ok = lambda c: "CONFIRMEE" if c else "REFUTEE"
print("parties :", {l: len(R[l]) for l in LB})
print("cout censure par niveau :", {l: round(mean(l), 1) for l in LB if l in M})
print("actions par niveau resolu (v13) :", {l: round(statistics.mean(v for v in (solved_apl(r) for r in R[l].values()) if v is not None), 1) for l in LB if l in R})
print("niveaux resolus (fraction) :", {l: round(statistics.mean(frac(r) for r in R[l].values()), 3) for l in LB if l in R}, " parties non terminees :", {l: sum(r["levels"] < r["winLevels"] for r in R[l].values()) for l in LB if l in R})
a = mean("A")
for h, l, thr, txt in (("H-a", "Do", 0.85, "D-oracle <= 0,85 x A"), ("H-b", "Xo", 0.75, "X-oracle <= 0,75 x A"), ("H-c", "X", 0.90, "X <= 0,90 x A")):
    if l in M:
        m, lo, hi, n = boot(M[l], M["A"]); print(f"{h}: {ok(mean(l) <= thr * a and hi < 0)} ({txt} : {mean(l):.1f} contre A {a:.1f} ; seuil {thr * a:.1f} ; IC95 {l}-A [{lo:.1f} ; {hi:.1f}], n={n})")
la = statistics.mean(r["levels"] for r in R["A"].values()); lx = statistics.mean(r["levels"] for r in R["X"].values()); print(f"H-e : {ok(lx >= 0.95 * la)} (niveaux X {lx:.2f} ; A {la:.2f})")
ors = [r["oracle"] for l in ("Do", "Xo") for r in R[l].values() if "oracle" in r]; S = lambda k: sum(o[k] for o in ors)
n = S("pos") + S("neg") + S("actorPred"); okk = S("posOk") + S("negOk") + S("actorOk"); cov = S("coveredModule") / max(1, S("coveredModule") + S("groundMiss")); plans = sum(r.get("conceptPlans", 0) for r in R["Xo"].values())
print(f"H-d : {ok(n > 0 and okk / n >= 0.95 and cov >= 0.95 and plans > 0)} (exactitude en partie {okk}/{n} = {okk / max(1, n):.4f} ; couverture ancree {cov:.4f} ; plans X-oracle {plans})")
print("\nchaine concept -> decision (somme par condition ; moyenne par partie entre parentheses)")
for l in ("Do", "Xo"):
    rs = [r["oracle"] for r in R[l].values() if "oracle" in r]; print(" ", l, {k: (sum(o[k] for o in rs), round(sum(o[k] for o in rs) / len(rs), 1)) for k in ("activated", "pos", "neg", "plans", "planExec", "planOk", "planBroken", "planLevelsSolved", "planWasted", "groundMiss", "abstainOther")})
for l in ("D", "X"): print(" ", l, "conceptPlans", sum(r.get("conceptPlans", 0) for r in R[l].values()), "conceptGuided", sum(r.get("conceptGuided", 0) for r in R[l].values()), "predictions", sum(r.get("conceptPredictions", 0) for r in R[l].values()), "ok", sum(r.get("conceptPredictionsOk", 0) for r in R[l].values()))
print("cout de calcul (cpu s/partie, secondes/partie) :", {l: (round(statistics.mean(r.get("cpuSeconds", 0) for r in R[l].values()), 1), round(statistics.mean(r.get("seconds", 0) for r in R[l].values()), 1)) for l in LB if l in R})
fam = collections.defaultdict(lambda: collections.defaultdict(list))
for l in LB:
    for (g, s), r in R[l].items(): fam[g.split("-")[1]][l].append(cost(r))
print("\ncout censure par tache :"); [print(" ", t, {l: round(statistics.mean(v), 1) for l, v in fam[t].items()}) for t in sorted(fam)]
