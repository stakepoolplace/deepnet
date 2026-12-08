"""v16 main analysis (docs/ARC3_V16_PREREGISTRATION_2026-12-02.md; written before the main runs). Unit = pair (environment, seed). Censored cost = actions / levels of the env."""
import json, os, collections, statistics, random, itertools
d = os.path.dirname(os.path.abspath(__file__)); R = collections.defaultdict(dict)
for l in open(d + "/results.jsonl"):
    if l.startswith("{"): r = json.loads(l); R[r["label"]][(r["game"], r["seed"])] = r
LB = ("A", "X000", "X100", "X010", "X001", "X110", "X101", "X011", "X111", "XO", "BAN", "W000", "W100", "W111")
K = sorted(set.intersection(*[set(R[l]) for l in LB])); N = len(K); cost = lambda r: r["actionsUsed"] / r["winLevels"]; frac = lambda r: r["levels"] / r["winLevels"]
C = {l: [cost(R[l][k]) for k in K] for l in LB}; F = {l: [frac(R[l][k]) for k in K] for l in LB}
def boot(f, n=4000, seed=0):
    rnd = random.Random(seed); idx = list(range(N)); est = f(idx); bs = sorted(f([rnd.choice(idx) for _ in idx]) for _ in range(n)); return est, bs[int(.025 * n)], bs[int(.975 * n)]
mc = lambda l, ix: sum(C[l][i] for i in ix) / len(ix); mf = lambda l, ix: sum(F[l][i] for i in ix) / len(ix); allix = list(range(N)); ok = lambda b: "CONFIRMEE" if b else "REFUTEE"
print("paires", N); print("cout censure par niveau :", {l: round(mc(l, allix), 1) for l in LB})
print("taux de resolution :", {l: round(mf(l, allix), 3) for l in LB}, "\nparties non terminees :", {l: sum(R[l][k]["levels"] < R[l][k]["winLevels"] for k in K) for l in LB})
cells = {"%d%d%d" % t: "X%d%d%d" % t for t in itertools.product((0, 1), repeat=3)}
def eff(S):  # Walsh contrast: S subset of {0:R,1:F,2:M}; positive = the factor(s) lower the cost
    def f(ix):
        tot = 0
        for t in itertools.product((0, 1), repeat=3):
            sgn = 1
            for j in S: sgn *= (1 if t[j] == 0 else -1)
            tot += sgn * mc("X%d%d%d" % t, ix)
        return tot / 4
    return f
names = "RFM"
for j, h in enumerate(("H1", "H2", "H3")):
    e, lo, hi = boot(eff([j])); off = lambda ix, j=j: sum(mc("X%d%d%d" % t, ix) for t in itertools.product((0, 1), repeat=3) if t[j] == 0) / 4
    rel = e / off(allix); print(f"{h} : effet principal de {names[j]} = {e:.1f} [{lo:.1f} ; {hi:.1f}], relatif {rel:.2f} -> {ok(rel >= .25 and lo > 0)}")
for S in ([0, 1], [0, 2], [1, 2], [0, 1, 2]):
    e, lo, hi = boot(eff(S)); print(f"H11 interaction {'x'.join(names[j] for j in S)} : {e:.1f} [{lo:.1f} ; {hi:.1f}]")
e, lo, hi = boot(lambda ix: mc("X111", ix) - mc("BAN", ix)); print(f"H4 : X111 contre BAN : {mc('X111', allix):.1f} vs {mc('BAN', allix):.1f} diff {e:.1f} [{lo:.1f} ; {hi:.1f}] -> {ok(mc('X111', allix) <= .85 * mc('BAN', allix) and hi < 0)}")
print(f"H5 : resolution X111 {mf('X111', allix):.3f} (A {mf('A', allix):.3f}) -> {ok(mf('X111', allix) >= .99 and mf('X111', allix) >= mf('A', allix) - .01)}")
e, lo, hi = boot(lambda ix: mc("X111", ix) - mc("A", ix)); print(f"H6 : X111 contre A : {mc('X111', allix):.1f} vs {mc('A', allix):.1f} diff {e:.1f} [{lo:.1f} ; {hi:.1f}] -> {ok(mc('X111', allix) <= .9 * mc('A', allix) and hi < 0)}")
def ratio(l, num, den):
    def f(ix): n = sum(R[l][K[i]]["v16"][num] for i in ix); m = sum(R[l][K[i]]["v16"][den] for i in ix); return n / m if m else float("nan")
    return f
fr = boot(ratio("X111", "falseBindingsRevised", "falseBindingsFailed")); tp = boot(ratio("X111", "trueBindingsPreserved", "trueBindingsWithFailure")); tpb = boot(ratio("BAN", "trueBindingsPreserved", "trueBindingsWithFailure"))
print(f"H7 : fausses revisees X111 {fr[0]:.2f} [{fr[1]:.2f};{fr[2]:.2f}] ; vraies preservees X111 {tp[0]:.2f} [{tp[1]:.2f};{tp[2]:.2f}] contre BAN {tpb[0]:.2f} -> {ok(fr[0] >= .8 and tp[0] >= .5 and tp[0] >= tpb[0] + .2)}")
def brier(l):
    out = {}
    for k in K:
        lg = [e for e in R[l][k]["v16"]["log"] if e[2] in (0, 1)]
        if lg: out[k] = statistics.mean((e[1] / 100 - e[2]) ** 2 for e in lg)
    return out
b1, b0 = brier("X111"), brier("X000"); common = [k for k in K if k in b1 and k in b0]
if common:
    rnd = random.Random(0); diffs = [b1[k] - b0[k] for k in common]; bs = sorted(statistics.mean(rnd.choice(diffs) for _ in diffs) for _ in range(4000)); ao = sum(R["X111"][k]["v16"]["attrOk"] for k in K); at = sum(R["X111"][k]["v16"]["attrTotal"] for k in K)
    print(f"H8 : Brier X111 {statistics.mean(b1[k] for k in common):.3f} contre X000 {statistics.mean(b0[k] for k in common):.3f} diff {statistics.mean(diffs):.3f} [{bs[100]:.3f} ; {bs[3900]:.3f}] (n={len(common)}) ; attribution exacte {ao}/{at} = {ao / max(1, at):.3f} -> {ok(bs[3900] < 0 and statistics.mean(diffs) <= -.05 and ao / max(1, at) >= .8)}")
e, lo, hi = boot(lambda ix: mc("W111", ix) - mc("W000", ix)); fw = boot(ratio("W111", "falseBindingsRevised", "falseBindingsFailed")); print(f"H9 : W111 {mc('W111', allix):.1f} contre W000 {mc('W000', allix):.1f} diff {e:.1f} [{lo:.1f} ; {hi:.1f}] ; fausses revisees W111 {fw[0]:.2f} -> {ok(mc('W111', allix) <= .7 * mc('W000', allix) and hi < 0 and fw[0] >= .8)}")
print(f"V7 controle positif XO : resolution {mf('XO', allix):.3f} (attendu 1,00)")
print("\ncompteurs (somme par condition) :")
for l in LB[1:]:
    v = [R[l][k].get("v16") for k in K]; ps = [R[l][k]["planStats"] for k in K]
    if v[0]: print(f"  {l}: plans {sum(x['plans'] for x in v)} exec {sum(x['exec'] for x in v)} uninf {sum(x['uninformative'] for x in v)} vrais {sum(x['truePlans'] for x in v)} faux {sum(x['falsePlans'] for x in v)} non-pertinents {sum(x['irrelevantPlans'] for x in v)} repetes-apres-echec {sum(x['repeatAfterFail'] for x in v)} (justifies {sum(x['repeatJustified'] for x in v)}) discriminants {sum(x['discriminating'] for x in v)} blame lien/relation/ambigu {sum(x['blameBinding'] for x in v)}/{sum(x['blameRelation'] for x in v)}/{sum(x['blameAmbiguous'] for x in v)} | ouverts(oracle) {sum(p['opened'] for p in ps)}/{sum(p['exec'] for p in ps)} vies perdues {sum(p['livesLost'] for p in ps)} clics en vies perdues {sum(p['clicksInLostLives'] for p in ps)}/{sum(R[l][k]['actionsUsed'] for k in K)}")
    else: p = [x for x in ps]; print(f"  {l}: plans {sum(x['plans'] for x in ps)} ouverts {sum(x['opened'] for x in ps)}/{sum(x['exec'] for x in ps)} vies perdues {sum(x['livesLost'] for x in ps)}")
print("calcul (cpu s/partie) :", {l: round(statistics.mean(R[l][k].get("cpuSeconds", 0) for k in K), 1) for l in LB})
def conf_traj(l):
    t = {0: [[], []], 1: [[], []]}
    for k in K:
        for e in R[l][k]["v16"]["log"]:
            if e[2] in (0, 1): t[e[2]][0 if e[0] < 20 else 1].append(e[1])
    return {("vraies" if tr else "fausses"): (round(statistics.mean(v[0]), 1) if v[0] else None, round(statistics.mean(v[1]), 1) if v[1] else None) for tr, v in t.items()}
print("evolution de la confiance (debut <20 plans, fin) :", {l: conf_traj(l) for l in ("X000", "X111", "W000", "W111")})
print("\ncout censure par graine :", {s: {l: round(statistics.mean(C[l][i] for i in range(N) if K[i][1] == s), 1) for l in ("A", "X000", "X111", "BAN")} for s in range(1, 6)})
T = collections.defaultdict(lambda: collections.defaultdict(list))
for l in ("A", "X000", "X111", "BAN"):
    for i, k in enumerate(K): T[k[0].split("-")[1]][l].append(C[l][i])
print("cout censure par tache :"); [print(" ", t, {l: round(statistics.mean(v), 1) for l, v in T[t].items()}) for t in sorted(T)]
