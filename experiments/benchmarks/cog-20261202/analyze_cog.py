"""v12 COG analysis (docs/ARC3_V12_PREREGISTRATION_2026-12-02.md; written before the validation runs). Validation split cogc-NN-6..8.
Clarifications fixed before measurement: A makes no responsiveness predictions, its baseline accuracy is 0.5 (chance); the binding threshold of H2 is 0.80.
H6 (COG-05 discriminating experiment) is not measured by this harness (declared). Missing run = 0 levels, 2000 actions."""
import json, os, random, collections, statistics
d = os.path.dirname(os.path.abspath(__file__)); R = {}
for l in open(d + "/val/results.jsonl"):
    if l.startswith("{"): r = json.loads(l); R[(r["game"], r["seed"], r["mode"])] = r
def per_level(r): a = r["actionsAtLevelUps"]; return [x - y for x, y in zip(a, [0] + a[:-1])]
def tasks(m): return sorted({int(g.split("-")[1]) for g, s, mm in R if mm == m})
def runs(m, ts=None): return [r for (g, s, mm), r in R.items() if mm == m and (ts is None or int(g.split("-")[1]) in ts)]
def solve(m, ts=None): v = runs(m, ts); return sum(r["levels"] >= r["winLevels"] for r in v) / max(1, len(v))
def acts_ge2(r): p = per_level(r)[1:]; return statistics.mean(p) if p else None
def boot(a, b, n=5000):
    ks = sorted(set(a) & set(b)); diff = [a[k] - b[k] for k in ks]; rnd = random.Random(0)
    bs = sorted(sum(rnd.choice(diff) for _ in diff) / len(diff) for _ in range(n)); return sum(diff) / len(diff), bs[int(.025 * n)], bs[int(.975 * n)]
ok = lambda c: "CONFIRMEE" if c else "REFUTEE"
print("runs par mode :", {m: len(runs(m)) for m in ("v9", "v12-b", "v12-c", "v12-d", "v12-d-noanti", "v12-d-nomdl")})
print("niveaux/partie :", {m: round(statistics.mean(r["levels"] for r in runs(m)), 2) for m in ("v9", "v12-b", "v12-c", "v12-d", "v12-d-noanti", "v12-d-nomdl") if runs(m)})
T1 = {1, 2, 15}
sa, sd = solve("v9", T1), solve("v12-d", T1)
print(f"H1 (COG-01/02/15) : {ok(sd >= sa + 0.20)} (taux de resolution A {sa:.2f} ; D {sd:.2f} ; seuil A+0,20)")
pb = runs("v12-b", {4}); pn = sum(r.get("conceptPredictions", 0) for r in pb); po = sum(r.get("conceptPredictionsOk", 0) for r in pb)
print(f"H2 (COG-04) : {ok(pn > 0 and po / max(1, pn) >= 0.80)} (precision de B {po}/{pn} = {po / max(1, pn):.2f} ; reference A = 0,5 par declaration)")
def mean_by_env(m): out = {}; 
for m in ("v9", "v12-d"): pass
def env_acts(m):
    out = collections.defaultdict(list)
    for (g, s, mm), r in R.items():
        if mm == m and acts_ge2(r) is not None: out[(g, s)] = acts_ge2(r)
    return out
a, dd = env_acts("v9"), env_acts("v12-d"); ks = set(a) & set(dd)
if ks: mean_diff, lo, hi = boot(dd, a); ma, md = statistics.mean(a[k] for k in ks), statistics.mean(dd[k] for k in ks)
else: ma = md = lo = hi = 0
print(f"H3 (COG-12 et niveaux >= 2) : {ok(ks and md <= 0.7 * ma)} (actions/niveau>=2 : A {ma:.1f} ; D {md:.1f} ; seuil 0,7 x A = {0.7 * ma:.1f} ; IC95 D-A [{lo:.1f} ; {hi:.1f}])")
print("H4 (transfert entre environnements) : voir transfer_analysis (script de chaines)")
T5 = {13, 16}; v = runs("v12-d", T5); pn5 = sum(r.get("conceptPredictions", 0) for r in v); po5 = sum(r.get("conceptPredictionsOk", 0) for r in v)
aa = statistics.mean(r["actionsUsed"] for r in runs("v9", T5)); da = statistics.mean(r["actionsUsed"] for r in v)
print(f"H5 (COG-13/16) : {ok(pn5 > 0 and 1 - po5 / pn5 <= 0.10 and da <= 1.2 * aa)} (taux d'erreur des prédictions {1 - po5 / max(1, pn5):.2f} ; actions D {da:.0f} contre A {aa:.0f})")
print("H6 : non mesure par ce harnais (declare)")
na = env_acts("v12-d-noanti"); k2 = set(na) & set(dd) & set(a)
if k2: gain = statistics.mean(a[k] - dd[k] for k in k2); gain_na = statistics.mean(a[k] - na[k] for k in k2)
else: gain = gain_na = 0
print(f"H7 (ablation sans variables) : {ok(gain > 0 and gain_na <= 0.5 * gain)} (gain d'actions D {gain:.1f} ; sans anti-unification {gain_na:.1f})")
print("H8 (non-regression ARC) : voir run ARC de non-regression")
print("\npar tâche (niveaux moyens et actions moyennes par partie) A / B / C / D :")
for t in range(1, 17):
    print(f"  COG-{t:02d}", " | ".join(f"{statistics.mean(r['levels'] for r in runs(m, {t})):.1f}/{statistics.mean(r['actionsUsed'] for r in runs(m, {t})):.0f}" for m in ("v9", "v12-b", "v12-c", "v12-d") if runs(m, {t})))
tot = {m: (sum(r.get("conceptPredictionsOk", 0) for r in runs(m)), sum(r.get("conceptPredictions", 0) for r in runs(m)), sum(r.get("conceptGuided", 0) for r in runs(m))) for m in ("v12-b", "v12-c", "v12-d", "v12-d-noanti", "v12-d-nomdl") if runs(m)}
print("predictions justes / totales / actions guidees :", tot)
