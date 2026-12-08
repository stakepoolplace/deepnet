"""v13 oracle-injection analysis (docs/ARC3_V13_PREREGISTRATION_2026-12-02.md; written before the runs). Actions per level = mean actions of the levels solved; missing levels
are not counted (reported separately). Pairs are (env, seed)."""
import json, os, collections, statistics, random
d = os.path.dirname(os.path.abspath(__file__)); R = collections.defaultdict(dict)
for l in open(d + "/results.jsonl"):
    if l.startswith("{"): r = json.loads(l); R[r["label"]][(r["game"], r["seed"])] = r
def per_level(r): a = r["actionsAtLevelUps"]; return [x - y for x, y in zip(a, [0] + a[:-1])]
def apl(r): p = per_level(r); return statistics.mean(p) if p else None
def boot(a, b, n=5000):
    ks = sorted(k for k in a if k in b and a[k] is not None and b[k] is not None); diff = [a[k] - b[k] for k in ks]; rnd = random.Random(0)
    bs = sorted(sum(rnd.choice(diff) for _ in diff) / len(diff) for _ in range(n)); return sum(diff) / len(diff), bs[int(.025 * n)], bs[int(.975 * n)], len(ks)
ok = lambda c: "CONFIRMEE" if c else "REFUTEE"
M = {l: {k: apl(r) for k, r in R[l].items()} for l in R}
mean = lambda l: statistics.mean(v for v in M[l].values() if v is not None) if M.get(l) else float("nan")
print("parties :", {l: len(R[l]) for l in ("A", "D", "Do", "X", "Xo")}); print("actions/niveau :", {l: round(mean(l), 1) for l in ("A", "D", "Do", "X", "Xo") if l in M})
print("niveaux/partie :", {l: round(statistics.mean(r["levels"] for r in R[l].values()), 2) for l in R})
a = mean("A")
for h, l, thr, txt in (("H-a", "Do", 0.85, "D-oracle <= 0,85 x A"), ("H-b", "Xo", 0.75, "X-oracle <= 0,75 x A"), ("H-c", "X", 0.90, "X <= 0,90 x A")):
    if l in M:
        m, lo, hi, n = boot(M[l], M["A"]); print(f"{h}: {ok(mean(l) <= thr * a and hi < 0)} ({txt} : {mean(l):.1f} contre A {a:.1f} ; seuil {thr * a:.1f} ; IC95 {l}-A [{lo:.1f} ; {hi:.1f}], n={n})")
xo = list(R.get("Xo", {}).values()); pn = sum(r.get("conceptPredictions", 0) for r in xo); po = sum(r.get("conceptPredictionsOk", 0) for r in xo)
print(f"H-d (oracle exact) : {ok(pn > 0 and po / pn >= 0.95)} (precision de X-oracle {po}/{pn} = {po / max(1, pn):.2f}) ; plans X-oracle {sum(r.get('conceptPlans', 0) for r in xo)} ; X {sum(r.get('conceptPlans', 0) for r in R.get('X', {}).values())}")
print("INVALIDE si H-d refutee ou si aucun plan declenche." if not (pn > 0 and po / pn >= 0.95) else "valide")
la = statistics.mean(r["levels"] for r in R["A"].values()); lx = statistics.mean(r["levels"] for r in R["X"].values()) if R.get("X") else 0
print(f"H-e : {ok(lx >= 0.95 * la)} (niveaux X {lx:.2f} ; 0,95 x A {0.95 * la:.2f})")
