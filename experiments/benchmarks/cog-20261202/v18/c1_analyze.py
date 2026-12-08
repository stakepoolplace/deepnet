"""Analyse préenregistrée de C1 (H-P, H-S, H-L, H-R). Unité = environnement ; IC95 % bootstrap 10 000."""
import json, numpy as np
rng = np.random.default_rng(18)
rows = [json.loads(l) for l in open("results-c1.jsonl")]; err = [r for r in rows if "error" in r]; rows = [r for r in rows if "error" not in r]
def ok(r, *c): return all(r[x]["Q"] == r[x]["Q"] for x in c)
def ci(x, B=10000):
    x = np.array(x, float)
    if len(x) == 0: return float("nan"), float("nan"), float("nan")
    m = [rng.choice(x, len(x)).mean() for _ in range(B)]; return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
ev = [r for r in rows if ok(r, "A", "B", "C", "D")]
print("erreurs :", [(r["env"], r["error"]) for r in err]); print("environnements évaluables : %d / %d (arrêt si < 12)" % (len(ev), len(rows)))
def line(name, grp, a, b, thr, inside=True):
    d = [r[b]["Q"] - r[a]["Q"] for r in grp]; m, lo, hi = ci(d)
    verdict = ("CONFIRMEE" if m >= thr and lo > 0 else "REFUTEE") if inside else ("CONFIRMEE" if abs(m) <= 0.03 else "REFUTEE")
    print("  %-34s n=%2d  %s−%s = %+.3f [%+.3f ; %+.3f]  -> %s" % (name, len(grp), b, a, m, lo, hi, verdict))
clip = [r for r in ev if r["clip"] > 0]; noclip = [r for r in ev if r["clip"] == 0]
nonconst = [r for r in ev if len(set(r["succ_levels"])) > 1]; const = [r for r in ev if len(set(r["succ_levels"])) <= 1]
sc = [r for r in ev if any(s != 0 for s in r["succ_levels"])]; s0 = [r for r in ev if all(s == 0 for s in r["succ_levels"])]
print("\nH-P (perception)"); line("avec objets de main clippés", clip, "A", "B", .10); line("sans clipping (|Δ|≤0,03)", noclip, "A", "B", 0, False)
print("H-S (régime latent)"); line("succ non constant", nonconst, "B", "C", .10); line("succ constant (|Δ|≤0,03)", const, "B", "C", 0, False)
print("H-L (correspondance de valeurs)"); line("régime succ≠0", sc, "C", "D", .10); line("succ=0 partout (|Δ|≤0,03)", s0, "C", "D", 0, False)
f = np.mean([r["D"]["Q"] >= .90 for r in ev]); print("H-R : Q(D) ≥ 0,90 dans %.0f %% des environnements (seuil 70 %%) -> %s" % (100 * f, "CONFIRMEE" if f >= .7 else "REFUTEE"))
print("\nQ moyens (tous évaluables) :", {c: round(float(np.mean([r[c]["Q"] for r in ev])), 3) for c in "ABCD"}, "| E = 1,00 (contrôle positif)")
print("\npar environnement : famille, étiquette, succ/niveau, clip, tranche(pos), Q A/B/C/D, TPR/TNR(D), couverture(D), événements triviaux")
for r in sorted(rows, key=lambda r: r["env"]):
    q = lambda c: "%.2f" % r[c]["Q"] if r[c]["Q"] == r[c]["Q"] else " nan"
    print(" %s %-18s %-18s %-15s clip %.2f tr %3d(%3d) | %s %s %s %s | D tpr %.2f tnr %.2f cov %.2f | triv %.2f | attrs A:%s B:%s C:%s D:%s" % (r["env"], ",".join(r["fam"]), r["label"], r["succ_levels"], r["clip"], r["slice"], r["pos"], q("A"), q("B"), q("C"), q("D"), r["D"]["TPR"], r["D"]["TNR"], r["D"]["cov"], r["trivial_share"], r["A_attr"], r["B_attr"], r["C_attrs"], r["D_attrs"]))
