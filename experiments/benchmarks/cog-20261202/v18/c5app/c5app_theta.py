"""Seuils d'abstention θ par (registre, désaccord), fixés sur graines de DÉVELOPPEMENT 411–422 (eq, and ; mondes avec et sans chimère) : maximum de J de Youden (rappel des états discriminants + spécificité des autres) ; égalité : plus petit θ.
Grille adaptée à l'échelle de chaque désaccord (D0/D1 : masse minoritaire ∈ [0, 0,5] ; D2 : divergence JS pondérée ∈ [0, ~0,25])."""
import json, numpy as np
rows = [json.loads(l) for f in ("dev-eq.jsonl", "dev-and.jsonl") for l in open(f)]; out = {}
for reg in ("R0", "R1", "R2", "VS"):
    for k in ("D0", "D1", "D2"):
        pts = [(s["maxD"], dis) for r in rows for kk in ("main", "noch") if kk in r for s, dis in zip(r[kk]["regs"][reg]["D"][k]["states"], r[kk]["dis_any"])]
        vals = sorted({round(p[0], 6) for p in pts}); grid = sorted(set([0.0] + [v for v in vals if v > 0][:: max(1, len([v for v in vals if v > 0]) // 25)]))
        best = None
        for th in grid[1:] or [1e-9]:
            tp = sum(1 for d, a in pts if a and d >= th); fn = sum(1 for d, a in pts if a and d < th); tn = sum(1 for d, a in pts if (not a) and d < th); fp = sum(1 for d, a in pts if (not a) and d >= th)
            J = tp / max(1, tp + fn) + tn / max(1, tn + fp) - 1
            if best is None or J > best[0] + 1e-12: best = (J, th)
        out[reg + "/" + k] = best[1]; print(reg, k, "θ = %.5f  J = %.3f (n=%d, discriminants %d)" % (best[1], best[0], len(pts), sum(1 for _, a in pts if a)))
json.dump(out, open("theta.json", "w")); 
