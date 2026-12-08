"""Seuil d'abstention θ (condition E) fixé sur des graines de DÉVELOPPEMENT indépendantes (401–412, structures eq et and, mondes avec et sans chimère) : θ ∈ grille maximisant J de Youden
(rappel des états où une expérience discriminante existe + spécificité des états où il n'y en a pas) ; égalité : plus petit θ. Écrit theta.json."""
import json, numpy as np
GRID = (0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3)
rows = [json.loads(l) for f in ("dev-eq.jsonl", "dev-and.jsonl") for l in open(f)]; out = {}
for arm in ("C", "D"):
    pts = []
    for r in rows:
        for k in ("main", "noch"):
            if k not in r: continue
            m = r[k]
            for s, dis in zip(m["arms"][arm]["states"], m["dis_any"]): pts.append((s["maxD"], dis))
    best = None
    for th in GRID:
        tp = sum(1 for d, a in pts if a and d >= th); fn = sum(1 for d, a in pts if a and d < th); tn = sum(1 for d, a in pts if (not a) and d < th); fp = sum(1 for d, a in pts if (not a) and d >= th)
        J = tp / max(1, tp + fn) + tn / max(1, tn + fp) - 1; print(arm, th, "rappel %.2f spécificité %.2f J %.2f" % (tp / max(1, tp + fn), tn / max(1, tn + fp), J))
        if best is None or J > best[0] + 1e-12: best = (J, th)
    out[arm] = best[1]; print(arm, "θ =", best[1], "J =", round(best[0], 3), "n états", len(pts), "dont discriminants", sum(1 for _, a in pts if a))
json.dump(out, open("theta.json", "w")); print(out)
