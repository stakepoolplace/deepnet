"""Correctif d'affichage (DEV-01″, sans effet sur les verdicts) : proportion de graines ayant atteint la maîtrise selon le budget = coût ≤ budget ET non censuré (< 8000)."""
import json, sys, numpy as np
R = [json.loads(l) for l in open(sys.argv[1])]; R = [r for r in R if "ERR" not in r]
def first(p, i=1, th=.7, c=8000):
    for t in p:
        if t[i] >= th: return t[0]
    return c
for k in ("A1", "C1", "C1cp", "B1", "Rand", "P"):
    M = np.array([first(r[k]["p2"]) for r in R], float); print("%-5s" % k, {b: round(float(np.mean((M <= b) & (M < 8000))), 3) for b in (500, 1000, 2000, 4000, 7999)})
