"""v16 section 5 validity controls (seed 21), written before the validation results were read. V0 (unit tests) is run by Maven: mvn -o test -Dtest=MetaCognitionTest."""
import json, collections, statistics, os
d = os.path.dirname(os.path.abspath(__file__)); R = collections.defaultdict(dict)
for l in open(d + "/validation/results.jsonl"):
    if l.startswith("{"): r = json.loads(l); R[r["label"]][r["game"]] = r
cost = lambda r: r["actionsUsed"] / r["winLevels"]; ok = lambda b: "OK" if b else "ECHEC"
same = lambda a, b: sum(1 for g in R[a] if g in R[b] and R[a][g]["actionsUsed"] == R[b][g]["actionsUsed"] and R[a][g]["levels"] == R[b][g]["levels"])
n1 = same("N15", "X000"); print(f"V1 regression v16-x000 == v15-x00 : {n1}/{len(R['X000'])} ->", ok(n1 >= 15))
n2 = same("X111n", "X111"); print(f"V2 absence d'information privilegiee (x111 avec/sans fichier d'oracle) : {n2}/{len(R['X111'])} ->", ok(n2 >= 15))
def P(l, k): return sum(r["planStats"][k] for r in R[l].values())
def share_up(l): ex = P(l, "exec") - P(l, "opened"); return P(l, "confUpFailed") / max(1, ex)
def irr(l): return sum(r["v16"]["irrelevantPlans"] for r in R[l].values()) / max(1, sum(r["v16"]["plans"] for r in R[l].values()))
def rep(l): return sum(r["v16"]["repeatAfterFail"] for r in R[l].values()) / max(1, sum(r["v16"]["plans"] for r in R[l].values()))
a, b = share_up("X100"), share_up("X000"); print(f"V3 R : part des plans echoues dont la confiance monte : X100 {a:.3f} contre X000 {b:.3f} (seuil 0,5 x) ->", ok(a <= 0.5 * b))
a, b = irr("X010"), irr("X000"); print(f"V4 F : part de plans non pertinents : X010 {a:.3f} contre X000 {b:.3f} (seuil 0,5 x) ->", ok(a <= 0.5 * b))
a, b = rep("X001"), rep("X000"); print(f"V5 M : plans repris apres echec / plans : X001 {a:.3f} contre X000 {b:.3f} (seuil 0,2 x) ->", ok(a <= 0.2 * b))
w = sum(r["v16"]["falsePlans"] for r in R["W000"].values()) / max(1, sum(r["v16"]["plans"] for r in R["W000"].values())); print(f"V6 relations fausses actives : part de plans faux en W000 {w:.3f} (seuil 0,5) ->", ok(w >= 0.5))
f = statistics.mean(r["levels"] / r["winLevels"] for r in R["A"].values()); print("(descriptif) resolution A", round(f, 3))
print("V7 controle positif : l'oracle X-oracle (v15-x11) n'est pas dans la validation (v15 le valide : 100 % de resolution) -> verifie dans le run principal ; N15 present pour V1")
print("V8 descriptif : plans non pertinents", {l: round(irr(l), 3) for l in ("X000", "X100", "X010", "X001", "X111", "BAN")}, "| confiance qui monte (echecs)", {l: round(share_up(l), 3) for l in ("X000", "X100", "X010", "X001", "X111")}, "| repetitions", {l: round(rep(l), 3) for l in ("X000", "X100", "X010", "X001", "X111", "BAN")})
print("cout censure (seed 21) :", {l: round(statistics.mean(cost(r) for r in R[l].values()), 1) for l in R})
