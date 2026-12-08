"""v16 generalisation G (docs/ARC3_V16_PREREGISTRATION_2026-12-02.md section 4, H10). Groups by family; conditions A, X000, X111, BAN; seeds 1-3."""
import json, os, collections, statistics, random
d = os.path.dirname(os.path.abspath(__file__)); R = collections.defaultdict(dict)
for l in open(d + "/g/results.jsonl"):
    if l.startswith("{"): r = json.loads(l); R[r["label"]][(r["game"], r["seed"])] = r
fam = {}
for line, f in zip(open(d + "/g/envs.txt").read().split(), ["Exch"] * 8 + ["Seq"] * 7 + ["Unlock2"] * 8 + ["Switch+Arm"] * 12): fam[line] = f
LB = ("A", "X000", "X111", "BAN"); K = sorted(set.intersection(*[set(R[l]) for l in LB])); cost = lambda r: r["actionsUsed"] / r["winLevels"]; frac = lambda r: r["levels"] / r["winLevels"]
def boot(f, ix, n=4000):
    rnd = random.Random(0); bs = sorted(f([rnd.choice(ix) for _ in ix]) for _ in range(n)); return f(ix), bs[int(.025 * n)], bs[int(.975 * n)]
ok = lambda b: "CONFIRMEE" if b else "REFUTEE"; harm = 0; benefit = 0
for g in ("Exch", "Seq", "Unlock2", "Switch+Arm", "ALL"):
    ix = [i for i, k in enumerate(K) if g == "ALL" or fam[k[0]] == g]; C = {l: [cost(R[l][K[i]]) for i in range(len(K))] for l in LB}; F = {l: [frac(R[l][K[i]]) for i in range(len(K))] for l in LB}
    m = lambda l, ii: sum(C[l][i] for i in ii) / len(ii); f = lambda l, ii: sum(F[l][i] for i in ii) / len(ii)
    e, lo, hi = boot(lambda ii: m("X111", ii) - m("A", ii), ix)
    nh = m("X111", ix) <= 1.10 * m("A", ix) and f("X111", ix) >= f("A", ix) - .02; bn = m("X111", ix) <= .95 * m("A", ix) and hi < 0
    print(f"{g} (n={len(ix)}) cout {{" + ", ".join(f"{l}: {m(l, ix):.1f}" for l in LB) + "} resolution {" + ", ".join(f"{l}: {f(l, ix):.3f}" for l in LB) + f"}} X111-A {e:.1f} [{lo:.1f} ; {hi:.1f}] non-nuisance {ok(nh)} benefice {ok(bn)}")
    if g != "ALL": harm += (not nh); benefit += bn
print(f"H10 : non-nuisance dans tous les groupes -> {ok(harm == 0)} ; benefice dans {benefit}/4 groupes (seuil 2) -> {ok(benefit >= 2)}")
