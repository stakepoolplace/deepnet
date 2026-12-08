#!/usr/bin/env python3
"""Analyse préenregistrée REP-LOC (PREREGISTRATION_V21_HCMT_REPLOC.md). Journaux <bras>_w<m>_s<g>.log (locaux et rapatriés)."""
import re, os, random, statistics as st
D = os.path.dirname(os.path.abspath(__file__)); ARMS = ["L0", "L1", "L1p", "L2", "L3"]; PAIRS = [(w, s) for s in (1, 2) for w in (1, 2, 3)]
REP = ["cos_meme_mot", "cos_synonymes", "cos_autres", "sonde_fid", "sonde_pente", "sonde_decalage", "contamination_voisin", "changement_propre", "cos_TREE_synonyme", "sonde_unites_sur_TREE", "sonde_TREE_sur_TREE"]
def parse(f):
    t = open(f, encoding="utf-8", errors="replace").read().replace("\r", ""); r = {"done": "FINAL_PAR_TYPE" in t}
    m = re.search(r"^FINAL_PAR_TYPE (.*)$", t, re.M)
    if m:
        for k, v in re.findall(r"(\S+)=([0-9.]+|NaN)", m.group(1)): r[k] = float(v)
    for k in REP:
        mm = re.search(k + r"=(-?[0-9.]+|NaN)", t); r[k] = float(mm.group(1)) if mm else float("nan")
    mm = re.search(r"sans_TREE=(-?[0-9.]+)", t); r["sans_TREE"] = float(mm.group(1)) if mm else float("nan")
    ev = re.findall(r"^EVAL maj=(\d+) .*?VAL/COMP=([0-9.]+)", t, re.M); r["mastery"] = next((int(a) for a, b in ev if float(b) >= 0.95), None); return r
R = {(a, w, s): (parse(os.path.join(D, f"{a}_w{w}_s{s}.log")) if os.path.exists(os.path.join(D, f"{a}_w{w}_s{s}.log")) else None) for a in ARMS for w, s in PAIRS}
get = lambda a, k: [R[a, w, s].get(k, float("nan")) if R[a, w, s] else float("nan") for w, s in PAIRS]
def mean(x): x = [v for v in x if v == v]; return st.mean(x) if x else float("nan")
def boot(d, n=10000):
    d = [v for v in d if v == v]
    if len(d) < 2: return (float("nan"),) * 2
    g = random.Random(1); ms = sorted(st.mean(g.choices(d, k=len(d))) for _ in range(n)); return ms[int(.025 * n)], ms[int(.975 * n) - 1]
f3 = lambda x: "—" if x != x else f"{x:.3f}"
print("# REP-LOC — analyse préenregistrée\n\n| Bras | fini | TRAIN | VAL | TEST_COMBOS | TEST_STRUCT | évaluable | maîtrise | sans TREE |\n|---|---|---|---|---|---|---|---|---|")
ev = {}
for a in ARMS:
    tr = get(a, "TRAIN/COMP"); ev[a] = sum(1 for v in tr if v == v and v >= 0.90)
    print(f"| {a} | {sum(1 for w,s in PAIRS if R[a,w,s] and R[a,w,s]['done'])}/6 | {f3(mean(tr))} | {f3(mean(get(a,'VAL/COMP')))} | {f3(mean(get(a,'TEST_COMBOS/COMP')))} | {f3(mean(get(a,'TEST_STRUCT/COMP')))} | {ev[a]}/6 | {','.join('—' if R[a,w,s] is None or R[a,w,s]['mastery'] is None else str(R[a,w,s]['mastery']) for w,s in PAIRS)} | {f3(mean(get(a,'sans_TREE')))} |")
print("\n## Mesures de représentation (moyennes)\n\n| Bras | " + " | ".join(REP) + " |\n|" + "---|" * (len(REP) + 1))
for a in ARMS: print(f"| {a} | " + " | ".join(f3(mean(get(a, k))) for k in REP) + " |")
print("\n## Par exécution (VAL / TEST_STRUCT)\n")
for a in ARMS: print(a, " ".join(f"w{w}s{s}:{f3(R[a,w,s].get('VAL/COMP',float('nan')) if R[a,w,s] else float('nan'))}/{f3(R[a,w,s].get('TEST_STRUCT/COMP',float('nan')) if R[a,w,s] else float('nan'))}" for w, s in PAIRS))
print(f"\nÉvaluabilité : L0 évaluable {ev['L0']}/6 → {'campagne évaluable' if ev['L0'] >= 4 else 'NON évaluable'}\n\n## Contrastes\n\n| Contraste | mesure | moyenne | IC 95 % | même signe | verdict |\n|---|---|---|---|---|---|")
for name, x, y in [("R1 = L1 − L0", "L1", "L0"), ("R1′ = L1′ − L0", "L1p", "L0"), ("R2 = L2 − L0", "L2", "L0"), ("R3 = L3 − L1", "L3", "L1"), ("R4 = L3 − L0", "L3", "L0")]:
    vs = []
    for meas in ("VAL/COMP", "TEST_STRUCT/COMP"):
        d = [p - q for p, q in zip(get(x, meas), get(y, meas)) if p == p and q == q]; m = mean(d); lo, hi = boot(d); same = max(sum(v > 0 for v in d), sum(v < 0 for v in d))
        v = "soutenu (" + ("+" if m > 0 else "−") + ")" if abs(m) >= 0.10 and same >= 5 else ("pas de différence détectée" if abs(m) <= 0.03 else "non soutenu"); vs.append(v)
        print(f"| {name} | {meas} | {f3(m)} | [{f3(lo)} ; {f3(hi)}] | {same}/{len(d)} | {v} |")
    print(f"| {name} | **critère** | | | | **{vs[0] if vs[0] == vs[1] else 'non soutenu (VAL et TEST_STRUCT divergent)'}** |")
def rank(x): o = sorted(range(len(x)), key=lambda i: x[i]); r = [0.0] * len(x); [r.__setitem__(i, k) for k, i in enumerate(o)]; return r
def spearman(a, b):
    p = [(u, v) for u, v in zip(a, b) if u == u and v == v]
    if len(p) < 4: return float("nan")
    ra, rb = rank([u for u, _ in p]), rank([v for _, v in p]); ma, mb = st.mean(ra), st.mean(rb); num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb)); den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** .5; return num / den if den else float("nan")
allv = lambda k: [v for a in ARMS for v in get(a, k)]
print("\n## Exploratoire : Spearman avec TEST_STRUCT (30 exécutions)\n")
for k in ("cos_meme_mot", "contamination_voisin", "sonde_unites_sur_TREE", "cos_TREE_synonyme"): print(f"- {k} : ρ = {f3(spearman(allv(k), allv('TEST_STRUCT/COMP')))}")
