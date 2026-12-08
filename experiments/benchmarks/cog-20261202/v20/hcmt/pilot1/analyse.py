#!/usr/bin/env python3
"""Analyse préenregistrée du pilote 1 HCMT (PREREGISTRATION_V21_HCMT_PILOT1.md §4–§7). Journaux : *_w<m>_s<g>.log (locaux et rapatriés)."""
import re, glob, os, random, statistics as st
D = os.path.dirname(os.path.abspath(__file__)); ARMS = "ABCDEF"; PAIRS = [(w, s) for s in (1, 2) for w in (1, 2, 3)]
def parse(f):
    t = open(f, encoding="utf-8", errors="replace").read(); r = {"done": "FINAL_PAR_TYPE" in t, "crash_apres_mesures": "FINAL_PAR_TYPE" in t and "TOTAL_SECS" not in t}  # erratum : F s'arrête dans substitution() après les mesures principales
    m = re.search(r"^FINAL_PAR_TYPE (.*)$", t, re.M)
    if m:
        for k, v in re.findall(r"(\S+)=([0-9.]+|NaN)", m.group(1)): r[k] = float(v)
    ev = re.findall(r"^EVAL maj=(\d+) .*?VAL/COMP=([0-9.]+)", t, re.M); r["curve"] = [(int(a), float(b)) for a, b in ev]
    r["mastery"] = next((a for a, b in r["curve"] if b >= 0.95), None)
    for key, pat in [("sans_TREE", r"sans_TREE=(-?[0-9.]+)"), ("neutr", r"neutralisation=(-?[0-9.]+)"), ("dern", r"seule_derniere_unite=(-?[0-9.]+)"), ("syn", r"reponse_inchangee_synonyme=([0-9.]+)"), ("autre", r"reponse_inchangee_autre_fonction=([0-9.]+)"), ("secs", r"TOTAL_SECS (\d+)")]:
        m = re.search(pat, t); r[key] = float(m.group(1)) if m else float("nan")
    if r["secs"] != r["secs"]:
        ms = re.findall(r"secs=(\d+)", t); r["secs"] = float(ms[-1]) if ms else float("nan")
    m = re.findall(r"pred_concept=([0-9.]+) ref_bigramme=([0-9.]+) E_sd=([0-9.NaN]+) E_cos=([0-9.NaN]+)", t)
    if m: r["pc"], r["bg"], r["esd"], r["ecos"] = (float(x) if x != "NaN" else float("nan") for x in m[-1])
    return r
R = {}
for a in ARMS:
    for w, s in PAIRS:
        f = os.path.join(D, f"{a}_w{w}_s{s}.log"); R[a, w, s] = parse(f) if os.path.exists(f) else None
def get(a, k): return [R[a, w, s].get(k, float("nan")) if R[a, w, s] else float("nan") for w, s in PAIRS]
def mean(x): x = [v for v in x if v == v]; return st.mean(x) if x else float("nan")
def boot(d, n=10000):
    d = [v for v in d if v == v]
    if len(d) < 2: return (float("nan"), float("nan"))
    rnd = random.Random(1); ms = sorted(st.mean(rnd.choices(d, k=len(d))) for _ in range(n)); return ms[int(.025 * n)], ms[int(.975 * n) - 1]
f3 = lambda x: "—" if x != x else f"{x:.3f}"
print("# Pilote 1 HCMT — analyse préenregistrée\n")
print("| Bras | fini | TRAIN | VAL | TEST_COMBOS | TEST_STRUCT | NEW_REALIZ | évaluable (TRAIN≥0,90) | maîtrise (maj.) | sans TREE | neutral. | synonyme/autre | concept/bigr. | E_sd/cos | s |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
ev = {}
for a in ARMS:
    tr = get(a, "TRAIN/COMP"); ev[a] = [v >= 0.90 for v in tr if v == v]; done = sum(1 for w, s in PAIRS if R[a, w, s] and R[a, w, s]["done"])
    ms = [R[a, w, s]["mastery"] for w, s in PAIRS if R[a, w, s]]; msr = ",".join("—" if m is None else str(m) for m in ms)
    print(f"| {a} | {done}/6 | {f3(mean(tr))} | {f3(mean(get(a,'VAL/COMP')))} | {f3(mean(get(a,'TEST_COMBOS/COMP')))} | {f3(mean(get(a,'TEST_STRUCT/COMP')))} | {f3(mean(get(a,'NEW_REALIZ/COMP')))} | {sum(ev[a])}/6 | {msr} | {f3(mean(get(a,'sans_TREE')))} | {f3(mean(get(a,'neutr')))} | {f3(mean(get(a,'syn')))}/{f3(mean(get(a,'autre')))} | {f3(mean(get(a,'pc')))}/{f3(mean(get(a,'bg')))} | {f3(mean(get(a,'esd')))}/{f3(mean(get(a,'ecos')))} | {f3(mean(get(a,'secs')))} |")
print("\n## Par exécution (VAL / TEST_STRUCT)\n")
for a in ARMS: print(a, " ".join(f"w{w}s{s}:{f3(R[a,w,s].get('VAL/COMP',float('nan')) if R[a,w,s] else float('nan'))}/{f3(R[a,w,s].get('TEST_STRUCT/COMP',float('nan')) if R[a,w,s] else float('nan'))}" for w, s in PAIRS))
print("\n## Contrastes (appariés, n = 6)\n")
print("| Contraste | mesure | moyenne | IC 95 % | paires > 0 | évaluable | verdict |"); print("|---|---|---|---|---|---|---|")
for name, x, y, main in [("K4 = B − A", "B", "A", False), ("K1 = D − B", "D", "B", True), ("K2 = E − D", "E", "D", True), ("K3 = E − C", "E", "C", True), ("F − E", "F", "E", False)]:
    evaluable = sum(ev[x]) >= 4 or sum(ev[y]) >= 4; both = sum(ev[x]) >= 4 and sum(ev[y]) >= 4; sup = []
    for meas in ("VAL/COMP", "TEST_STRUCT/COMP"):
        d = [p - q for p, q in zip(get(x, meas), get(y, meas)) if p == p and q == q]; m = mean(d); lo, hi = boot(d); pos = sum(1 for v in d if v > 0)
        ok = m >= 0.10 and pos >= 5; sup.append(ok); nul = both and abs(m) <= 0.03
        verdict = "non évaluable" if not evaluable else ("soutenu" if ok else ("pas de différence détectée" if nul else "non soutenu")) if main else ""
        print(f"| {name} | {meas} | {f3(m)} | [{f3(lo)} ; {f3(hi)}] | {pos}/{len(d)} | {'oui' if evaluable else 'non'} | {verdict} |")
    if main: print(f"| {name} | **critère (VAL et TEST_STRUCT)** | | | | | **{'non évaluable' if not evaluable else 'soutenu' if all(sup) else 'non soutenu'}** |")
I = [(e - d) - (c - b) for e, d, c, b in zip(get("E", "VAL/COMP"), get("D", "VAL/COMP"), get("C", "VAL/COMP"), get("B", "VAL/COMP"))]
print(f"\nInteraction I = (E − D) − (C − B), VAL : {f3(mean(I))} {boot(I)}")
print(f"\nArrêt §7 : E évaluable {sum(ev['E'])}/6 → {'réplication de P3bis' if sum(ev['E']) >= 4 else 'P3bis NON répliqué'}")
