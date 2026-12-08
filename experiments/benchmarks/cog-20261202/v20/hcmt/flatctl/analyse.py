#!/usr/bin/env python3
"""Analyse préenregistrée FLATCTL (PREREGISTRATION_V21_HCMT_FLATCTL.md §3–§5). Journaux : <bras>_w<m>_s<g>.log (locaux et rapatriés de remote/)."""
import re, os, random, statistics as st
D = os.path.dirname(os.path.abspath(__file__)); ARMS = ["A", "B", "C", "Cp", "D"]; PAIRS = [(w, s) for s in (1, 2) for w in (1, 2, 3)]
P1 = os.path.join(D, "..", "pilot1")
def parse(f):
    t = open(f, encoding="utf-8", errors="replace").read(); r = {"done": "FINAL_PAR_TYPE" in t}
    m = re.search(r"^FINAL_PAR_TYPE (.*)$", t, re.M)
    if m:
        for k, v in re.findall(r"(\S+)=([0-9.]+|NaN)", m.group(1)): r[k] = float(v)
    ev = re.findall(r"^EVAL maj=(\d+) .*?VAL/COMP=([0-9.]+)", t, re.M); r["curve"] = [(int(a), float(b)) for a, b in ev]
    r["mastery"] = next((a for a, b in r["curve"] if b >= 0.95), None)
    r["eval500"] = re.sub(r" secs=.*", "", (re.findall(r"^(EVAL maj=500 .*)$", t, re.M) or [""])[0])
    for key, pat in [("sans_TREE", r"sans_TREE=(-?[0-9.]+)"), ("neutr", r"neutralisation=(-?[0-9.]+)"), ("dern", r"seule_derniere_unite=(-?[0-9.]+)"), ("syn", r"reponse_inchangee_synonyme=([0-9.]+)"), ("autre", r"reponse_inchangee_autre_fonction=([0-9.]+)"),
                     ("secs", r"TOTAL_SECS (\d+)"), ("cosmm", r"cos_meme_mot=([0-9.]+)"), ("cont", r"contamination_voisin=([0-9.]+)"), ("sondeTREE", r"sonde_unites_sur_TREE=([0-9.]+)"), ("sondefid", r"sonde_fid=([0-9.]+)"),
                     ("actifs", r"parametres_actifs=(\d+)"), ("alloues", r"parametres_alloues=(\d+)"), ("noeuds", r"noeuds_par_episode=(\d+)"), ("ms", r"ms_avant_arriere=([0-9.]+)")]:
        m = re.search(pat, t); r[key] = float(m.group(1)) if m else float("nan")
    if r["secs"] != r["secs"]:
        ms = re.findall(r"secs=(\d+)", t); r["secs"] = float(ms[-1]) if ms else float("nan")
    return r
R = {}
for a in ARMS:
    for w, s in PAIRS:
        f = next((p for p in (os.path.join(D, f"{a}_w{w}_s{s}.log"), os.path.join(D, "remote", f"{a}_w{w}_s{s}.log")) if os.path.exists(p)), None); R[a, w, s] = parse(f) if f else None
def get(a, k): return [R[a, w, s].get(k, float("nan")) if R[a, w, s] else float("nan") for w, s in PAIRS]
def mean(x): x = [v for v in x if v == v]; return st.mean(x) if x else float("nan")
def boot(d, n=10000):
    d = [v for v in d if v == v]
    if len(d) < 2: return (float("nan"), float("nan"))
    rnd = random.Random(1); ms = sorted(st.mean(rnd.choices(d, k=len(d))) for _ in range(n)); return ms[int(.025 * n)], ms[int(.975 * n) - 1]
f3 = lambda x: "—" if x != x else f"{x:.3f}"
print("# FLATCTL — analyse préenregistrée\n")
print("| Bras | fini | TRAIN | VAL | TEST_COMBOS | TEST_STRUCT | NEW_REALIZ | évaluable (TRAIN≥0,90) | maîtrise (maj.) | sans TREE | neutral. | seule dern. | synonyme/autre | cos même mot | contamination | sonde unités→TREE | actifs/alloués | nœuds | ms | s |")
print("|---|" + "---|" * 19)
ev = {}
for a in ARMS:
    tr = get(a, "TRAIN/COMP"); ev[a] = [v >= 0.90 for v in tr if v == v]; done = sum(1 for w, s in PAIRS if R[a, w, s] and R[a, w, s]["done"])
    ms = [R[a, w, s]["mastery"] for w, s in PAIRS if R[a, w, s]]; msr = ",".join("—" if m is None else str(m) for m in ms)
    print(f"| {a} | {done}/6 | {f3(mean(tr))} | {f3(mean(get(a,'VAL/COMP')))} | {f3(mean(get(a,'TEST_COMBOS/COMP')))} | {f3(mean(get(a,'TEST_STRUCT/COMP')))} | {f3(mean(get(a,'NEW_REALIZ/COMP')))} | {sum(ev[a])}/6 | {msr} | {f3(mean(get(a,'sans_TREE')))} | {f3(mean(get(a,'neutr')))} | {f3(mean(get(a,'dern')))} | {f3(mean(get(a,'syn')))}/{f3(mean(get(a,'autre')))} | {f3(mean(get(a,'cosmm')))} | {f3(mean(get(a,'cont')))} | {f3(mean(get(a,'sondeTREE')))} | {mean(get(a,'actifs')):.0f}/{mean(get(a,'alloues')):.0f} | {mean(get(a,'noeuds')):.0f} | {f3(mean(get(a,'ms')))} | {mean(get(a,'secs')):.0f} |")
print("\n## Par exécution (TRAIN / VAL / TEST_STRUCT)\n")
for a in ARMS: print(a, " ".join(f"w{w}s{s}:{f3(R[a,w,s].get('TRAIN/COMP',float('nan')) if R[a,w,s] else float('nan'))}/{f3(R[a,w,s].get('VAL/COMP',float('nan')) if R[a,w,s] else float('nan'))}/{f3(R[a,w,s].get('TEST_STRUCT/COMP',float('nan')) if R[a,w,s] else float('nan'))}" for w, s in PAIRS))
print("\n## Apprenabilité contre généralisation\n")
for a in ARMS:
    cl = []
    for w, s in PAIRS:
        r = R[a, w, s]
        if not r or "TRAIN/COMP" not in r: cl.append("manquant"); continue
        cl.append("non apprenable" if r["TRAIN/COMP"] < 0.90 else ("appris, généralise (TEST_STRUCT ≥ 0,80)" if r.get("TEST_STRUCT/COMP", 0) >= 0.80 else "appris, généralise mal"))
    print(f"- {a} : " + "; ".join(f"{c} ×{cl.count(c)}" for c in sorted(set(cl))))
print("\n## Contrastes (appariés, n = 6)\n")
print("| Contraste | mesure | moyenne | IC 95 % | paires > 0 | évaluable | verdict |"); print("|---|---|---|---|---|---|---|")
verd = {}
for name, x, y, main in [("G1 = B − A", "B", "A", True), ("G2 = C − B", "C", "B", True), ("G3 = D − C", "D", "C", True), ("D − B", "D", "B", False), ("C − C′", "C", "Cp", False)]:
    evaluable = sum(ev[x]) >= 4 or sum(ev[y]) >= 4; both = sum(ev[x]) >= 4 and sum(ev[y]) >= 4; sup = []; nuls = []
    for meas in ("VAL/COMP", "TEST_STRUCT/COMP"):
        d = [p - q for p, q in zip(get(x, meas), get(y, meas)) if p == p and q == q]; m = mean(d); lo, hi = boot(d); pos = sum(1 for v in d if v > 0)
        ok = m >= 0.10 and pos >= 5; sup.append(ok); nul = both and abs(m) <= 0.03; nuls.append(nul)
        verdict = "non évaluable" if not evaluable else ("soutenu" if ok else ("pas de différence détectée" if nul else "non soutenu"))
        print(f"| {name} | {meas} | {f3(m)} | [{f3(lo)} ; {f3(hi)}] | {pos}/{len(d)} | {'oui' if evaluable else 'non'} | {verdict if main else '(rapporté) ' + verdict} |")
    verd[name] = ("non évaluable" if not evaluable else "soutenu" if all(sup) else ("pas de différence détectée" if all(nuls) else "non soutenu"))
    print(f"| {name} | **critère (VAL et TEST_STRUCT)** | | | | | **{verd[name]}** |")
print("\n## Règles d'interprétation (§5)\n")
def absd(x, y, meas): return abs(mean([p - q for p, q in zip(get(x, meas), get(y, meas)) if p == p and q == q]))
r1 = sum(ev["B"]) >= 4 and verd["G1 = B − A"] == "soutenu" and absd("D", "B", "VAL/COMP") <= 0.03 and absd("D", "B", "TEST_STRUCT/COMP") <= 0.03
r2 = verd["G3 = D − C"] == "soutenu"
r3 = sum(ev["C"]) >= 4 and absd("D", "C", "VAL/COMP") <= 0.03 and absd("D", "C", "TEST_STRUCT/COMP") <= 0.03
print(f"1. Regroupement explique le succès : {'OUI' if r1 else 'non'}")
print(f"2. Attention conceptuelle contribue (G3 soutenu) : {'OUI' if r2 else 'non'}")
print(f"3. Unités de la hiérarchie suffisent sans attention entre unités (C évaluable ≥ 4/6 et |D − C| ≤ 0,03) : {'OUI' if r3 else 'non'}")
print("\n## Contrôle technique : identité avec le pilote 1 (EVAL à 500 maj.)\n")
for a, pa in (("A", "B"), ("D", "D")):
    same = []
    for w, s in PAIRS:
        f = os.path.join(P1, f"{pa}_w{w}_s{s}.log")
        if R[a, w, s] and os.path.exists(f): same.append(R[a, w, s]["eval500"] == parse(f)["eval500"])
    print(f"- {a} (pilote {pa}) : {sum(same)}/{len(same)} identiques")
