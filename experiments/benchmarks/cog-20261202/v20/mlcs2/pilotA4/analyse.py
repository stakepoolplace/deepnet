#!/usr/bin/env python3
"""Analyse préenregistrée MLC-S2 A4 (ADDENDUM_A4_X3D_X4_8K.md §4–§5). Rédigée pendant la campagne, avant la fin et avant toute
lecture des évaluations ≥ 4 000 ; aucun seuil nouveau. Journaux : A4_<cond>_w<monde>.log (dans ce répertoire, sinon partiel/).
Mesure principale : exactitude standard (2 démos, sans aide) NON APPARIÉE, champ « standard(2_demos,sans_aide)=… non_apparie=… ».
Pour M0 (X0) ce champ n'est pas imprimé ; xopt est l'identité pour X0, le champ S9 (même générateur, graine d'évaluation 109 au lieu de 209)
est la mesure standard et est utilisé (déclaré). S9 est rapporté pour toutes les conditions comme mesure secondaire commune.
Phases (directive utilisateur : avant, pendant, après la disparition de l'aide) : pré 3 500–4 000 (aide pleine), décroissance 4 250–5 000,
après-début 5 250–6 000, après-fin 7 500–8 000 (= Ā_fin) ; pente après retrait = régression linéaire sur 5 000–8 000 (par 1 000 maj.)."""
import re, os, statistics as st
D = os.path.dirname(os.path.abspath(__file__)); CONDS = ["M0", "X3", "X3D", "X4"]; WORLDS = [1, 2]
f3 = lambda x: "—" if x != x else f"{x:.3f}"; NaN = float("nan")
def load(c, w):
    for p in (os.path.join(D, f"A4_{c}_w{w}.log"), os.path.join(D, "partiel", f"A4_{c}_w{w}.log")):
        if os.path.exists(p): break
    else: return None
    r = {}
    for line in open(p, encoding="utf-8", errors="replace"):
        m = re.match(r"ACC upd=(\d+) S9=([0-9.]+) apparie=([0-9.NaN]+) non_apparie=([0-9.NaN]+)(?: standard\(2_demos,sans_aide\)=([0-9.]+) non_apparie=([0-9.NaN]+))?", line)
        if m:
            u = int(m.group(1)); fl = lambda v: float(v) if v and v != "NaN" else NaN
            s9, s9m, s9u, sa, su = fl(m.group(2)), fl(m.group(3)), fl(m.group(4)), fl(m.group(5)), fl(m.group(6))
            r[u] = {"S9": s9, "S9_app": s9m, "S9_na": s9u, "std": sa if c != "M0" else s9, "std_na": su if c != "M0" else s9u}
    return r
def mean(x): x = [v for v in x if v == v]; return st.mean(x) if x else NaN
def phase(r, a, b, k="std_na"): return mean([r[u][k] for u in r if a <= u <= b])
def slope(r, a, b, k="std_na"):
    pts = [(u, r[u][k]) for u in r if a <= u <= b and r[u][k] == r[u][k]]
    if len(pts) < 3: return NaN
    mx = mean([p[0] for p in pts]); my = mean([p[1] for p in pts]); num = sum((x - mx) * (y - my) for x, y in pts); den = sum((x - mx) ** 2 for x, _ in pts); return num / den * 1000 if den else NaN
R = {(c, w): load(c, w) for c in CONDS for w in WORLDS}
print("# MLC-S2 A4 — analyse préenregistrée\n")
print("## Phases (exactitude standard non appariée ; entre parenthèses : tous les épisodes)\n")
print("| Cond. | Monde | dernière maj. | pré 3 500–4 000 | décroissance 4 250–5 000 | après 5 250–6 000 | Ā_fin 7 500–8 000 | pente 5 000–8 000 (/1 000 maj.) | S9 non app. Ā_fin |"); print("|---|---|---|---|---|---|---|---|---|")
AF, AP = {}, {}
for c in CONDS:
    for w in WORLDS:
        r = R[c, w]
        if not r: print(f"| {c} | {w} | absent | | | | | | |"); continue
        last = max(r); AP[c, w] = phase(r, 3500, 4000); AF[c, w] = phase(r, 7500, 8000) if last >= 8000 else NaN
        cell = lambda a, b: f"{f3(phase(r, a, b))} ({f3(phase(r, a, b, 'std'))})"
        print(f"| {c} | {w} | {last} | {cell(3500, 4000)} | {cell(4250, 5000)} | {cell(5250, 6000)} | {cell(7500, 8000) if last >= 8000 else '— (non terminé)'} | {f3(slope(r, 5000, 8000))} | {f3(phase(r, 7500, 8000, 'S9_na')) if last >= 8000 else '—'} |")
print("\n## Critères (§5)\n")
def crit(name, test, cond):
    vals = [test(w) for w in WORLDS]; n = sum(1 for v in vals if v is True)
    na = any(v is None for v in vals); ev = "non évaluable" if na else ("soutenu" if n == 2 else ("partiel (1 monde sur 2)" if n == 1 else "non soutenu"))
    print(f"| {name} | {cond} | " + " | ".join("—" if v is None else ("oui" if v else "non") for v in vals) + f" | **{ev}** |")
print("| Critère | Condition | monde 1 | monde 2 | verdict |"); print("|---|---|---|---|---|")
ok = lambda c, w: (c, w) in AF and AF[c, w] == AF[c, w]
crit("I-X4", lambda w: (AF["X4", w] >= 0.90) if ok("X4", w) else None, "Ā_fin(X4) ≥ 0,90")
crit("I-X3", lambda w: (AF["X3", w] >= 0.90) if ok("X3", w) else None, "Ā_fin(X3) ≥ 0,90")
def cx3d(w):
    if not ok("X3D", w): return None
    if not AP["X3D", w] >= 0.50: return None  # « non évaluable, circuit non formé avant retrait »
    return AF["X3D", w] >= AP["X3D", w] - 0.05
crit("C-X3D", cx3d, "Ā_fin ≥ Ā_pré − 0,05 et Ā_pré ≥ 0,50")
for w in WORLDS:
    if ok("X3D", w) and AP["X3D", w] < 0.50: print(f"\n(C-X3D, monde {w} : Ā_pré = {f3(AP['X3D', w])} < 0,50 → non évaluable, circuit non formé avant retrait)")
crit("A-X3D", lambda w: (AF["X3D", w] >= 0.90) if ok("X3D", w) else None, "Ā_fin(X3D) ≥ 0,90")
for x in ("X3", "X3D", "X4"): crit(f"Gain {x} − M0", lambda w, x=x: (AF[x, w] - AF["M0", w] >= 0.20) if ok(x, w) and ok("M0", w) else None, "≥ +0,20")
print("\n## Sondes (rapportées sans conclusion ; épisodes S2 ordinaires, pas D9)\n")
for c in CONDS:
    for w in WORLDS:
        p = next((q for q in (os.path.join(D, f"A4_{c}_w{w}.log"), os.path.join(D, "partiel", f"A4_{c}_w{w}.log")) if os.path.exists(q)), None)
        if not p: continue
        t = open(p, encoding="utf-8", errors="replace").read()
        eff = re.findall(r"SONDE effets@fonction\S* L0=([0-9.]+) L1=([0-9.]+) L2=([0-9.]+) L3=([0-9.]+) L4=([0-9.]+)", t)
        tr = re.findall(r"SONDE transformation@fonction\S*((?: L\d=[0-9.]+)+)", t)
        print(f"- {c} w{w} : effets@fonction max par diag = {', '.join(f3(max(map(float, e))) for e in eff)} ; transformation@fonction = {', '.join(s.strip() for s in tr[-3:])}")
