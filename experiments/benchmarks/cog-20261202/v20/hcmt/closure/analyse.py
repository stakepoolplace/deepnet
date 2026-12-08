#!/usr/bin/env python3
"""Analyse préenregistrée CLOSURE/STAB (PREREGISTRATION_V21_HCMT_CLOSURE.md §4 + addendum A).
Journaux : <bras>_w<m>_s<g>.log (locaux et rapatriés de remote/). Écrit avant toute lecture des résultats des mondes 1–3."""
import re, os, random, statistics as st
D = os.path.dirname(os.path.abspath(__file__)); ARMS = ["D", "DF", "SE", "SES", "DS"]; PAIRS = [(w, s) for s in (1, 2) for w in (1, 2, 3)]
SERIE_T = {"SE", "SES"}  # addendum A : critère sur la série « entrée de TREE » pour les bras SE/SES
f3 = lambda x: "—" if x != x else f"{x:.3f}"
NaN = float("nan")

def block(t, key, prefix=""):
    """valeur globale, gauche, droite d'une mesure de fermeture ; prefix='' (série E) ou 'T' (série entrée de TREE)."""
    if prefix == "T":
        i = t.find("entree_TREE:"); seg = t[i:] if i >= 0 else ""; name = key + "_T"
    else:
        i = t.find("entree_TREE:"); seg = t[:i] if i >= 0 else t; name = key
    m = re.search(r"(?<![a-z_])" + re.escape(name) + r"=([0-9.]+|NaN) \(gauche ([0-9.]+|NaN), droite ([0-9.]+|NaN), n=(\d+), reponse_inchangee=([0-9.]+|NaN)\)", seg)
    if not m: return (NaN, NaN, NaN, 0, NaN)
    g = lambda v: float(v) if v != "NaN" else NaN
    return (g(m.group(1)), g(m.group(2)), g(m.group(3)), int(m.group(4)), g(m.group(5)))

def parse(f):
    t = open(f, encoding="utf-8", errors="replace").read(); r = {"done": "FINAL_PAR_TYPE" in t}
    m = re.search(r"^FINAL_PAR_TYPE (.*)$", t, re.M)
    if m:
        for k, v in re.findall(r"(\S+)=([0-9.]+|NaN)", m.group(1)): r[k] = float(v)
    c = (re.findall(r"^(CLOSURE .*)$", t, re.M) or [""])[-1]
    for ser in ("", "T"):
        for key in ("unite_reelle", "compose", "compose_prof2", "aleatoire"):
            v, gl, dr, n, inch = block(c, key, ser); r[ser + key] = v; r[ser + key + "_g"] = gl; r[ser + key + "_d"] = dr; r[ser + key + "_n"] = n; r[ser + key + "_inch"] = inch
    for key, pat in [("const", r"modele_constant_max=([0-9.]+)"), ("ppv", r"recuperation_ppv_compose=([0-9.]+)"), ("dec", r"decodabilite_sonde_unites_sur_composes=([0-9.]+)"), ("oracle", r"oracle_coherent=(\d+)/"), ("auto", r"auto_transplantation_ecart_max=([0-9.Ee-]+)"),
                     ("sondeTREE", r"sonde_unites_sur_TREE=([0-9.]+)"), ("cosmm", r"cos_meme_mot=([0-9.]+)"), ("cossyn", r"cos_synonymes=([0-9.]+)"), ("cosaut", r"cos_autres=([0-9.]+)"), ("cont", r"contamination_voisin=([0-9.]+)"),
                     ("spente", r"sonde_pente=([0-9.]+)"), ("subsyn", r"synonyme_deux_justes=([0-9.]+)"), ("subaut", r"autre_fonction_discriminante_deux_justes=([0-9.]+)"),
                     ("actifs", r"parametres_actifs=(\d+)"), ("alloues", r"parametres_alloues=(\d+)"), ("ms", r"ms_avant_arriere=([0-9.]+)"), ("secs", r"TOTAL_SECS (\d+)")]:
        m = re.search(pat, t); r[key] = float(m.group(1)) if m else NaN
    return r

R = {}
for a in ARMS:
    for w, s in PAIRS:
        f = next((p for p in (os.path.join(D, f"{a}_w{w}_s{s}.log"), os.path.join(D, "remote", f"{a}_w{w}_s{s}.log")) if os.path.exists(p)), None); R[a, w, s] = parse(f) if f else None
def g(a, w, s, k): return R[a, w, s].get(k, NaN) if R[a, w, s] else NaN
def get(a, k): return [g(a, w, s, k) for w, s in PAIRS]
def mean(x): x = [v for v in x if v == v]; return st.mean(x) if x else NaN
def boot(d, n=10000):
    d = [v for v in d if v == v]
    if len(d) < 2: return (NaN, NaN)
    rnd = random.Random(1); ms = sorted(st.mean(rnd.choices(d, k=len(d))) for _ in range(n)); return ms[int(.025 * n)], ms[int(.975 * n) - 1]

print("# CLOSURE/STAB — analyse préenregistrée (§4 + addendum A)\n")
print("| Bras | fini | TRAIN | VAL | TEST_STRUCT | évaluable | série critère | unité réelle | composé | composé G/D | prof. 2 | modèle constant | réponse inchangée (aléatoire) | PPV | décodabilité | composé E | composé T | actifs | s |")
print("|---|" + "---|" * 18)
ev = {}
for a in ARMS:
    p = "T" if a in SERIE_T else ""; tr = get(a, "TRAIN/COMP"); ev[a] = sum(1 for v in tr if v == v and v >= 0.90); done = sum(1 for w, s in PAIRS if R[a, w, s] and R[a, w, s]["done"])
    print(f"| {a} | {done}/6 | {f3(mean(tr))} | {f3(mean(get(a,'VAL/COMP')))} | {f3(mean(get(a,'TEST_STRUCT/COMP')))} | {ev[a]}/6 | {'entrée TREE' if p else 'E (niveau)'} | {f3(mean(get(a,p+'unite_reelle')))} | {f3(mean(get(a,p+'compose')))} | {f3(mean(get(a,p+'compose_g')))}/{f3(mean(get(a,p+'compose_d')))} | {f3(mean(get(a,p+'compose_prof2')))} | {f3(mean(get(a,'const')))} | {f3(mean(get(a,p+'aleatoire_inch')))} | {f3(mean(get(a,'ppv')))} | {f3(mean(get(a,'dec')))} | {f3(mean(get(a,'compose')))} | {f3(mean(get(a,'Tcompose')))} | {mean(get(a,'actifs')):.0f} | {mean(get(a,'secs')):.0f} |")

print("\n## Fermeture par exécution (critère §4 : TRAIN ≥ 0,90, composé ≥ 0,80, ≥ unité réelle − 0,10, ≥ constant + 0,30)\n")
print("| Bras | " + " | ".join(f"w{w}s{s}" for w, s in PAIRS) + " | fermeture | gauche/droite ≥ 0,70 | prof. 2 (secondaire) | décodable non interchangeable | verdict |"); print("|---|" + "---|" * 11)
verdF = {}
for a in ARMS:
    p = "T" if a in SERIE_T else ""; cells = []; nclos = 0; nprof = 0; ndec = 0
    for w, s in PAIRS:
        tr, c, u, k, c2, dec = g(a, w, s, "TRAIN/COMP"), g(a, w, s, p + "compose"), g(a, w, s, p + "unite_reelle"), g(a, w, s, "const"), g(a, w, s, p + "compose_prof2"), g(a, w, s, "dec")
        ok = tr == tr and tr >= 0.90 and c == c and c >= 0.80 and c >= u - 0.10 and c >= k + 0.30; nclos += ok
        nprof += (tr == tr and tr >= 0.90 and c2 == c2 and c2 >= 0.80 and c2 >= u - 0.10 and c2 >= k + 0.30)
        ndec += (dec == dec and dec >= 0.80 and c == c and c < 0.50)
        cells.append(f"{f3(c)}{'✓' if ok else ''}")
    gd = mean(get(a, p + "compose_g")) >= 0.70 and mean(get(a, p + "compose_d")) >= 0.70
    verdF[a] = "satisfaite" if nclos >= 5 and gd else "non satisfaite"
    print(f"| {a} | " + " | ".join(cells) + f" | {nclos}/6 | {'oui' if gd else 'non'} | {nprof}/6 | {ndec}/6 | **{verdF[a]}** |")

print("\n## Contrastes appariés (n = 6)\n")
print("| Contraste | mesure | moyenne | IC 95 % | paires > 0 | verdict |"); print("|---|---|---|---|---|---|")
def contrast(name, x, y, meas, rule):
    d = [p - q for p, q in zip(get(x, meas[0]), get(y, meas[1])) if p == p and q == q]; m = mean(d); lo, hi = boot(d); pos = sum(1 for v in d if v > 0)
    print(f"| {name} | {meas[0] if meas[0]==meas[1] else meas[0]+' − '+meas[1]} | {f3(m)} | [{f3(lo)} ; {f3(hi)}] | {pos}/{len(d)} | {rule(m, pos, d)} |"); return m, pos
# effet de la contrainte DF − D (série E)
plafond = sum(1 for v in get("D", "compose") if v == v and v >= 0.90) >= 5
def r_fold(m, pos, d):
    if plafond: return "plafond (D ≥ 0,90 dans ≥ 5/6) : contraste non informatif"
    return "soutenu" if m >= 0.10 and pos >= 5 else "non soutenu"
contrast("DF − D (contrainte de fermeture)", "DF", "D", ("compose", "compose"), r_fold)
for meas in ("VAL/COMP", "TEST_STRUCT/COMP"):
    contrast("DF − D (coût)", "DF", "D", (meas, meas), lambda m, pos, d: "coût déclaré (baisse > 0,03)" if m < -0.03 else "pas de coût déclaré")
# noyau stable
def r_stab(x, y):
    def f(m, pos, d):
        if ev[x] < 4 or ev[y] < 4: return "non évaluable (un bras évaluable < 4/6)"
        return "soutenu" if m >= 0.10 and pos >= 5 else ("pas de différence détectée" if abs(m) <= 0.03 else "non soutenu")
    return f
for x, y in (("SE", "D"), ("SES", "SE")):
    for meas in ("VAL/COMP", "TEST_STRUCT/COMP"): contrast(f"{x} − {y}", x, y, (meas, meas), r_stab(x, y))
contrast("SE − D (série T, rapporté)", "SE", "D", ("Tcompose", "Tcompose"), lambda m, pos, d: "(rapporté, sans critère)")
contrast("SES − D (série T, rapporté)", "SES", "D", ("Tcompose", "Tcompose"), lambda m, pos, d: "(rapporté, sans critère)")
contrast("DS − D (série E, rapporté)", "DS", "D", ("compose", "compose"), lambda m, pos, d: "(rapporté, sans critère)")
for meas in ("VAL/COMP", "TEST_STRUCT/COMP"): contrast("DS − D (rapporté)", "DS", "D", (meas, meas), lambda m, pos, d: "(rapporté, sans critère)")

print("\n## Représentations (rapportées sans critère)\n")
print("| Bras | cos même mot | cos synonymes | cos autres | contamination | sonde pente | sonde unités→TREE | subst. synonyme (2 justes) | subst. autre fonction discr. (2 justes) |"); print("|---|" + "---|" * 8)
for a in ARMS: print(f"| {a} | " + " | ".join(f3(mean(get(a, k))) for k in ("cosmm", "cossyn", "cosaut", "cont", "spente", "sondeTREE", "subsyn", "subaut")) + " |")

print("\n## Confirmation de la corrélation REP-LOC (Spearman, permutation 10 000, 30 exécutions)\n")
def rank(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[o[j + 1]] == v[o[i]]: j += 1
        for k in range(i, j + 1): r[o[k]] = (i + j) / 2
        i = j + 1
    return r
def sp(x, y):
    rx, ry = rank(x), rank(y); n = len(x); mx = sum(rx) / n; my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry)); den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** .5; return num / den if den else NaN
ts_all = [g(a, w, s, "TEST_STRUCT/COMP") for a in ARMS for w, s in PAIRS]
sd = st.pstdev([v for v in ts_all if v == v]) if len([v for v in ts_all if v == v]) > 1 else NaN
for xk, lab in (("sondeTREE", "sonde_unites_sur_TREE"), ("compose_crit", "composé (série du critère)")):
    xs, ys = [], []
    for a in ARMS:
        for w, s in PAIRS:
            xv = g(a, w, s, ("T" if a in SERIE_T else "") + "compose") if xk == "compose_crit" else g(a, w, s, xk); yv = g(a, w, s, "TEST_STRUCT/COMP")
            if xv == xv and yv == yv: xs.append(xv); ys.append(yv)
    if len(xs) < 5: print(f"- {lab} : données insuffisantes ({len(xs)})"); continue
    r = sp(xs, ys); rnd = random.Random(1); c = 0
    for _ in range(10000):
        y2 = ys[:]; rnd.shuffle(y2); c += sp(xs, y2) >= r
    p = (c + 1) / 10001
    verdict = "non évaluable (écart-type de TEST_STRUCT < 0,05)" if sd == sd and sd < 0.05 else ("confirmée" if r >= 0.50 and p < 0.05 else "non confirmée")
    print(f"- {lab} ↔ TEST_STRUCT : ρ = {f3(r)}, p = {p:.4f}, n = {len(xs)}, écart-type TEST_STRUCT = {f3(sd)} → **{verdict}**" + ("" if xk == "sondeTREE" else " (rapporté)"))
print("\n## Contrôles techniques\n")
for a in ARMS: print(f"- {a} : oracle cohérent (min) = {min([v for v in get(a,'oracle') if v == v] or [NaN])}, auto-transplantation écart max = {max([v for v in get(a,'auto') if v == v] or [NaN])}")
