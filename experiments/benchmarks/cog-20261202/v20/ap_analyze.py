"""Analyse d'ICL-01a′ (anti-copie). Entrée : répertoire de fichiers eval_<modèle>_<graine>.jsonl. Unité : initialisation du modèle ; bootstrap à deux niveaux (graines puis paires/cas), 10 000 réplications, graine 2002."""
import json, sys, glob, os, collections, numpy as np, warnings; warnings.filterwarnings("ignore")
rng = np.random.default_rng(2002); D = sys.argv[1]
R = collections.defaultdict(list)
for fn in sorted(glob.glob(os.path.join(D, "eval_*.jsonl"))):
    for l in open(fn):
        r = json.loads(l); R[(r["model"], r["seed"])].append(r)
models = sorted({k[0] for k in R}); seeds = {m: sorted({k[1] for k in R if k[0] == m}) for m in models}
f = lambda t: "%.3f [%.3f ; %.3f]" % t
def unit_vals(m, cat, held, cond, key="ok", pair_stat=None):
    """par graine : vecteur sur les unités (cas, ou paires pour pair_stat)."""
    out = []
    for s in seeds[m]:
        rows = [r for r in R[(m, s)] if r["cat"] == cat and r["cond"] == cond and (held is None or r["held"] == held)]
        if pair_stat is None: out.append([r[key] for r in rows])
        else:
            by = collections.defaultdict(dict)
            for r in rows: by[r["pair"]][r["member"]] = r
            out.append([pair_stat(v[0], v[1]) for k, v in sorted(by.items()) if 0 in v and 1 in v])
    n = min(len(x) for x in out) if out else 0
    return np.array([x[:n] for x in out], float) if n else None
def ci2(M, B=10000):
    if M is None: return (float("nan"),) * 3
    S, N = M.shape; v = []
    for _ in range(B): si = rng.integers(0, S, S); ii = rng.integers(0, N, N); v.append(M[np.ix_(si, ii)].mean())
    return float(M.mean()), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
def d2(A, Bm, B=10000):
    if A is None or Bm is None: return (float("nan"),) * 3
    n = min(A.shape[1], Bm.shape[1]); A, Bm = A[:, :n], Bm[:, :n]; S, N = A.shape; v = []
    for _ in range(B): si = rng.integers(0, S, S); ii = rng.integers(0, N, N); v.append(A[np.ix_(si, ii)].mean() - Bm[np.ix_(si, ii)].mean())
    return float(np.mean(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
print("modèles :", {m: len(seeds[m]) for m in models})
conds = ["full", "absent", "noEvents", "noEnd", "actionsOnly", "swapEnd", "partner", "irrelevant"]
for m in models:
    print("\n== modèle", m)
    for cat, held in (("A", None), ("C", 0), ("C", 1), ("Cp", None), ("E", None)):
        row = []
        for c in conds:
            M = unit_vals(m, cat, held, c)
            if M is not None: row.append("%s %s" % (c, f(ci2(M))))
        print("  %-3s%s : %s" % (cat, "" if held is None else ("*" if held else " "), " | ".join(row)))
    for cat, held in (("C", 0), ("C", 1)):
        dif = unit_vals(m, cat, held, "full", pair_stat=lambda a, b: float(a["first"] != b["first"])); pf = unit_vals(m, cat, held, "partner", key="okpartner"); po = unit_vals(m, cat, held, "partner")
        print("  C%s décisions différentes sur les paires contrefactuelles %s ; contexte du partenaire : succès dans le monde du partenaire %s / dans son propre monde %s" % ("*" if held else " ", f(ci2(dif)), f(ci2(pf)), f(ci2(po))))
    inv = unit_vals(m, "Cp", None, "full", pair_stat=lambda a, b: float(a["first"] == b["first"])); print("  Cp invariance : même première action sous actions de contexte différentes %s" % f(ci2(inv)))

# ---------- critères préenregistrés (ICL-01a′), si un fichier de références est fourni en 2e argument ----------
if len(sys.argv) > 2:
    refs = {}
    for l in open(sys.argv[2]):
        p = l.rstrip("\n").split("\t")
        if len(p) >= 9 and p[0] in ("A", "C", "C*", "Cp", "Cp*", "E", "E*") and p[1].isdigit(): refs[p[0]] = [float(x) for x in p[2:9]]
    cp = {k: max(v[0], v[1]) for k, v in refs.items()}      # meilleure copie sans lecture des conséquences (dernière / première)
    print("\n== Références (même jeu d'instances) : copie sans lecture des conséquences (max dernière/première) :", {k: round(v, 3) for k, v in cp.items()}, "| copie qui lit le marqueur de succès (autonome) = 1,0 en C ; EXPERT (oracle) = 1,0")
    out = {}
    def crit(nm, v, ok): out[nm] = bool(ok); print("   -> %-100s %s %s" % (nm, "OK" if ok else "NON", v))
    for m in [x for x in models if x != "B"]:
        print("\n== Critères ICL-01a′ pour", m)
        full = unit_vals(m, "C", 0, "full"); ao = unit_vals(m, "C", 0, "actionsOnly"); fh = unit_vals(m, "C", 1, "full")
        a = ci2(full); crit("%s (a) C : succès contexte complet ≥ copie sans conséquences + 0,25 (borne basse > cette copie)" % m, f(a), a[0] >= cp["C"] + .25 and a[1] > cp["C"])
        b = d2(full, ao); crit("%s (b) C : complet − actions seules ≥ +0,30 (borne basse > 0)" % m, f(b), b[0] >= .30 and b[1] > 0)
        pf = ci2(unit_vals(m, "C", 0, "partner", key="okpartner")); po = ci2(unit_vals(m, "C", 0, "partner")); crit("%s (c) contexte du partenaire : succès dans le monde du partenaire ≥ 0,60 et dans son propre monde ≤ 0,40" % m, "%s / %s" % (f(pf), f(po)), pf[0] >= .60 and po[0] <= .40)
        dd = ci2(unit_vals(m, "C", 0, "full", pair_stat=lambda x, y: float(x["first"] != y["first"]))); crit("%s (d) décisions différentes sur les paires contrefactuelles ≥ 0,70" % m, f(dd), dd[0] >= .70)
        iv = ci2(unit_vals(m, "Cp", None, "full", pair_stat=lambda x, y: float(x["first"] == y["first"]))); crit("%s (e) invariance (mêmes conséquences, actions différentes) : même première action ≥ 0,70" % m, f(iv), iv[0] >= .70)
        g = ci2(fh); crit("%s (g) mécanisme tenu à part (C*) : succès ≥ copie sans conséquences + 0,15 (borne basse > cette copie)" % m, f(g), g[0] >= cp["C*"] + .15 and g[1] > cp["C*"])
        e = ci2(unit_vals(m, "E", None, "full")); print("   %s E (ambigu ; plafond exhaustif ≈ 0,27–0,4 selon l'échantillon ; réponse correcte ≠ preuve de compréhension) : %s" % (m, f(e)))
        print("   %s A (copie suffisante) : %s" % (m, f(ci2(unit_vals(m, "A", None, "full")))))
        out_m = all(v for k, v in out.items() if k.startswith(m + " ("))
        print("   %s : COMPRÉHENSION FONCTIONNELLE ÉLÉMENTAIRE étayée ((a),(b),(c),(d),(e),(g) tous satisfaits) : %s" % (m, out_m))
