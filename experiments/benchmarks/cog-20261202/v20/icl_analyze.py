"""Analyse préenregistrée d'ICL-01a. Entrée : répertoire de fichiers eval_<modèle>_<graine>.jsonl. Unité statistique : initialisation du modèle (graine d'entraînement) ; bootstrap à deux niveaux (graines puis instances d'évaluation), 10 000 réplications, graine 2001."""
import json, sys, glob, os, collections, numpy as np, warnings; warnings.filterwarnings("ignore")
rng = np.random.default_rng(2001); D = sys.argv[1]
recs = collections.defaultdict(list)
for fn in sorted(glob.glob(os.path.join(D, "eval_*.jsonl"))):
    for l in open(fn):
        r = json.loads(l); recs[(r["model"], r["seed"], r["cond"], r["k"] if r["cond"] in ("adapt", "adapt_masked") else None)].append(r)
models = sorted({k[0] for k in recs}); seeds = {m: sorted({k[1] for k in recs if k[0] == m}) for m in models}
def mat(model, cond, k=None, fams=None):
    """matrice [graines × instances] de succès (0/1) pour les instances de familles fams."""
    rows = []
    for s in seeds[model]:
        rr = sorted(recs.get((model, s, cond, k), []), key=lambda r: r["inst"]); rows.append([r["ok"] for r in rr if fams is None or r["fam"] in fams])
    return np.array(rows, float) if rows and all(len(x) == len(rows[0]) for x in rows) else None
TRAIN = (0, 1, 2); F4 = (3,); F12 = (4,)
def boot(fn, n=10000):
    out = []
    for _ in range(n): out.append(fn())
    return float(np.mean(out)), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))
def diff(ma, mb):
    """ma, mb : matrices graines×instances (mêmes instances) ; différence de moyennes, bootstrap graines puis instances."""
    if ma is None or mb is None: return (float("nan"),) * 3
    S, N = ma.shape
    def f():
        si = rng.integers(0, S, S); ii = rng.integers(0, N, N); return ma[np.ix_(si, ii)].mean() - mb[np.ix_(si, ii)].mean()
    return boot(f)
def one(m):
    if m is None: return (float("nan"),) * 3
    S, N = m.shape
    def f():
        si = rng.integers(0, S, S); ii = rng.integers(0, N, N); return m[np.ix_(si, ii)].mean()
    return boot(f)
fm = lambda t: "%.3f [%.3f ; %.3f]" % t
out = {}
def crit(nm, v, ok): out[nm] = bool(ok); print("   -> %-82s %s %s" % (nm, "OK" if ok else "NON", v))
print("modèles :", {m: len(seeds[m]) for m in models}, "(initialisations)")
print("\n== Succès en boucle fermée à poids figés (moyenne [IC95 % graines×instances]) ; instances de familles d'entraînement (F1–F3, 120) / mécanisme tenu à part F4 (40) / composition F12 (40) :")
conds = ["absent", "rel", "irrelevant", "randompol", "incompat", "perm", "masked", "alt_env_true", "alt_env_alt", "k1", "k2", "k4"]
for m in models:
    print("  modèle", m)
    for c in conds:
        if mat(m, c) is None: continue
        print("     %-13s F1–F3 %s | F4 %s | F12 %s" % (c, fm(one(mat(m, c, None, TRAIN))), fm(one(mat(m, c, None, F4))), fm(one(mat(m, c, None, F12)))))
print("\n== Validité : borne du modèle sans information d'instance (audit : 0,395 sur F1–F3) ; B absent :", fm(one(mat("B", "absent", None, TRAIN))) if "B" in models else "n/a")
if "B" in models: crit("Validité : B (sans contexte) ≤ 0,45 sur F1–F3", "", one(mat("B", "absent", None, TRAIN))[0] <= .45)
verdict = {}
for m in [x for x in models if x != "B"]:
    print("\n== Critères ICL-01a pour le modèle", m)
    rel, ab, ir = mat(m, "rel", None, TRAIN), mat(m, "absent", None, TRAIN), mat(m, "irrelevant", None, TRAIN)
    a = diff(rel, ab); crit("%s (i) rel − absent ≥ +0,30 et borne basse > 0" % m, fm(a), a[0] >= .30 and a[1] > 0)
    b = diff(rel, ir); crit("%s (ii) rel − irrelevant ≥ +0,30 et borne basse > 0" % m, fm(b), b[0] >= .30 and b[1] > 0)
    c = diff(mat(m, "alt_env_alt", None, TRAIN), mat(m, "alt_env_true", None, TRAIN)); crit("%s (iii) comportement qui suit le contexte : alt_env_alt − alt_env_true ≥ +0,30" % m, fm(c), c[0] >= .30 and c[1] > 0)
    d1 = diff(mat(m, "k1", None, TRAIN), ab); d2 = diff(mat(m, "k4", None, TRAIN), mat(m, "k1", None, TRAIN)); crit("%s (iv) courbe selon k : (k1 − k0) ≥ +0,30 (borne basse > 0) et pas de dégradation > 0,15 de k1 à k4" % m, "k1−k0 %s ; k4−k1 %s" % (fm(d1), fm(d2)), d1[0] >= .30 and d1[1] > 0 and d2[0] >= -.15)
    e = diff(mat(m, "rel", None, F4), mat(m, "absent", None, F4)); print("   %s (vi) mécanisme tenu à part F4 : rel − absent %s ; composition F12 : %s" % (m, fm(e), fm(diff(mat(m, "rel", None, F12), mat(m, "absent", None, F12)))))
    crit("%s (vi) F4 : rel − absent ≥ +0,15 et borne basse > 0" % m, fm(e), e[0] >= .15 and e[1] > 0)
    print("   %s sensibilité : incompat − rel %s ; perm − rel %s ; masked − rel %s ; randompol − rel %s" % (m, fm(diff(mat(m, "incompat", None, TRAIN), rel)), fm(diff(mat(m, "perm", None, TRAIN), rel)), fm(diff(mat(m, "masked", None, TRAIN), rel)), fm(diff(mat(m, "randompol", None, TRAIN), rel))))
    verdict[m] = all(out[k] for k in out if k.startswith(m + " (") and "(vi)" not in k)
# adaptation à partir des échecs
print("\n== Apprentissage à partir des échecs (tentatives successives, historique propre du modèle, contexte initial vide) :")
for m in [x for x in models if x != "B"]:
    for lab in ("adapt", "adapt_masked"):
        succ = []
        for att in range(4):
            mm = mat(m, lab, att, None); succ.append(one(mm)[0] if mm is not None else float("nan"))
        rep = []; 
        for att in range(1, 4):
            rows = [r for s in seeds[m] for r in recs.get((m, s, lab, att), []) if r["prevfail"] == 1]; rep.append(np.mean([r["repeat"] for r in rows]) if rows else float("nan"))
        print("   %-5s %-13s succès par tentative 1..4 : %s ; répétition de la première action après échec (tentatives 2..4) : %s" % (m, lab, [round(x, 3) for x in succ], [round(x, 3) for x in rep]))
    a2 = mat(m, "adapt", 3, None); b2 = mat(m, "adapt_masked", 3, None); g = diff(a2, b2)
    if a2 is not None: crit("%s adaptation : tentative 4 non masquée − masquée ≥ +0,15 (conséquences utilisées)" % m, fm(g), g[0] >= .15 and g[1] > 0)
print("\nICL-01a démontré (critères (i)–(iv) simultanément) :", {m: v for m, v in verdict.items()})
