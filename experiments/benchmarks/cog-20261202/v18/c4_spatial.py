"""v18 C4 / §9 : économie expressive du langage spatial — ANALYSE DE REPRÉSENTABILITÉ SEULEMENT (sans induction ; le gain d'induction n'est pas mesuré). Pour la zone occupée par la main (entités à y ≥ 54 dans les trames),
nombre de littéraux/règles nécessaires, précision et rappel, selon la primitive spatiale. La zone de main n'est jamais donnée à un agent : c'est le concept que l'instrument cherche à représenter."""
import sys, os, glob, pickle, collections
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import c3env, c2lib
D = os.environ["C2DATA"]; ents = []
for p in sorted(glob.glob(D + "/*.pkl"))[:28]:
    d = pickle.load(open(p, "rb"))
    for ev in d["train"][11][:400]:
        for x in ev["P2"]["before"] if "P2" in ev else ev["P1"]["before"]: ents.append((x["x"], x["y"], x["w"], x["h"], x["y"] >= 54))
A = np.array(ents, float); hand = A[:, 4] == 1; print("entités : %d dont main : %d" % (len(A), hand.sum()))
def pr(pred): tp = (pred & hand).sum(); return tp / max(1, pred.sum()), tp / max(1, hand.sum())
def best_consts(vals):
    """plus petit ensemble de constantes dont l'union a une précision 1 ; nombre de constantes et rappel"""
    S = sorted(set(vals[hand])); bad = {v for v in S if (~hand & (vals == v)).any()}; return len(S), sorted(S), len(bad)
for name, v in (("y (coin haut)", A[:, 1]), ("y + h (bord bas)", A[:, 1] + A[:, 3]), ("y + h/2 (centre)", A[:, 1] + A[:, 3] / 2)):
    n, S, bad = best_consts(v); print("égalité de constantes sur %-18s : %d constantes (%s), dont %d partagées avec des entités hors main (précision < 1)" % (name, n, S[:6], bad))
for name, v in (("y", A[:, 1]), ("y + h/2", A[:, 1] + A[:, 3] / 2)):
    c = min(v[hand]); p, r = pr(v >= c); print("seuil ≥ sur %-8s (≥ %.1f) : 1 littéral ; précision %.3f rappel %.3f" % (name, c, p, r)); lo, hi = min(v[hand]), max(v[hand]); p, r = pr((v >= lo) & (v <= hi)); print("intervalle [%.1f ; %.1f] sur %-8s : 1 littéral ; précision %.3f rappel %.3f" % (lo, hi, name, p, r))
p, r = pr(A[:, 1] < 54); print("seuil < (seul disponible en L1) : le complément de la main (y < 54) a précision %.3f rappel %.3f pour la zone de main : non exprimable sans négation" % (p, r))
print("x de la main (colonnes) :", sorted(set(A[hand, 0]))[:8], "→ constantes nécessaires :", len(set(A[hand, 0])))
