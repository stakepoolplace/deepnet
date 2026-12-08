"""POST-HOC (diagnostique, non préenregistré) : pourquoi la règle fonctionnellement correcte n'est-elle générée que dans 44 % des mondes eq ? On évalue directement [eq(T,T), cY(y,57)] (et la variante cY(y,56)) sur les mêmes flux (graines 601–636)."""
import sys; sys.path.insert(0, '.')
import numpy as np, c5ap as A, lang as L
from lang import mdl_of, Hyp
rows = []
for sd in range(601, 637):
    T = A.TS[sd % 3]; w, ev = A.stream("eq", T, sd); cds, states = A.build_states(w); correct = A.make_correct(cds, states)
    ds = L.Dataset(ev, "L1"); ds.build(); by = {l["name"]: l for l in ds.lits}; res = {"seed": sd, "T": T, "n_pos": int(ds.y.sum())}
    for hz in (57, 56):
        nm = [("eq", T, T), ("cY", "y", hz)]
        if all(n in by for n in nm):
            b, p, bd = mdl_of(ds, [by[n] for n in nm]); res["bits%d" % hz] = round(b, 1); res["correct%d" % hz] = correct(Hyp([by[n] for n in nm], b, p, bd))
    root = mdl_of(ds, [])[0]; res["root"] = round(root, 1); rows.append(res)
import json
ok = [r for r in rows if r.get("correct57") or r.get("correct56")]
print("règle [eq(T) ∧ zone de main] fonctionnellement correcte : %d / %d mondes ; présente comme littéraux : %d" % (len(ok), len(rows), sum(1 for r in rows if "bits57" in r or "bits56" in r)))
print("compressive (bits < règle nulle) quand correcte : %d / %d ; positifs de porte observés quand correcte : %.1f ; quand non correcte : %.1f" % (sum(1 for r in ok if min(r.get("bits57", 1e9), r.get("bits56", 1e9)) < r["root"]), len(ok), np.mean([r["n_pos"] for r in ok]), np.mean([r["n_pos"] for r in rows if r not in ok])))
for T in ("col", "shpr", "ori"): print(T, sum(1 for r in ok if r["T"] == T), "/", sum(1 for r in rows if r["T"] == T))
