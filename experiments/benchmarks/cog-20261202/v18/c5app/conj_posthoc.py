"""C5a″ §9 (données PILOTES seulement, diagnostique) : pourquoi aucune hypothèse correcte n'est-elle générée dans le monde à lampe (conj) ?"""
import sys; sys.path.insert(0, '.'); sys.path.insert(0, '../c5ap')
import numpy as np, c5ap as A, lang as L, vs_conj as V
from lang import body_true
for sd in (501, 502, 503, 504):
    T = A.TS[sd % 3]; w, ev = A.stream("conj", T, sd); cds, states = A.build_states(w); lk = w.lamp_key()
    ds = L.Dataset(ev, "L1"); ds.build(); y = ds.y; lamp_rows = np.array([e["click"] == lk for e in ev]); gate_rows = np.array([e["click"] in w.gate_keys() for e in ev])
    print(sd, T, "positifs:", int(y.sum()), "dont lampe", int((y & lamp_rows).sum()), "dont ouvertures de porte", int((y & gate_rows).sum()), "| ouvertures avec lampe allumée avant:", sum(1 for e in ev if e["click"] in w.gate_keys() and e["after"] != e["before"]))
    tn = {l["name"]: l for l in cds.lits}; gr = np.concatenate([s["rows"][s["gate"]] for s in states]); gt = np.concatenate([s["truth"][s["gate"]] for s in states])
    for tag, ign in (("VS avec la lampe dans l'étiquette", None), ("VS en ignorant les clics lampe (instrument)", lk)):
        rules, info, _ = V.vs_mine(ev, sd, ignore_click=ign); good = 0
        for r in rules:
            try: lt = [tn[n] for n in r["names"]]
            except KeyError: continue
            if (body_true(cds, lt)[gr] == gt).all(): good += 1
        print("   %-44s P=%d règles cohérentes=%d correctes=%d (candidats littéraux %s)" % (tag, info["P"], info["n_rules"], good, info.get("n_cand_lits")))
