"""C5a′ : tests cognitifs FAM (registre-niveau, instruments externes). Usage : python3 c5ap_fam.py <sortie.json> <graine_min> <graine_max>."""
import sys, os, json, copy, random
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "c5ap")); sys.path.insert(0, os.path.join(HERE, "..", "c5"))
import numpy as np
import c5ap as A, hyp6 as H6, lang as L, world5 as W5
def argmax_action(reg, cds, st, scheme):
    D1, _, Df, _ = H6.disagree(reg, cds, scheme); d = (Df if scheme == "flat" else D1)[st["rows"]]; mx = d.max()
    return (tuple(np.where(d >= mx - 1e-12)[0]) if mx > 1e-12 else ()), float(mx)
def job(sd):
    T = A.TS[sd % 3]; res = {"seed": sd, "T": T}
    w, ev = A.stream("eq", T, sd); cds, states = A.build_states(w); correct = A.make_correct(cds, states); reg = H6.mine6(ev, sd, audit_fn=correct)
    avail = [st for st in states if st["dis"].any()]
    # FAM-01/06 : duplication de variantes (copies logiquement équivalentes) d'une famille, K=20 ; la famille dupliquée est (a) la meilleure, (b) la dernière. 
    out = {}
    for tag, pick in (("best", 0), ("worst", -1)):
        if len(reg.fams) < 2: continue
        r2 = copy.copy(reg); r2.fams = [dict(f, vars=list(f["vars"])) for f in reg.fams]; f = r2.fams[pick]; f["vars"] = f["vars"] + [dict(f["vars"][0]) for _ in range(20)]
        for sc in ("flat", "fam", "famcx"):
            ch = 0; dd = []; tot = 0
            for st in avail:
                a0, m0 = argmax_action(reg, cds, st, sc); a1, m1 = argmax_action(r2, cds, st, sc); tot += 1; ch += int(a0 != a1); dd.append(abs(m1 - m0))
            wf0 = H6.weights(reg, sc); wf1 = H6.weights(r2, sc)
            out[f"{tag}_{sc}"] = {"action_changed": ch / max(1, tot), "maxD_shift": float(np.mean(dd)) if dd else float("nan"), "n_states": tot}
    res["FAM01_06"] = out
    # FAM-12 : ordre de génération (graine de mélange différente) et renommage d'attributs (échange des valeurs col <-> ori sur toutes les entités)
    reg2 = H6.mine6(ev, sd + 97, audit_fn=correct); same = []; 
    for st in avail:
        a0, _ = argmax_action(reg, cds, st, "famcx"); a1, _ = argmax_action(reg2, cds, st, "famcx"); same.append(a0 == a1)
    res["FAM12_order"] = {"same_top_action": float(np.mean(same)) if same else float("nan"), "retained_same": any(correct(v["h"]) for f in reg.fams for v in f["vars"]) == any(correct(v["h"]) for f in reg2.fams for v in f["vars"]), "same_cores": set(map(str, [f["core"] for f in reg.fams])) == set(map(str, [f["core"] for f in reg2.fams]))}
    def swap(e):
        e = dict(e); e["before"] = [dict(x, col=x["ori"], ori=x["col"]) for x in e["before"]]; e["after"] = [dict(x, col=x["ori"], ori=x["col"]) for x in e["after"]]; return e
    evp = [swap(e) for e in ev]; cdsp = L.Dataset([swap(e) for e in cds.ev], "L1"); cdsp.build(); regp = H6.mine6(evp, sd, shuffle=True)
    same = []
    for st in avail:
        a0, _ = argmax_action(reg, cds, st, "famcx"); D1, _, _, _ = H6.disagree(regp, cdsp, "famcx"); d = D1[st["rows"]]; mx = d.max(); a1 = tuple(np.where(d >= mx - 1e-12)[0]) if mx > 1e-12 else (); same.append(a0 == a1)
    res["FAM12_rename"] = {"same_top_action": float(np.mean(same)) if same else float("nan")}
    regL = H6.mine6(ev, sd, perturb=True); res["leak_identical"] = [(sorted(map(str, f['core'])), round(f['bits'], 6)) for f in reg.fams] == [(sorted(map(str, f['core'])), round(f['bits'], 6)) for f in regL.fams]
    # FAM-02/03/04 : propriétés du regroupement (sur le registre hyp6)
    res["FAM02_03_04"] = {"n_fam": len(reg.fams), "fams_same_ext": int(len(reg.fams) - len({f["ext_best"] for f in reg.fams})), "variants_distinct_kept": int(sum(len(f["vars"]) > 1 for f in reg.fams)), "n_models": int(sum(len(f["vars"]) for f in reg.fams)), "n_in_delta": reg.info.get("n_in_delta", 0), "n_fam_all": reg.info.get("n_fam_all", 0)}
    # FAM-10 : révision après intervention (action de plus fort désaccord, exécutée dans le monde réel)
    if avail:
        st = avail[0]; a0, m0 = argmax_action(reg, cds, st, "famcx")
        if a0:
            key = [x["key"] for x in w.render()][a0[0]] if False else None
            w.reset(); w.hand = st["hand"]; stt = w.render(); key = stt[a0[0]]["key"]; env = W5.Env(w); env.life = 9000; evn = env.step(key); ev2 = ev + [dict(evn, life=9000)]
            before_true = any(correct(v["h"]) for f in reg.fams for v in f["vars"]); reg3 = H6.mine6(ev2, sd + 1, audit_fn=correct); after_true = any(correct(v["h"]) for f in reg3.fams for v in f["vars"])
            res["FAM10"] = {"executed": True, "was_discriminating": bool(w.dissoc(key)) if False else bool(evn["_dissoc"]), "true_before": before_true, "true_after": after_true, "n_fam_before": len(reg.fams), "n_fam_after": len(reg3.fams), "outcome_open": bool(evn["after"] != evn["before"])}
    return res
if __name__ == "__main__":
    from multiprocessing import Pool
    out, s0, s1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    with Pool(8) as p: rows = p.map(job, range(s0, s1 + 1))
    json.dump(rows, open(out, "w"), default=str); print("ok", len(rows))
