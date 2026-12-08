"""Vérification de l'agrégation de G (C4). Aucun résultat modifié : ré-agrégations diagnostiques."""
import numpy as np, sys
sys.argv=["x"]
import io, contextlib
src=open("c4_analyze.py").read().split("def vd(")[0]
exec(src)
envs=PRIM; QA=val("A",envs); QO=val("O",envs)
print("n env primaires:",len(QA))
for c in ("B3","C","F"):
    Qc=val(c,envs); ks=[k for k in QA if k in QO and k in Qc]; ks18=[k for k in ks if QO[k]-QA[k]>=.15]
    g=[(Qc[k]-QA[k])/(QO[k]-QA[k]) for k in ks18]
    a=lambda S:(np.mean([Qc[k] for k in S])-np.mean([QA[k] for k in S]))/(np.mean([QO[k] for k in S])-np.mean([QA[k] for k in S]))
    print(c,"moyenne des ratios (n=%d, préenregistré): %.3f | ratio des moyennes sur ces %d env: %.3f | ratio des moyennes sur les %d env: %.3f"%(len(ks18),np.mean(g),len(ks18),a(ks18),len(ks),a(ks)))
    print("   ratios min/med/max",min(g),np.median(g),max(g))
