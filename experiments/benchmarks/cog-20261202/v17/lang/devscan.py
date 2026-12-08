import sys, time, collections; sys.path.insert(0,'.'); import world, lang, numpy as np
def slice_mask(dte):
    out=collections.defaultdict(set)
    for e,y in zip(dte.ev,dte.y): out[e['click']].add(bool(y))
    return np.array([len(out[e['click']])==2 and dte.xvalid[i] for i,e in enumerate(dte.ev)])
nohand = sys.argv[1]=='nohand'
for eid in sys.argv[2:]:
    tr=world.collect(eid,1500,1,nohand); te=world.collect(eid,1500,2,nohand); row=[eid]
    for L in ("L0","L1"):
        ds=lang.Dataset(tr,L); m=lang.induce(ds); dte=lang.Dataset(te,L); p=m.predict(dte); s=slice_mask(dte)
        b=lang.balanced_acc(p[s],dte.y[s])[0] if s.sum() and dte.y[s].sum() else float('nan')
        row.append("%s %.2f/%.3f"%(L,b,lang.brier(p[s],dte.y[s]) if s.sum() else float('nan')))
    print(*row, "slice",s.sum(),dte.y[s].sum(),flush=True)
