import sys, time; sys.path.insert(0,'.'); import world, lang, numpy as np
eid=sys.argv[1]; nohand = len(sys.argv)>2 and sys.argv[2]=='nohand'; N=int(sys.argv[3]) if len(sys.argv)>3 else 1500
tr=world.dedup(world.collect(eid,3*N,1,nohand))[:N]; te=world.dedup(world.collect(eid,3000,2,nohand))[:1000]
def slice_mask(dte):
    gk=world.gate_keys(eid); return np.array([e['click'] in gk and dte.xvalid[i] for i,e in enumerate(dte.ev)])
def slice_mask_old(dte):
    keys=[e['click'] for e in dte.ev]; import collections
    out=collections.defaultdict(set)
    for k,y in zip(keys,dte.y): out[k].add(bool(y))
    return np.array([len(out[k])==2 and dte.xvalid[i] for i,k in enumerate(keys)])
for L in ("L1",):
    t=time.time(); ds=lang.Dataset(tr,L); m=lang.induce(ds); dte=lang.Dataset(te,L); p=m.predict(dte); s=slice_mask(dte)
    print(L,'evals',m.evals,'%.1fs'%(time.time()-t),'pos',dte.y.mean().round(2),'slice n',s.sum(),'pos',dte.y[s].sum(),'balSLICE',[round(x,2) for x in lang.balanced_acc(p[s],dte.y[s])],'brierS',round(lang.brier(p[s],dte.y[s]),3))
    for st in m.stages:
      for h in st[:2]: print('   ',round(h.bits,1),h.names(),{k:round(v,2) for k,v in h.probs.items()})
