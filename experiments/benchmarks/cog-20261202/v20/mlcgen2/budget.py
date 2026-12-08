import re,glob,math,sys
res={}
for p in sorted(glob.glob('mlcgen2/dev/*.log')+glob.glob('mlcgen2/dev_local/*.log')):
    if 'interrompu' in p: continue
    t=open(p).read(); m=re.search(r'MAITRISE stable=(-?\d+) premiere=(-?\d+)',t)
    if not m: continue
    _,pos,obj,f=p.split('/')[-1][:-4].split('_'); res[(pos,obj,f)]=int(m.group(1))
for obj in ['M0','M3']:
    v=[(k,s) for k,s in res.items() if k[1]==obj]; ok=[s for k,s in v if s>0]
    if len(v)<9: print(obj,'incomplet',len(v)); continue
    if len(ok)<6: B=12000; note='limite par l apprentissage (%d/9 maitrisent)'%len(ok)
    else: B=min(12000,max(1500,int(math.ceil(1.5*max(ok)/500.0)*500))); note='%d/9 maitrisent, max %d'%(len(ok),max(ok))
    print(f"{obj}: B={B} ({note}) ; detail {sorted(v)}")
