import re,glob,collections,statistics as st,sys
R=collections.defaultdict(list)
def f(x): return float(x.replace(',','.'))
for p in sorted(glob.glob('abs03/P3c/*.log')):
    name=p.split('/')[-1][:-4]; lab,seed=name.rsplit('_s',1); d={}
    for l in open(p,errors='replace'):
        m=re.match(r'ACC_K (.*)',l)
        if m:
            for k,v in re.findall(r'K(\d)=(\S+?)\(',m[1]): d['K'+k]=f(v)
        m=re.match(r'COMP_RETENUES K3=(\S+) K4=(\S+)',l)
        if m: d['H3']=f(m[1]); d['H4']=f(m[2])
        m=re.match(r'PERMUTATION_ADJACENTE K=(\d) n=\d+ suit_nouvelle_reponse=(\S+) inertie=(\S+)',l)
        if m: d['P'+m[1]]=f(m[2]); d['I'+m[1]]=f(m[3])
        m=re.match(r'EQUIV_COMPOSITION K=(\d) n=\d+ meme_prediction=(\S+)',l)
        if m: d['EC'+m[1]]=f(m[2])
        m=re.match(r'Z_COSINUS produit_egal=(\S+) produit_different=(\S+)',l)
        if m: d['ZE']=f(m[1]); d['ZD']=f(m[2])
        m=re.match(r'PROBE_IDENTITE_FONCTIONNELLE=(\S+)',l)
        if m: d['probe']=f(m[1])
        m=re.match(r'PARAMS (\d+)',l)
        if m: d['par']=int(m[1])
    R[lab].append((int(seed),d))
keys=['K1','K2','K3','K4','K6','K8','H3','P4','P6','I6','EC3','EC6','probe']
print('cond','n','par',*keys,'mins(K6,K8)',sep='\t')
for lab in sorted(R, key=lambda x:(x.split('_')[1],x.split('_')[2],x.split('_')[0])):
    L=R[lab]; row=[]
    for k in keys:
        v=[d[k] for _,d in L if k in d]; row.append('%.2f'%st.mean(v) if v else '-')
    mn=[min(d.get('K6',0),d.get('K8',0)) for _,d in L]
    print(lab,len(L),L[0][1].get('par','-'),*row,'%.2f'%min(mn),sep='\t')
