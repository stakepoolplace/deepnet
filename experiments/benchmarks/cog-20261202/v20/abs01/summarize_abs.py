import re,glob,sys,statistics as st
def val(s): return float(s.replace(',','.'))
rows={}
for f in sorted(glob.glob(sys.argv[1]+'/*.log')):
    n=f.split('/')[-1][:-4]; d={}
    for l in open(f,errors='replace'):
        m=re.match(r'ACC IID=(\S+) COMP=(\S+) LONG=(\S+) LOOK=(\S+)',l)
        if m: d.update(IID=val(m[1]),COMP=val(m[2]),LONG=val(m[3]),LOOK=val(m[4]))
        m=re.match(r'L0_ACC_LETTRE_SUIVANTE=(\S+)',l)
        if m: d['L0']=val(m[1])
        m=re.match(r'VARIANTES_EQUIVALENTES meme_prediction=(\S+)',l)
        if m: d['VAR']=val(m[1])
        m=re.match(r'PERMUTATION_ADJACENTE strict=(\d+) suit_nouvelle_reponse=(\S+) inertie=(\S+)',l)
        if m: d['PERM']=val(m[2]); d['PERMin']=val(m[3])
        m=re.match(r'PREDICTION_CONCEPT top1_dans_sequence=(\S+)',l)
        if m: d['PC']=val(m[1])
        m=re.match(r'CONCEPT_IDENTITE_motif_par_centroide=(\S+).*cos_variante_equivalente=(\S+) cos_motifs_differents=(\S+)',l)
        if m: d['CID']=val(m[1]); d['cosEq']=val(m[2]); d['cosDiff']=val(m[3])
    if 'IID' in d: rows[n]=d
keys=['IID','COMP','LONG','LOOK','L0','PC','CID','VAR','PERM','PERMin','cosEq','cosDiff']
print('run',*keys,sep='\t')
for n,d in rows.items(): print(n,*[('%.3f'%d[k]) if k in d else '-' for k in keys],sep='\t')
