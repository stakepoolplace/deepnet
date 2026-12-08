import re,glob,statistics as st,sys
def ev(t):
    d={}
    d['vrais']=int(re.search(r'BIBLIOTHEQUE candidats_actifs=(\d+) vrais_mots_actifs=(\d+)',t)[2]); d['cand']=int(re.search(r'BIBLIOTHEQUE candidats_actifs=(\d+)',t)[1])
    m=re.search(r'DECOUPAGE F1_frontieres=(\S+) unites/mots=(\S+)',t); d['F1'],d['um']=float(m[1]),float(m[2])
    d['T3b']=float(re.search(r'T3_BUDGET8 reussite=(\S+)',t)[1]); m=re.search(r'SUBSTITUTION meme_effet_inchange=(\S+) ressemblant_effet_different_correct=(\S+)',t); d['subS'],d['subL']=float(m[1]),float(m[2])
    for K,a,g,e in re.findall(r' K(\d+)=([\d.]+)/([\d.]+)/([\d.]+)',re.search(r'ACC_K_EXACT.*',t)[0]): d['K'+K]=(float(a),float(g),float(e))
    d['K14']=st.mean(d['K%d'%k][0] for k in (1,2,3,4)); m=re.search(r'PROFONDEUR_ARBRE profondeur<=4=(\S+) 5-6=(\S+) >=7=(\S+)',t); d['p4'],d['p56'],d['p7']=map(float,m.groups())
    return d
mode=sys.argv[1]
if mode=='seg05':
    R={}
    for p in sorted(glob.glob('seg05/P1/*.log')):
        t=open(p).read()
        if 'TOTAL_SECS' not in t: continue
        n=p.split('/')[-1][:-4]; c='_'.join(n.split('_')[:2]); u='_'.join(n.split('_')[2:]); d=ev(t)
        m=re.search(r'K2 avant=(\S+) apres=(\S+)',t); d['nr']=float(m[2]); m=re.search(r'requetes_experiences_reorganisation=(\d+)',t); d['expq']=int(m[1]); d['secs']=int(re.search(r'secs_entrainement=(\d+)',t)[1])
        d['dropValid']=sum(int(x) for x in re.findall(r'^RONDE .*deja_valides (\d+)',t,re.M))
        m=re.search(r'CHANGEMENT_MONDE .*K3_avant_adaptation=(\S+) K3_apres=(\S+) \| unites_non_touchees: conservees=(\d+)/(\d+) fonctionnellement_correctes=(\d+) \| unites_touchees: conservees=(\d+)/(\d+) correctes_si_conservees=(\d+) \| T3_BUDGET8=(\S+)',t)
        d['wc']=m.groups(); R.setdefault(c,{})[u]=d
    keys=['vrais','cand','F1','um','T3b','K14','subS','nr','p4','p56','p7','expq','dropValid','secs']
    print('| cond_unité | '+' | '.join(keys)+' | K8 a/g | changement monde (K3 av→ap ; non touchées conservées/n, correctes ; touchées conservées/n, correctes) |'); print('|'+'---|'*(len(keys)+3))
    for c in ['STAT_single','STAT_iter','STAT_reorg','RAND_single','RAND_iter','RAND_reorg']:
        for u in sorted(R.get(c,{})):
            d=R[c][u]; w=d['wc']; print(f"| {c}_{u} | "+' | '.join(str(round(d[k],3)) if isinstance(d[k],float) else str(d[k]) for k in keys)+f" | {d['K8'][0]:.2f}/{d['K8'][1]:.2f} | {w[0]}→{w[1]} ; {w[2]}/{w[3]}, {w[4]} ; {w[5]}/{w[6]}, {w[7]} |")
    def cmp(a,b,k):
        us=sorted(set(R[a])&set(R[b])); A=[R[a][u][k] for u in us]; B=[R[b][u][k] for u in us]; return us,A,B
    us,A,B=cmp('RAND_reorg','RAND_single','vrais'); _,TA,TB=cmp('RAND_reorg','RAND_single','T3b')
    r1=all(a-b>=3 for a,b in zip(A,B)) and st.mean(TA)-st.mean(TB)>=0.15 and min(TA)>max(TB)
    print(f"\nR1 RAND_reorg vs RAND_single : vrais mots {A} vs {B} ; T3b {TA} vs {TB} (Δ {st.mean(TA)-st.mean(TB):+.3f}) → {'satisfait' if r1 else 'non satisfait'}")
    _,TA,TB=cmp('STAT_reorg','STAT_single','T3b'); _,KA,KB=cmp('STAT_reorg','STAT_single','K14'); r2=all(a>=b-0.03 for a,b in zip(TA,TB)) and all(a>=b-0.03 for a,b in zip(KA,KB))
    print(f"R2 STAT_reorg vs STAT_single : T3b {TA} vs {TB} ; K1-4 {[round(x,3) for x in KA]} vs {[round(x,3) for x in KB]} → {'satisfait' if r2 else 'non satisfait'}")
    for s in ['STAT','RAND']:
        _,TA,TB=cmp(s+'_iter',s+'_single','T3b'); print(f"R3 {s}_iter vs {s}_single : T3b {TA} vs {TB} Δ {st.mean(TA)-st.mean(TB):+.3f} sep {min(TA)>max(TB)} → {'satisfait' if st.mean(TA)-st.mean(TB)>=0.10 and min(TA)>max(TB) else 'non satisfait'}")
    print("R4 (reorg) : non touchées correctes conservées / touchées conservées-correctes ou abandonnées — voir tableau (calcul ci-dessous)")
    for c in ['STAT_reorg','RAND_reorg','STAT_iter','STAT_single']:
        for u in sorted(R.get(c,{})):
            w=list(map(lambda x: float(x) if '.' in x else int(x), R[c][u]['wc'])); kept_ok=w[4]; n_unt=w[3]; t_kept=w[5]; t_n=w[6]; t_ok=w[7]
            print(f"  {c}_{u}: non touchées correctes et conservées {kept_ok}/{n_unt} ; touchées : conservées {t_kept}/{t_n} dont correctes {t_ok}, abandonnées {t_n-t_kept} → (correctes+abandonnées)/n = {(t_ok+t_n-t_kept)/max(1,t_n):.2f}")
else:
    R={}
    for p in sorted(glob.glob('devseg/*.log')):
        t=open(p).read()
        if 'TOTAL_SECS' not in t: continue
        n=p.split('/')[-1][:-4]; L,D=n.split('_')[:2]; u='_'.join(n.split('_')[2:]); d=ev(t); d['secs']=int(re.search(r'secs_entrainement=(\d+)',t)[1]); d['gen']=(d['K8'][0]+d['K10'][0])/2; R.setdefault(L,{}).setdefault(D,{})[u]=d
    for L in ['S2','S4']:
        print(f"\n### {L}\n| régime | K8+K10 aléatoire (moy) | K8 a/g/e | K10 a/g/e | K6 | K1-4 | prof ≤4 / 5-6 / ≥7 | T3b | F1 | vrais | secs |"); print('|'+'---|'*11)
        for D in ['D0','D1','D2','D3']:
            ds=list(R[L][D].values()); m=lambda k: st.mean(d[k] for d in ds); mt=lambda k,i: st.mean(d[k][i] for d in ds)
            print(f"| {D} | {m('gen'):.3f} | {mt('K8',0):.2f}/{mt('K8',1):.2f}/{mt('K8',2):.2f} | {mt('K10',0):.2f}/{mt('K10',1):.2f}/{mt('K10',2):.2f} | {mt('K6',0):.2f} | {m('K14'):.3f} | {m('p4'):.2f}/{m('p56'):.2f}/{m('p7'):.2f} | {m('T3b'):.3f} | {m('F1'):.3f} | {m('vrais'):.1f} | {m('secs'):.0f} |")
        for D in ['D1','D2','D3']:
            us=sorted(set(R[L][D])&set(R[L]['D0'])); dif=[R[L][D][u]['gen']-R[L]['D0'][u]['gen'] for u in us]; pos=sum(x>0 for x in dif)
            s=f"{L} {D}−D0 généralisation K8/K10 : Δ moyen {st.mean(dif):+.3f}, positifs {pos}/{len(us)} → {'satisfait' if st.mean(dif)>=0.05 and pos>=5 else 'non satisfait'}"
            if L=='S2': dt=[R[L][D][u]['T3b']-R[L]['D0'][u]['T3b'] for u in us]; dv=[R[L][D][u]['vrais']-R[L]['D0'][u]['vrais'] for u in us]; s+=f" | T3b Δ {st.mean(dt):+.3f} ({sum(x>0 for x in dt)}/{len(us)}) → {'satisfait' if st.mean(dt)>=0.05 and sum(x>0 for x in dt)>=5 else 'non satisfait'} | vrais mots Δ {st.mean(dv):+.2f}"
            dp=[R[L][D][u]['p7']-R[L]['D0'][u]['p7'] for u in us]; s+=f" | prof≥7 Δ {st.mean(dp):+.3f}"
            print(s)
