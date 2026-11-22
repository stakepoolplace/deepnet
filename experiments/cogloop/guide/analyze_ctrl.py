import csv,collections,statistics as st
for s in ('VAL_CAL','VAL_ID'):
    rows=list(csv.DictReader(open(f'results/ctrl_{s}.csv'),delimiter=';'))
    by=collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows: by[r['agent']][int(r['modele'])].append(r)
    print('==',s)
    for a,m in by.items():
        rates=[sum(x['succes']=='1' for x in v)/len(v) for v in m.values()]
        ev=statistics_ev=sum(int(x['evals']) for v in m.values() for x in v)/sum(len(v) for v in m.values())
        mx=max(int(x['evals']) for v in m.values() for x in v)
        extra=''
        if a=='NOIDLE': extra=' overrides/ep=%.1f'%(sum(int(x['overrides']) for v in m.values() for x in v)/sum(len(v) for v in m.values()))
        print(f"{a:16s} modeles={len(rates):2d} succes moyen={st.mean(rates):.3f} sd={st.pstdev(rates) if len(rates)>1 else 0:.3f} min={min(rates):.3f} max={max(rates):.3f} evals/ep={ev:.1f} max={mx}{extra}")
    # apparie NOIDLE vs POLICY par modele
    if 'NOIDLE' in by:
        d=[sum(x['succes']=='1' for x in by['NOIDLE'][k])-sum(x['succes']=='1' for x in by['POLICY'][k]) for k in by['NOIDLE']]
        n=len(by['NOIDLE'][1])
        print('NOIDLE-POLICY par modele (episodes):',d,'modeles ou NOIDLE>POLICY:',sum(x>0 for x in d),'/',len(d))
