#!/usr/bin/env python3
"""Analyse REP-DIST-01 (lecture seule des journaux). Usage : analyze_repdist.py <dossier> [...]"""
import re, sys, glob, os, statistics as st
def parse_acc(s):
    inner = s[s.index('[')+1:s.index(']')]
    toks = inner.split(',')
    if all('.' in t for t in toks): return [float(t) for t in toks]
    if len(toks) % 2 == 0: return [float(toks[i] + '.' + toks[i+1]) for i in range(0, len(toks), 2)]
    return [float(t.replace(',', '.')) for t in toks]
def num(s): return float(s.replace(',', '.'))
def load(f):
    stages = []; total = None
    for line in open(f, encoding='utf-8', errors='replace'):
        if line.startswith('STAGE'):
            m = re.search(r'STAGE (\d+) task=(\S+) updates=(\d+) newExamples=(\d+) firstMasteredAtExamples=(\S+) acc=(\[[^\]]*\]) secs=(\d+) stored=(\d+) doubles=(\d+) replayed=(\d+)', line)
            if m: stages.append(dict(i=int(m[1]), task=m[2], new=int(m[4]), fm=m[5], acc=parse_acc(m[6]), secs=int(m[7]), stored=int(m[8]), doubles=int(m[9]), replayed=int(m[10])))
        if line.startswith('TOTAL'): total = line.strip()
    return stages, total
def main():
    for d in sys.argv[1:]:
        rows = {}
        for f in sorted(glob.glob(os.path.join(d, '*.log'))):
            name = os.path.basename(f)[:-4]; cond, seed, c = name.split('_'); stages, total = load(f)
            if not stages or total is None: rows.setdefault(cond, []).append(None); continue
            rows.setdefault(cond, []).append((seed, stages))
        print('==', d)
        print('cond  n  retention(A,B,C moy.)  par graine | plasticité (nouvelle tâche ≥0,97 dernière acc par étape) | doubles stockés | relectures | secondes')
        for cond in sorted(rows):
            L = [r for r in rows[cond] if r]
            if not L: print(cond, 'aucune exécution terminée'); continue
            ret = []; plas = []; dbl = []; sec = []; rep = []
            for seed, stages in L:
                last = stages[-1]; k = len(last['acc'])
                if last['task'] == 'IDENT_REV': ident_rev = last['acc']; old = last['acc'][:3]
                else: old = last['acc'][:3]
                ret.append(sum(old) / len(old)); p = 0
                for s in stages:
                    a = s['acc']; idx = min(s['i'], len(a) - 1)
                    if a[idx] >= 0.97: p += 1
                plas.append(p / len(stages)); dbl.append(last['doubles']); sec.append(sum(s['secs'] for s in stages)); rep.append(last['replayed'])
            print(f"{cond:5s} {len(L)}  {st.mean(ret):.3f} [{', '.join(f'{x:.3f}' for x in ret)}] | plast {st.mean(plas):.2f} | {int(st.mean(dbl))} | {int(st.mean(rep))} | {int(st.mean(sec))}")
        for cond in sorted(rows):
            for r in rows[cond]:
                if r and r[1][-1]['task'] == 'IDENT_REV': print('IDENT_REV', cond, r[0], 'acc finale', r[1][-1]['acc'], 'IDENT_REV maîtrisée à', r[1][-1]['fm'])
main()
