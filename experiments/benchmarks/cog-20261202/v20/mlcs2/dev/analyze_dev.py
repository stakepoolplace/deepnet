#!/usr/bin/env python3
# Résumé de la phase de développement S2 (addendum A1) : courbes d'exactitude, maîtrise, diagnostics et sondes par point.
import re, glob, os
D = os.path.dirname(os.path.abspath(__file__))
for f in sorted(glob.glob(os.path.join(D, 'devS2_*.log'))):
    t = open(f).read(); name = os.path.basename(f)[:-4]
    hdr = re.search(r'MLCS2 .*', t); m = re.search(r'MAITRISE stable=(-?\d+) premiere=(-?\d+) secs=(\d+)', t)
    print('=' * 100); print(name, '|', hdr.group(0) if hdr else '')
    print('maîtrise :', 'en cours' if not m else f"stable={m.group(1)} première={m.group(2)} durée={int(m.group(3))/3600:.2f} h")
    acc = re.findall(r'ACC upd=(\d+) (.*?) perte=([\d.]+)', t)
    if acc:
        best = {}
        for u, s, l in acc:
            for k, v in re.findall(r'(S\d+)=([\d.]+)', s): best[k] = max(best.get(k, 0), float(v))
        print('dernière évaluation :', acc[-1][0], acc[-1][1], 'perte', acc[-1][2], '| meilleures :', ' '.join(f'{k}={v:.3f}' for k, v in best.items()))
    blocks = re.split(r'(?=DIAG upd=)', t)[1:]
    for b in blocks:
        lines = b.strip().split('\n')
        print(' ', lines[0])
        for l in lines[1:6]:
            if l.startswith('SONDE'): print('    ', l)
