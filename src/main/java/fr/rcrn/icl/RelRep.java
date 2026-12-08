package fr.rcrn.icl;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — Réplication du rejeu (REP-01 ; PREREGISTRATION_V21_REP01.md). Chaîne P3 de 4 acquisitions successives : IDENT → REL_ID → NONID_D1 → NONID_E1 (cellules d'entraînement non-ID de E1), Transformer plat de référence, budget de mises à jour IDENTIQUE
 * pour toutes les conditions (1 500 pas par étape, aucun arrêt anticipé). Conditions : E0F aucune protection ; R rejeu (tampon de `perTask` expériences par tâche passée, fraction `frac` du lot, `distinct` expériences distinctes dupliquées pour atteindre perTask :
 * diversité réduite à nombre stocké constant) ; J plafond conjoint (accès à toutes les données passées : mélange uniforme des tâches vues). Mesures : exactitude des 4 tâches (test 800) après chaque étape, premier pas où la nouvelle tâche atteint 0,97 sur l'ensemble d'arrêt
 * (contrôle toutes les 160 pas), exemples neufs consommés, expériences stockées/distinctes/cellules couvertes, relectures, secondes. Rejeu et Consolidation (EWC) sont indépendants (aucune combinaison ici).
 */
public final class RelRep {
    static RelEwc.Task task(String n) {
        if (!n.equals("NONID_E1")) return RelEwc.task(n);
        RelEwc.Task t = new RelEwc.Task(); t.name = n; List<int[]> cs = new ArrayList<>(); for (int[] c : RelMem.cells(0, false)) if (c[1] != RelComp.ID) cs.add(c); t.src = r -> { int[] c = cs.get(r.nextInt(cs.size())); return RelComp2.fromInst(RelComp.gen(r, c[0], c[1]), false); };
        Random a = new Random(1000 + n.hashCode()), b = new Random(2000 + n.hashCode()); for (int i = 0; i < 400; i++) t.stopEval.add(t.src.next(a)); for (int i = 0; i < 800; i++) t.test.add(t.src.next(b)); return t;
    }
    static final String[] CHAIN = { "IDENT", "REL_ID", "NONID_D1", "NONID_E1" };
    public static void main(String[] a) {
        String cond = a[0]; long seed = Long.parseLong(a[1]); int perTask = Integer.parseInt(a[2]); double frac = Double.parseDouble(a[3]); int distinct = Integer.parseInt(a[4]); int steps = a.length > 5 ? Integer.parseInt(a[5]) : 1500; int batch = 32;
        RelEwc.Task[] ts = new RelEwc.Task[4]; for (int i = 0; i < 4; i++) ts[i] = task(CHAIN[i]); RelComp2.M m = new RelComp2.FlatM(64, 3, 128, seed * 7919 + 13); Random r = new Random(seed * 104729L + 23); Replay rp = new Replay(perTask); long t0 = System.nanoTime();
        System.out.printf("REP cond=%s seed=%d perTask=%d frac=%.2f distinct=%d steps=%d params=%d%n", cond, seed, perTask, frac, distinct, steps, m.params());
        for (int s = 0; s < 4; s++) {
            long ts0 = System.nanoTime(); int firstOk = -1, newEx = 0; int nrep = cond.equals("R") && !rp.isEmpty() ? (int) Math.round(frac * batch) : 0; List<RelEwc.Task> seen = new ArrayList<>(Arrays.asList(ts).subList(0, s + 1));
            for (int st = 0; st < steps; st++) {
                m.ps.zeroGrad(); double l = 1e-3 * Math.min(1.0, (st + 1) / 100.0);
                for (int b = 0; b < batch; b++) { RelComp2.Ex e; if (cond.equals("J")) e = seen.get(r.nextInt(seen.size())).src.next(r); else if (b < nrep) e = rp.sample(r); else { e = ts[s].src.next(r); newEx++; } Tape.reset(); Tape.backward(Ops.crossEntropyRows(m.logits(e.tok), new int[] { e.target })); }
                m.ps.scaleGrad(1.0 / batch); m.ps.clipGlobalNorm(1.0); if (!m.ps.allFinite()) throw new IllegalStateException("non fini"); m.ps.adamStep(l);
                if (firstOk < 0 && (st + 1) % 160 == 0 && RelComp2.accEx(m, ts[s].stopEval) >= 0.97) firstOk = (st + 1) * batch; }
            double[] acc = RelEwc.accs(m, ts); System.out.printf("STAGE %d task=%s updates=%d newExamples=%d firstMasteredAtExamples=%d acc=%s secs=%.0f %s%n", s, CHAIN[s], steps, newEx, firstOk, RelEwc.fmt(acc), (System.nanoTime() - ts0) / 1e9, rp.stats());
            if (cond.equals("R") && s < 3) { List<RelComp2.Ex> cand = RelEwc.draw(ts[s], Math.max(perTask, 1), 91 + s * 7 + seed); if (distinct > 0 && distinct < perTask) { List<RelComp2.Ex> d = new ArrayList<>(); for (int i = 0; i < perTask; i++) d.add(cand.get(i % distinct)); cand = d; } rp.addTask(CHAIN[s], cand); }
        }
        System.out.printf("TOTAL secs=%.0f stockage_doubles=%d relectures=%d%n", (System.nanoTime() - t0) / 1e9, rp.storedDoubles(), rp.replayed);
    }
}
