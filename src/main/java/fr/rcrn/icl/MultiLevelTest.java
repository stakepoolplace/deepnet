package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;

import java.util.*;

/** Contrôles techniques de l'interface multiniveau : forme, niveau 1 intact, objectif propre du niveau 2, accord mesuré, cohérence optionnelle. */
public final class MultiLevelTest {
    static int ok = 0, ko = 0;
    static void check(String n, boolean c) { System.out.println((c ? "OK   " : "FAIL ") + n); if (c) ok++; else ko++; }
    public static void main(String[] a) { long lex = 61; Seg05 W = new Seg05(lex); Seg08 s = new Seg08(W); Seg05.Model m = s.build(1, lex, 900, 60); MultiLevel.SegLower lo = new MultiLevel.SegLower(W, m); MultiLevel ml = new MultiLevel(1);
        int[] L = Seg05.letters(W.trainable(W.w.gen(new Random(3), 0, 3, 3))); Tape.reset(); MultiLevel.Out o = ml.forward(lo, 2, L); check("forme : états du niveau 2 = 1 + nombre d'unités (" + o.C.r + " = 1 + " + o.units.length + "), D = " + o.C.c, o.C.r == o.units.length + 1 && o.C.c == AbsNet.D);
        boolean allValid = true; for (int u : o.units) if (!lo.validated(u)) allValid = false; check("entrées = unités validées (actives) du niveau 1", allValid);
        double[] u0 = m.U.E.v.clone(); List<double[]> o0 = m.psO.snapshot(); double l0 = 0, l1 = 0; Random rt = new Random(7); List<int[]> te = new ArrayList<>(); List<Integer> tx = new ArrayList<>(); for (int i = 0; i < 40; i++) { te.add(Seg05.letters(W.trainable(W.w.gen(rt, 0, 1, 4)))); tx.add(rt.nextInt(6)); }
        for (int i = 0; i < 40; i++) { Tape.reset(); l0 += ml.loss(lo, W, tx.get(i), te.get(i)).get(0, 0); } ml.train(lo, W, 150, 5); for (int i = 0; i < 40; i++) { Tape.reset(); l1 += ml.loss(lo, W, tx.get(i), te.get(i)).get(0, 0); }
        boolean intact = Arrays.equals(u0, m.U.E.v); List<double[]> o1 = m.psO.snapshot(); for (int k = 0; k < o0.size(); k++) if (!Arrays.equals(o0.get(k), o1.get(k))) intact = false; check("niveau 1 intact après entraînement du niveau 2 (vecteurs détachés, magasins séparés)", intact);
        check("objectif propre du niveau 2 : la perte baisse (" + Seg05.f3(l0 / 40) + " → " + Seg05.f3(l1 / 40) + ")", l1 < l0);
        double[] ag = ml.agreement(lo, W, m, 100, 9); check("accord mesuré : niveau 2 " + Seg05.f3(ag[0]) + " / TREE " + Seg05.f3(ag[1]) + " / accord " + Seg05.f3(ag[2]), ag[0] >= 0 && ag[0] <= 1 && ag[2] >= 0);
        ml.consistency = true; ml.train(lo, W, 20, 6); check("cohérence avec TREE (optionnelle) : le niveau 1 reste intact", Arrays.equals(u0, m.U.E.v));
        System.out.println("TOTAL ok=" + ok + " echecs=" + ko); }
}
