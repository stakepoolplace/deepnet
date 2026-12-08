package fr.rcrn.icl;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.io.*;
import java.util.*;

/** Contrôles techniques de ReplayDistill (cibles constantes, pertes, échantillonnage priorisé borné, stratification, coûts). Sortie : repdist/selftest-repdist.txt. */
final class RelDistTest {
    static final StringBuilder LOG = new StringBuilder(); static int fails = 0;
    static void chk(String m, boolean ok) { LOG.append(ok ? "PASS " : "FAIL ").append(m).append('\n'); System.out.println((ok ? "PASS " : "FAIL ") + m); if (!ok) fails++; }
    public static void main(String[] a) throws Exception {
        RelEwc.Task t = RelEwc.task("IDENT"); ReplayDistill.DNet m = new ReplayDistill.DNet(32, 2, 64, 3); Random r = new Random(1);
        List<RelComp2.Ex> pool = RelEwc.draw(t, 600, 5);
        // entraînement bref pour des logits non triviaux
        for (int st = 0; st < 60; st++) { m.ps.zeroGrad(); for (int b = 0; b < 16; b++) { RelComp2.Ex e = t.src.next(r); Tape.reset(); Tape.backward(Ops.crossEntropyRows(m.logits(e.tok), new int[] { e.target })); } m.ps.scaleGrad(1.0 / 16); m.ps.clipGlobalNorm(1.0); m.ps.adamStep(1e-3); }
        ReplayDistill rp = new ReplayDistill(ReplayDistill.Strat.UNIFORM, 0.5); rp.addTask("T", pool, 100, m, true, true);
        chk("stockage : logits (V) et état (d) conservés avec chaque expérience", rp.items.stream().allMatch(i -> i.logits != null && i.logits.length == Rel.VOCAB && i.hidden != null && i.hidden.length == 32));
        ReplayDistill.Item it = rp.items.get(0); double[] z0 = it.logits.clone(), h0 = it.hidden.clone();
        Tape.reset(); Mat l0 = ReplayDistill.loss(m, it, 0, 1.0, 1.0); chk("distillation : perte ≈ 0 quand le modèle n'a pas changé (" + String.format("%.2e", l0.scalar()) + ")", l0.scalar() < 1e-12);
        // perturber le modèle : perte > 0, cibles inchangées, gradient non nul
        m.ps.zeroGrad(); for (int st = 0; st < 30; st++) { m.ps.zeroGrad(); RelComp2.Ex e = t.src.next(r); Tape.reset(); Tape.backward(Ops.crossEntropyRows(m.logits(e.tok), new int[] { 3 - 0 > 0 ? Rel.FAIL : Rel.OK })); m.ps.clipGlobalNorm(1.0); m.ps.adamStep(5e-3); }
        m.ps.zeroGrad(); Tape.reset(); Mat l1 = ReplayDistill.loss(m, it, 0, 1.0, 1.0); double v1 = l1.scalar(); Tape.backward(l1);
        chk("distillation : perte > 0 après changement du modèle (" + String.format("%.3e", v1) + "), gradient non nul " + String.format("%.2e", m.ps.gradNorm()), v1 > 1e-9 && m.ps.gradNorm() > 0);
        chk("cibles constantes : tableaux stockés inchangés après entraînement", Arrays.equals(z0, it.logits) && Arrays.equals(h0, it.hidden));
        m.ps.zeroGrad(); Tape.reset(); Tape.backward(ReplayDistill.loss(m, it, 0, 1.0, 0)); double gl = m.ps.gradNorm(); m.ps.zeroGrad(); Tape.reset(); Tape.backward(ReplayDistill.loss(m, it, 0, 0, 1.0)); double gh = m.ps.gradNorm();
        chk("les deux distillations (logits / état) produisent chacune un gradient (" + String.format("%.2e", gl) + ", " + String.format("%.2e", gh) + ")", gl > 0 && gh > 0);
        chk("coût de stockage compté (jetons+étiquette+logits+état)", rp.storedDoubles() == rp.items.stream().mapToLong(i -> i.ex.tok.length + 1 + Rel.VOCAB + 32).sum());
        // priorisé : plancher ε ; aucune exclusion ; la plus grande erreur ne domine pas
        ReplayDistill pp = new ReplayDistill(ReplayDistill.Strat.PRIORITY, 0.5); pp.addTask("T", pool, 100, m, false, false); pp.items.get(0).err = 1.0; for (int i = 1; i < 100; i++) pp.items.get(i).err = 0.0; double[] p = pp.probabilities(); double mn = 1, mx = 0, sum = 0; for (double x : p) { mn = Math.min(mn, x); mx = Math.max(mx, x); sum += x; }
        chk("priorisé : probabilités normalisées, plancher ≥ ε/N (" + String.format("%.4f", mn) + " ≥ 0.005), maximum borné (" + String.format("%.3f", mx) + " < 0.6)", Math.abs(sum - 1) < 1e-9 && mn >= 0.5 / 100 - 1e-12 && mx < 0.6);
        int[] cnt = new int[100]; for (int i = 0; i < 40000; i++) cnt[pp.items.indexOf(pp.sample(r))]++; int zero = 0; for (int c : cnt) if (c == 0) zero++; chk("priorisé : aucune expérience jamais rejouée (0 exclue sur 40000 tirages ; observé " + zero + ")", zero == 0);
        // diversifié : couverture des cellules
        List<RelComp2.Ex> big = RelEwc.draw(RelRep.task("NONID_E1"), 1200, 9); ReplayDistill dv = new ReplayDistill(ReplayDistill.Strat.DIVERSE, 0.5); dv.addTask("N", big, 60, m, false, false); ReplayDistill un = new ReplayDistill(ReplayDistill.Strat.UNIFORM, 0.5); un.addTask("N", big, 60, m, false, false);
        int[] dc = new int[18]; for (ReplayDistill.Item i : dv.items) dc[i.cell]++; int dmin = 99, dmax = 0; for (int c : dc) if (c > 0) { dmin = Math.min(dmin, c); dmax = Math.max(dmax, c); }
        chk("diversifié : stratification par cellule (écart max−min ≤ 1 ; cellules " + dv.cellsCovered() + " vs uniforme " + un.cellsCovered() + ")", dmax - dmin <= 1 && dv.cellsCovered() >= un.cellsCovered());
        // tâche IDENT_REV : étiquette inversée exactement
        RelEwc.Task rv = RelDist.rev(); RelEwc.Task id = RelEwc.task("IDENT"); Random q1 = new Random(5), q2 = new Random(5); boolean ok = true; for (int i = 0; i < 200; i++) { RelComp2.Ex x = rv.src.next(q1), y = id.src.next(q2); ok &= Arrays.equals(x.tok, y.tok) && x.target != y.target; } chk("IDENT_REV : mêmes entrées, étiquettes exactement inversées", ok);
        // retrait des expériences d'une tâche (correction)
        rp.items.removeIf(i -> i.task.equals("T")); chk("retrait des expériences d'une tâche déclarée erronée", rp.isEmpty());
        String res = fails == 0 ? "SELFTEST_REPDIST_OK" : "SELFTEST_REPDIST_ECHEC " + fails; LOG.append(res).append('\n'); System.out.println(res);
        new File("/home/eric/git/deepnet/experiments/benchmarks/cog-20261202/v20/repdist").mkdirs(); try (PrintWriter w = new PrintWriter("/home/eric/git/deepnet/experiments/benchmarks/cog-20261202/v20/repdist/selftest-repdist.txt")) { w.print(LOG); }
    }
}
