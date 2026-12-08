package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;

import java.util.*;

/** Contrôles techniques d'AcqExt2 : H tenu à part (sous-mots), contenu identique entre ordres, expositions du curriculum, parties figées inchangées, comptes de rejeu. */
public final class AcqExt2Test {
    static int ok = 0, ko = 0;
    static void check(String n, boolean c) { System.out.println((c ? "OK   " : "FAIL ") + n); if (c) ok++; else ko++; }
    static double[] snap(ParamStore ps) { int n = 0; for (Param p : ps.all()) n += p.v.length; double[] o = new double[n]; int k = 0; for (Param p : ps.all()) for (double x : p.v) o[k++] = x; return o; }
    static double[] snapPrefix(ParamStore ps, String pre) { List<Double> l = new ArrayList<>(); for (Param p : ps.all()) if (p.name.startsWith(pre)) for (double x : p.v) l.add(x); return l.stream().mapToDouble(d -> d).toArray(); }
    public static void main(String[] a) { for (long wd : new long[] { 11, 22, 33 }) { AcqExt2 x = new AcqExt2(wd);
            boolean all = true; for (int[] y : x.enriched) if (!x.avoidsH(y)) all = false; for (int[] y : x.a0pool) if (!x.avoidsH(y)) all = false; check("monde " + wd + " : aucune expérience d'acquisition n'a de sous-mot à produit dans H", all);
            check("monde " + wd + " : c ∉ H, H ⊂ nouvelles, 1 ≤ |H| ≤ 4 (" + x.H.size() + ")", !x.H.contains(x.w.G[2]) && x.H.size() >= 1 && Collections.disjoint(x.H, x.w.old));
            check("monde " + wd + " : c identifiable dès l'étape 1 (1 candidat cohérent)", x.w.consistentCandidates(x.stages.get(0)) == 1);
            boolean reach = !Double.isNaN(x.novel(new AcqExt.Net(1), 20, 5, 0)); check("monde " + wd + " : mots d'évaluation inédits (produit ∈ H) générables", reach); }
        AcqExt2 x = new AcqExt2(11);
        int U = 3000; AcqExt2.Src cu = x.curriculum(U), ra = x.random(x.enriched); Map<String, Integer> cc = new HashMap<>(), cr = new HashMap<>(); Random r1 = new Random(1), r2 = new Random(2);
        for (int st = 0; st < U; st++) for (int b = 0; b < 16; b++) { cc.merge(Arrays.toString(cu.draw(r1, st)), 1, Integer::sum); cr.merge(Arrays.toString(ra.draw(r2, st)), 1, Integer::sum); }
        Set<String> en = new HashSet<>(); for (int[] y : x.enriched) en.add(Arrays.toString(y)); check("curriculum et aléatoire : même ensemble d'expériences (" + cc.size() + " / " + cr.size() + " / " + en.size() + ")", cc.keySet().equals(en) && cr.keySet().equals(en));
        double mc = cc.values().stream().mapToInt(i -> i).average().orElse(0), mr = cr.values().stream().mapToInt(i -> i).average().orElse(0); check("expositions moyennes par expérience égales (" + mc + " vs " + mr + ")", Math.abs(mc - mr) < 1e-9);
        int s0first = 0; Random r3 = new Random(4); for (int b = 0; b < 100; b++) { int[] y = cu.draw(r3, 0); for (int[] z : x.stages.get(0)) if (Arrays.equals(y, z)) { s0first++; break; } } check("curriculum : début = étape 1", s0first == 100);
        AcqExt.Net base = new AcqExt.Net(1); List<int[]> buf = new ArrayList<>(); x.w.trainOld(base, 30, 1, buf); if (buf.isEmpty()) buf.add(new int[] { 0, 1 });
        { AcqExt.Net n = new AcqExt.Net(1); n.copyFrom(base); double[] c0 = snap(n.psC), h0 = snap(n.psH); double[] e0 = snap(n.psE); AcqExt2.Cost k = x.train(n, AcqExt2.P("Ec"), ra, true, buf, 20, 3); double[] e1 = snap(n.psE);
            boolean abSame = true; for (int i = 0; i < 2 * AcqExt.D; i++) if (e0[i] != e1[i]) abSame = false; boolean cMoved = false; for (int i = 2 * AcqExt.D; i < 3 * AcqExt.D; i++) if (e0[i] != e1[i]) cMoved = true;
            check("I_E : opérateur et lecture inchangés, a/b inchangés, c modifié", Arrays.equals(c0, snap(n.psC)) && Arrays.equals(h0, snap(n.psH)) && abSame && cMoved); check("comptes : 16 nouvelles + 16 rejouées par mise à jour", k.newEx == 320 && k.oldEx == 320); check("paramètres mis à jour I_E = D", k.params == AcqExt.D); }
        { AcqExt.Net n = new AcqExt.Net(1); n.copyFrom(base); double[] l1 = snapPrefix(n.psC, "cmp.l1"), l2 = snapPrefix(n.psC, "cmp.l2"), h0 = snap(n.psH); x.train(n, AcqExt2.P("Ec", "C1"), ra, false, buf, 20, 3); check("I_EC1 : couche 2 et lecture inchangées, couche 1 modifiée", Arrays.equals(l2, snapPrefix(n.psC, "cmp.l2")) && !Arrays.equals(l1, snapPrefix(n.psC, "cmp.l1")) && Arrays.equals(h0, snap(n.psH))); }
        { AcqExt.Net n = new AcqExt.Net(1); n.copyFrom(base); AcqExt2.Cost k = x.train(n, AcqExt2.P("Eall", "C1", "C2", "H"), ra, false, buf, 5, 3); check("sans rejeu : 0 ancienne rejouée", k.oldEx == 0 && k.newEx == 80); }
        System.out.println("TOTAL ok=" + ok + " echecs=" + ko); }
}
