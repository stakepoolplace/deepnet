package fr.rcrn.icl;

import java.util.*;

/** Contrôles techniques d'AcqExt3 : expositions identiques entre ordres, SEQ strict, CUM cumulatif, ensembles d'évaluation séparés, coûts comptés. */
public final class AcqExt3Test {
    static int ok = 0, ko = 0;
    static void check(String n, boolean c) { System.out.println((c ? "OK   " : "FAIL ") + n); if (c) ok++; else ko++; }
    public static void main(String[] a) { long world = Long.parseLong(a.length > 0 ? a[0] : "44"); AcqExt3 z = new AcqExt3(world); int NS = AcqExt2.NS; Map<String, Integer> stageOf = new HashMap<>(); for (int s = 0; s < NS; s++) for (int[] y : z.x.stages.get(s)) stageOf.put(Arrays.toString(y), s);
        for (String o : new String[] { "MIX", "SEQ", "CUM" }) { List<int[]> seq = z.organize(o, new Random(3)); Map<String, Integer> c = new HashMap<>(); for (int[] y : seq) c.merge(Arrays.toString(y), 1, Integer::sum); boolean allE = c.size() == z.x.enriched.size(); for (int v : c.values()) if (v != AcqExt3.E) allE = false; check(o + " : chaque expérience exactement E=" + AcqExt3.E + " fois (" + seq.size() + ")", allE && seq.size() == z.x.enriched.size() * AcqExt3.E);
            if (o.equals("SEQ")) { boolean sorted = true; for (int i = 1; i < seq.size(); i++) if (stageOf.get(Arrays.toString(seq.get(i))) < stageOf.get(Arrays.toString(seq.get(i - 1)))) sorted = false; check("SEQ : strictement par étape", sorted); }
            if (o.equals("CUM")) { int[] sz = z.lastStageSizes; int lastStart = seq.size() - sz[NS - 1]; Set<Integer> inLast = new HashSet<>(); for (int i = lastStart; i < seq.size(); i++) inLast.add(stageOf.get(Arrays.toString(seq.get(i)))); boolean late = true; for (int i = 0; i < lastStart; i++) if (stageOf.get(Arrays.toString(seq.get(i))) == NS - 1) late = false;
                check("CUM : la dernière étape contient des expériences de toutes les étapes " + inLast + ", l'étape 5 n'apparaît qu'à la fin", inLast.size() == NS && late); int[] b = z.boundaries(sz, 16); check("CUM : frontières croissantes, dernière = total " + Arrays.toString(b), b[NS - 1] == (int) Math.ceil(seq.size() / 16.0) && b[0] < b[1]); } }
        AcqExt.Net n = new AcqExt.Net(1); double h = z.accH(n, 50, 1), k = z.accSet(n, 50, 2, 2), m = z.accSet(n, 50, 3, 0), mc = z.accSet(n, 50, 4, 1); check("ensembles d'évaluation non vides (H, résultat connu, mixtes, plusieurs c)", !Double.isNaN(h) && !Double.isNaN(k) && !Double.isNaN(m) && !Double.isNaN(mc));
        boolean disjoint = true; for (int p : z.x.H) if (z.knownProducts.contains(p)) disjoint = false; check("produits connus et H disjoints (H absent de l'entraînement, y compris intermédiaires)", disjoint);
        List<int[]> seq = z.organize("CUM", new Random(4)).subList(0, 160); List<int[]> buf = new ArrayList<>(); z.w.trainOld(n, 20, 1, buf); long[] cost = new long[5]; z.trainSeq(n, seq, true, buf, 5, new int[] { 3, 6, 8, 9, 10 }, "TEST", cost); check("coûts comptés (10 maj, 160 nouvelles, 160 anciennes rejouées)", cost[0] == 10 && cost[1] == 160 && cost[2] == 160);
        System.out.println("TOTAL ok=" + ok + " echecs=" + ko); }
}
