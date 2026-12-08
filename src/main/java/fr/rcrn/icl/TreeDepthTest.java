package fr.rcrn.icl;

import java.util.*;

/** Contrôles techniques de TreeDepth : générateur à profondeur exacte, formes, organisations à expositions identiques, apprentissage. */
public final class TreeDepthTest {
    static int ok = 0, ko = 0;
    static void check(String n, boolean c) { System.out.println((c ? "OK   " : "FAIL ") + n); if (c) ok++; else ko++; }
    static int leaves(TreeDepth.T t, List<Integer> out) { if (t.leaf >= 0) { out.add(t.leaf); return 1; } return leaves(t.l, out) + leaves(t.r, out); }
    public static void main(String[] a) { Random r = new Random(1); boolean exactOk = true, orderOk = true; int n = 0;
        for (int K = 1; K <= 16; K++) for (int d = TreeDepth.minDepth(K); d <= K - 1 || (K == 1 && d == 0); d++) { for (int i = 0; i < 20; i++) { TreeDepth.T t = TreeDepth.exact(0, K, d, r); List<Integer> lv = new ArrayList<>(); leaves(t, lv); if (TreeDepth.depth(t) != d) exactOk = false; for (int j = 0; j < lv.size(); j++) if (lv.get(j) != j) orderOk = false; if (lv.size() != K) orderOk = false; n++; } if (K == 1) break; }
        check("profondeur exacte pour tout (K ≤ 16, d réalisable) (" + n + " arbres)", exactOk); check("feuilles dans l'ordre 0…K−1", orderOk);
        check("équilibré : profondeur minimale ; peignes : K−1", TreeDepth.depth(TreeDepth.balanced(0, 12)) == 4 && TreeDepth.depth(TreeDepth.leftComb(0, 12)) == 11 && TreeDepth.depth(TreeDepth.rightComb(0, 12)) == 11);
        check("charge bilatérale : peigne = 1, équilibré K16 = 8, K12 équilibré = 6", TreeDepth.bilat(TreeDepth.leftComb(0, 16)) == 1 && TreeDepth.bilat(TreeDepth.balanced(0, 16)) == 8 && TreeDepth.bilat(TreeDepth.balanced(0, 12)) == 6);
        TreeDepth m = new TreeDepth(17, 1); Random rd = new Random(2); boolean s8 = true, c6 = true; for (int i = 0; i < 300; i++) { if (m.draw("S8", rd).d > 3) s8 = false; TreeDepth.Item it = m.draw("C6", rd); if (it.d != it.K - 1) c6 = false; } check("S8 : profondeur ≤ 3 ; C6 : peigne (d = K−1)", s8 && c6);
        int maxR6 = 0; for (int i = 0; i < 2000; i++) maxR6 = Math.max(maxR6, m.draw("R6", rd).d); check("R6 : profondeur ≤ 5 (max " + maxR6 + ")", maxR6 <= 5);
        List<TreeDepth.Item> pool = new ArrayList<>(); for (int i = 0; i < 800; i++) pool.add(m.draw("R6", rd)); Map<String, Map<TreeDepth.Item, Integer>> cnt = new LinkedHashMap<>();
        for (String reg : new String[] { "MIX", "SEQd", "CUMd", "SEQk", "CUMk" }) { List<TreeDepth.Item> seq = TreeDepth.organize(pool, reg, 4, new Random(3)); Map<TreeDepth.Item, Integer> c = new IdentityHashMap<>(); for (TreeDepth.Item it : seq) c.merge(it, 1, Integer::sum); boolean all4 = c.size() == pool.size(); for (int v : c.values()) if (v != 4) all4 = false; check(reg + " : chaque item exactement 4 fois (" + seq.size() + ")", all4 && seq.size() == 3200);
            if (reg.equals("SEQd")) { boolean sorted = true; for (int i = 1; i < seq.size(); i++) if (seq.get(i).d < seq.get(i - 1).d) sorted = false; check("SEQd : trié par profondeur", sorted); }
            if (reg.startsWith("CUM")) { boolean byD = reg.endsWith("d"); int firstHigh = -1, lastLow = -1; int vmax = 0; for (TreeDepth.Item it : pool) vmax = Math.max(vmax, byD ? it.d : it.K); for (int i = 0; i < seq.size(); i++) { int v = byD ? seq.get(i).d : seq.get(i).K; if (v == vmax && firstHigh < 0) firstHigh = i; if (v == (byD ? 0 : 1)) lastLow = i; }
                check(reg + " : cumulatif (niveau max introduit en dernier, niveau min encore présent après)", firstHigh > seq.size() / 2 && lastLow > firstHigh); } }
        TreeDepth m2 = new TreeDepth(17, 2); Random rl = new Random(5); double l0 = 0, l1 = 0; List<TreeDepth.Item> te = new ArrayList<>(); for (int i = 0; i < 50; i++) te.add(m2.draw("R4", rl)); for (TreeDepth.Item it : te) { fr.rcrn.neural.ad.Tape.reset(); l0 += m2.loss(it).get(0, 0); } m2.trainDist("R4", 300, 2); for (TreeDepth.Item it : te) { fr.rcrn.neural.ad.Tape.reset(); l1 += m2.loss(it).get(0, 0); } check("apprentissage : la perte baisse (" + TreeDepth.f3(l0 / 50) + " → " + TreeDepth.f3(l1 / 50) + ")", l1 < l0);
        System.out.println("TOTAL ok=" + ok + " echecs=" + ko); }
}
