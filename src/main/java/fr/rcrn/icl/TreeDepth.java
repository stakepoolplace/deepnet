package fr.rcrn.icl;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — TREE-DEPTH (PREREGISTRATION_V21_TREEDEPTH.md) : généralisation en PROFONDEUR de la composition récursive TREE (référence TREE-01 : opérateur partagé lnc(Mlp(2D,128,D)),
 * constituants FOURNIS — plongement appris par motif —, lecture Linear(D,6) ; tâche : produit dans le groupe à 6 éléments des effets des motifs de la séquence).
 * Facteurs séparés : nombre de constituants K, profondeur réelle de l'arbre d (générateur à profondeur EXACTE), équilibrage (équilibré, peigne gauche/droit, aléatoire),
 * diversité des parenthésages, distribution des profondeurs à l'entraînement. Même séquence évaluée sous des arbres de profondeurs différentes.
 * Partie 1 (distributions d'entraînement) : R4, R6 (coupure aléatoire, K ≤ 4 / ≤ 6), S8 (K ≤ 8, profondeur ≤ 3), B6 (équilibré seul), C6 (peigne gauche seul), U6 (profondeur uniforme
 * parmi les profondeurs réalisables, K ≤ 6).
 * Partie 2 (développement, MÊMES expériences) : ensemble FIXE d'items R6 ; MIX (mélangé), SEQd (trié par profondeur), CUMd (cumulatif par profondeur), SEQk (trié par K),
 * CUMk (cumulatif par K). Expositions identiques (chaque item vu exactement E fois). Profondeurs ≥ 6 et longueurs ≥ 7 entièrement inédites.
 */
public final class TreeDepth {
    static final int D = AbsNet.D;
    static Mat lnc(Mat x) { return AbsNet.lnc(x); }

    // ---------------------------------------------------------------- arbres
    static final class T { int leaf = -1; T l, r; T(int leaf) { this.leaf = leaf; } T(T l, T r) { this.l = l; this.r = r; } }
    static int depth(T t) { return t.leaf >= 0 ? 0 : 1 + Math.max(depth(t.l), depth(t.r)); }
    static int size(T t) { return t.leaf >= 0 ? 1 : size(t.l) + size(t.r); }
    /** charge bilatérale : max sur les nœuds internes de min(|gauche|, |droite|) (1 pour un peigne ; K/2 pour un arbre équilibré). */
    static int bilat(T t) { return t.leaf >= 0 ? 0 : Math.max(Math.min(size(t.l), size(t.r)), Math.max(bilat(t.l), bilat(t.r))); }
    static int minDepth(int K) { int d = 0; while ((1 << d) < K) d++; return d; }
    static boolean feasible(int K, int d) { return K >= 1 && d >= minDepth(K) && d <= K - 1 || (K == 1 && d == 0); }
    /** arbre à K feuilles [lo, lo+K) de profondeur EXACTE d (tirage aléatoire parmi les découpes réalisables). */
    static T exact(int lo, int K, int d, Random r) { if (K == 1) return new T(lo); List<int[]> opts = new ArrayList<>(); for (int kL = 1; kL < K; kL++) { int kR = K - kL;
            for (int side = 0; side < 2; side++) { int kA = side == 0 ? kL : kR, kB = side == 0 ? kR : kL; if (!feasible(kA, d - 1)) continue; if (minDepth(kB) > d - 1) continue; opts.add(new int[] { kL, side }); } }
        int[] o = opts.get(r.nextInt(opts.size())); int kL = o[0], kR = K - kL; int dL, dR; if (o[1] == 0) { dL = d - 1; dR = upTo(kR, d - 1, r); } else { dR = d - 1; dL = upTo(kL, d - 1, r); } return new T(exact(lo, kL, dL, r), exact(lo + kL, kR, dR, r)); }
    static int upTo(int K, int dmax, Random r) { int lo = minDepth(K), hi = Math.min(K - 1, dmax); if (K == 1) return 0; return lo + r.nextInt(hi - lo + 1); }
    static T randCut(int lo, int hi, Random r) { if (hi - lo == 1) return new T(lo); int c = lo + 1 + r.nextInt(hi - lo - 1); return new T(randCut(lo, c, r), randCut(c, hi, r)); }
    static T balanced(int lo, int hi) { if (hi - lo == 1) return new T(lo); int c = (lo + hi + 1) / 2; return new T(balanced(lo, c), balanced(c, hi)); }
    static T leftComb(int lo, int hi) { T t = new T(lo); for (int i = lo + 1; i < hi; i++) t = new T(t, new T(i)); return t; }
    static T rightComb(int lo, int hi) { T t = new T(hi - 1); for (int i = hi - 2; i >= lo; i--) t = new T(new T(i), t); return t; }
    static T shallow(int K, int dmax, Random r) { return exact(0, K, upTo(K, dmax, r), r); }
    static T uniformDepth(int K, Random r) { return exact(0, K, upTo(K, K - 1, r), r); }

    // ---------------------------------------------------------------- monde et modèle
    final AbsWorld w; final ParamStore ps = new ParamStore(); final Embedding enc; final Mlp cmp; final Linear out;
    TreeDepth(long lex, long seed) { w = new AbsWorld(lex); Random r = new Random(seed * 131 + 7); enc = new Embedding(ps, "enc", AbsWorld.NM, D, r); cmp = new Mlp(ps, "cmp", 2 * D, 128, D, r); out = new Linear(ps, "out", D, 6, r); }
    static final class Item { int[] ms; T t; int ans, K, d; }
    int prod(int[] ms) { int s = 0; for (int x : ms) s = AbsWorld.COMP[s][w.lex.effect[x]]; return s; }
    Item item(int[] ms, T t) { Item it = new Item(); it.ms = ms; it.t = t; it.ans = prod(ms); it.K = ms.length; it.d = depth(t); return it; }
    static int[] motifs(Random r, int K) { int[] a = new int[K]; for (int i = 0; i < K; i++) a[i] = r.nextInt(AbsWorld.NM); return a; }
    Mat z(T t, int[] ms) { if (t.leaf >= 0) return lnc(enc.lookup(ms[t.leaf])); return lnc(cmp.forward(Ops.concatCols(Arrays.asList(z(t.l, ms), z(t.r, ms))))); }
    Mat loss(Item it) { return Ops.crossEntropyRows(out.forward(z(it.t, it.ms)), new int[] { it.ans }); }
    int predict(int[] ms, T t) { Tape.reset(); Mat lg = out.forward(z(t, ms)); int b = 0; for (int j = 1; j < 6; j++) if (lg.get(0, j) > lg.get(0, b)) b = j; return b; }

    /** item d'entraînement selon la distribution (partie 1). */
    Item draw(String dist, Random r) { switch (dist) {
            case "R4": { int K = 1 + r.nextInt(4); return item(motifs(r, K), randCut(0, K, r)); }
            case "R6": { int K = 1 + r.nextInt(6); return item(motifs(r, K), randCut(0, K, r)); }
            case "S8": { int K = 1 + r.nextInt(8); return item(motifs(r, K), shallow(K, 3, r)); }
            case "B6": { int K = 1 + r.nextInt(6); return item(motifs(r, K), balanced(0, K)); }
            case "C6": { int K = 1 + r.nextInt(6); return item(motifs(r, K), leftComb(0, K)); }
            case "U6": { int K = 1 + r.nextInt(6); return item(motifs(r, K), uniformDepth(K, r)); }
            default: throw new IllegalArgumentException(dist); } }
    void step(List<Item> batch, double lr) { ps.zeroGrad(); for (Item it : batch) { Tape.reset(); Tape.backward(loss(it)); } ps.scaleGrad(1.0 / batch.size()); ps.clipGlobalNorm(1.0); if (!ps.allFinite()) throw new IllegalStateException("non fini"); ps.adamStep(lr); }
    void trainDist(String dist, int upd, long seed) { Random r = new Random(seed * 104729L + 5); for (int st = 0; st < upd; st++) { List<Item> b = new ArrayList<>(); for (int i = 0; i < 32; i++) b.add(draw(dist, r)); step(b, 1e-3 * Math.min(1.0, (st + 1) / 100.0)); } }

    // ---------------------------------------------------------------- partie 2 : organisation d'un ensemble FIXE
    /** séquence d'expositions (chaque item exactement E fois). MIX : mélange ; SEQx : tri strict par x ; CUMx : les E expositions de l'item de niveau v réparties uniformément sur les
     *  étapes v…vmax (cumulatif : les anciens items restent présents), mélange dans chaque étape. x = d (profondeur) ou k (longueur). */
    static List<Item> organize(List<Item> pool, String reg, int E, Random r) { List<Item> seq = new ArrayList<>(); if (reg.equals("MIX")) { for (int e = 0; e < E; e++) seq.addAll(pool); Collections.shuffle(seq, r); return seq; }
        boolean byD = reg.endsWith("d"); int vmax = 0; for (Item it : pool) vmax = Math.max(vmax, byD ? it.d : it.K); int vmin = Integer.MAX_VALUE; for (Item it : pool) vmin = Math.min(vmin, byD ? it.d : it.K);
        if (reg.startsWith("SEQ")) { List<Object[]> all = new ArrayList<>(); for (int e = 0; e < E; e++) for (Item it : pool) all.add(new Object[] { byD ? it.d : it.K, r.nextDouble(), it }); all.sort((p, q) -> { int c = Integer.compare((Integer) p[0], (Integer) q[0]); return c != 0 ? c : Double.compare((Double) p[1], (Double) q[1]); }); for (Object[] o : all) seq.add((Item) o[2]); return seq; }
        List<List<Item>> stages = new ArrayList<>(); for (int v = vmin; v <= vmax; v++) stages.add(new ArrayList<>());
        for (Item it : pool) { int v = byD ? it.d : it.K; int ns = vmax - v + 1; for (int e = 0; e < E; e++) stages.get(v - vmin + (E == 1 ? ns - 1 : (int) Math.round(e * (ns - 1) / (double) (E - 1)))).add(it); }
        for (List<Item> s : stages) { Collections.shuffle(s, r); seq.addAll(s); } return seq; }
    void trainSeq(List<Item> seq, long seed) { int upd = seq.size() / 32; for (int st = 0; st < upd; st++) step(seq.subList(st * 32, st * 32 + 32), 1e-3 * Math.min(1.0, (st + 1) / 100.0)); }

    // ---------------------------------------------------------------- évaluations
    static String f3(double x) { return String.format(Locale.US, "%.3f", x); }
    double accExact(int K, int d, int N, long seed) { Random r = new Random(seed); int ok = 0; for (int i = 0; i < N; i++) { int[] ms = motifs(r, K); if (predict(ms, exact(0, K, d, r)) == prod(ms)) ok++; } return (double) ok / N; }
    double accShape(int K, String shape, int N, long seed) { Random r = new Random(seed); int ok = 0; for (int i = 0; i < N; i++) { int[] ms = motifs(r, K); T t = shape.equals("bal") ? balanced(0, K) : shape.equals("left") ? leftComb(0, K) : shape.equals("right") ? rightComb(0, K) : randCut(0, K, r); if (predict(ms, t) == prod(ms)) ok++; } return (double) ok / N; }
    static int[] depthsFor(int K) { int lo = minDepth(K), hi = K - 1; TreeSet<Integer> s = new TreeSet<>(); for (int d : new int[] { lo, lo + 1, lo + 2, 5, 7, 9, 11, 15 }) if (d >= lo && d <= hi) s.add(d); s.add(hi); return s.stream().mapToInt(i -> i).toArray(); }
    String grid(int N) { StringBuilder sb = new StringBuilder(); for (int K : new int[] { 4, 6, 8, 12, 16 }) { sb.append("GRILLE K").append(K); for (int d : depthsFor(K)) sb.append(" d").append(d).append("=").append(f3(accExact(K, d, N, 1000 + K * 37 + d))); sb.append('\n'); } return sb.toString(); }
    String shapes(int N) { StringBuilder sb = new StringBuilder("FORMES"); for (int K : new int[] { 6, 8, 12 }) for (String s : new String[] { "bal", "rand", "left", "right" }) sb.append(" K").append(K).append(s).append("=").append(f3(accShape(K, s, N, 2000 + K * 7 + s.length()))); return sb.toString(); }
    /** même séquence (K = 8 et 12), arbres de profondeurs différentes : exactitude par profondeur et cohérence (même prédiction pour toutes les profondeurs). */
    String sameSequence(int N, long seed) { StringBuilder sb = new StringBuilder(); for (int K : new int[] { 8, 12 }) { Random r = new Random(seed + K); int[] ds = depthsFor(K); int[] ok = new int[ds.length]; int consistent = 0;
            for (int i = 0; i < N; i++) { int[] ms = motifs(r, K); int a = prod(ms); Set<Integer> preds = new HashSet<>(); for (int j = 0; j < ds.length; j++) { int p = predict(ms, exact(0, K, ds[j], r)); preds.add(p); if (p == a) ok[j]++; } if (preds.size() == 1) consistent++; }
            sb.append("MEME_SEQUENCE K").append(K); for (int j = 0; j < ds.length; j++) sb.append(" d").append(ds[j]).append("=").append(f3(ok[j] / (double) N)); sb.append(" coherence_toutes_profondeurs=").append(f3(consistent / (double) N)).append('\n'); } return sb.toString(); }
    /** agrégats préenregistrés : profondeur vue (≤ 5) à K ≤ 6, profondeur inédite (≥ 7) à K = 8/12, longueur inédite peu profonde (K = 12/16, d ≤ 5). */
    /** tableau croisé (K = 12 et 16 ; arbres aléatoires à coupure aléatoire et à profondeur uniforme) : exactitude par charge bilatérale b et par profondeur d. */
    String crossTab(int N, long seed) { Random r = new Random(seed); int[] bB = { 1, 2, 3, 5, 9 }; int[] dB = { 0, 6, 9, 16 }; int[][] ok = new int[4][3], n = new int[4][3];
        for (int i = 0; i < N; i++) { int K = r.nextBoolean() ? 12 : 16; int[] ms = motifs(r, K); T t = r.nextBoolean() ? randCut(0, K, r) : uniformDepth(K, r); int b = bilat(t), d = depth(t); int bi = 0; while (bi < 3 && b >= bB[bi + 1]) bi++; int di = 0; while (di < 2 && d >= dB[di + 1]) di++; n[bi][di]++; if (predict(ms, t) == prod(ms)) ok[bi][di]++; }
        StringBuilder sb = new StringBuilder("CHARGE_x_PROFONDEUR (K12/16; lignes b=1|2|3-4|>=5 ; colonnes d<=5|6-8|>=9 ; exactitude(n))"); String[] bl = { "b1", "b2", "b3-4", "b>=5" };
        for (int bi = 0; bi < 4; bi++) { sb.append(" ").append(bl[bi]).append(":"); for (int di = 0; di < 3; di++) sb.append(n[bi][di] == 0 ? "NA" : f3(ok[bi][di] / (double) n[bi][di])).append("(").append(n[bi][di]).append(")").append(di < 2 ? "|" : ""); } return sb.toString(); }
    String aggregates(int N) { double seen = (accExact(4, 2, N, 31) + accExact(4, 3, N, 32) + accExact(6, 3, N, 33) + accExact(6, 5, N, 34)) / 4;
        double deep = (accExact(8, 7, N, 41) + accExact(12, 7, N, 42) + accExact(12, 9, N, 43) + accExact(12, 11, N, 44)) / 4; double longShallow = (accExact(12, 4, N, 51) + accExact(12, 5, N, 52) + accExact(16, 4, N, 53) + accExact(16, 5, N, 54)) / 4; double k8d7 = accExact(8, 7, N, 61);
        return "AGREGATS vu(K<=6,d<=5)=" + f3(seen) + " profond_inedit(d>=7)=" + f3(deep) + " long_peu_profond(K12-16,d4-5)=" + f3(longShallow) + " K8d7=" + f3(k8d7); }

    public static void main(String[] a) { String part = a[0], cond = a[1]; long lex = Long.parseLong(a[2]), seed = Long.parseLong(a[3]); int upd = Integer.parseInt(a[4]); long t0 = System.currentTimeMillis(); TreeDepth m = new TreeDepth(lex, seed);
        if (part.equals("dist")) { m.trainDist(cond, upd, seed); System.out.println("TREEDEPTH partie=distribution cond=" + cond + " lex=" + lex + " graine=" + seed + " maj=" + upd + " params=" + m.ps.count()); }
        else { int E = 4; int nItems = upd * 32 / E; Random rp = new Random(lex * 1000 + seed); String pd = cond.contains("@") ? cond.split("@")[1] : "R6"; cond = cond.split("@")[0]; List<Item> pool = new ArrayList<>(); for (int i = 0; i < nItems; i++) pool.add(m.draw(pd, rp)); List<Item> seq = organize(pool, cond, E, new Random(seed * 7 + 3)); m.trainSeq(seq, seed);
            int[] dh = new int[8]; for (Item it : pool) dh[it.d]++; System.out.println("TREEDEPTH partie=developpement regime=" + cond + " items=" + pd + " lex=" + lex + " graine=" + seed + " maj=" + upd + " items_distincts=" + nItems + " expositions_par_item=" + E + " expositions=" + seq.size() + " histogramme_profondeurs=" + Arrays.toString(dh)); }
        System.out.println(m.aggregates(400)); System.out.print(m.grid(300)); System.out.println(m.shapes(300)); System.out.println(m.crossTab(3000, 91)); System.out.print(m.sameSequence(200, 77)); System.out.println("TOTAL_SECS " + (System.currentTimeMillis() - t0) / 1000); }
}
