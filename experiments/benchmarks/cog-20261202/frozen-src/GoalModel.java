package fr.rcrn.arc;

import fr.rcrn.neural.ad.*;
import java.util.*;

/** Intentional inference by hindsight value learning (ARC-AGI-3 v4, docs/ARC3_V4_PREREGISTRATION_2026-11-29.md).
 * Hippocampal reverse replay: when a level is completed, the distance of every state of the cognitive map to the winning
 * state is obtained by a backward search over the observed transitions. A value function over generic relational
 * state features (standardised within each level) is trained with the RCRN autodiff by pairwise ranking (states closer to the
 * win rank higher, as in learned planning heuristics). On the following levels, the value guides goal-directed exploration
 * (best-first frontier selection in CognitiveMap) and labels the progress output of ArcNet. The model never sees the win
 * condition itself: only observed transitions and observed level completions. */
public final class GoalModel implements Goal {
    public static final int K = 226, MATCH = 210, PAIRS = 128, STEPS = 300; public static final double LR = 0.02, L2 = 0.05; public static final int MIN_STATES = 30;
    /** Intentions are hypotheses from a small repertoire of generic goals: Gestalt similarity (objects of the same colour but
     * different shapes belong together, restricted to colours that change in play), mirror symmetries, clearing, contact,
     * containment, shape pairing. After each completed level, each hypothesis is tested against the reverse replay (pairwise
     * accuracy of its ranking against the observed distances to the win); hypotheses whose mean accuracy over the completed
     * levels is >= PRIOR_ACCURACY are kept, weighted by 2 * (accuracy - 0.5). Before the first win none is used. The learned
     * part of the value is a residual correction of the kept hypotheses. */
    public final boolean[] dynamic = new boolean[16]; public boolean usePrior = true;
    public static final String[] HYP = {"samecolour_together", "mirror_lr", "mirror_ud", "fewer_objects", "samecolour_contact", "samecolour_inside", "shape_pairs"};
    public static final double PRIOR_ACCURACY = 0.7;
    final double[] hypW = new double[HYP.length], accSum = new double[HYP.length]; final int[] accN = new int[HYP.length];
    public boolean priorValidated = false; public double priorAccuracy = Double.NaN;
    @Override public void markDynamic(int colour) { if (colour >= 0 && colour < 16 && !dynamic[colour]) { dynamic[colour] = true; version++; } }
    double priorRaw(double[] phi) { double p = 0; for (int c = 0; c < 16; c++) if (dynamic[c]) p += phi[MATCH + c]; return p; }
    /** Raw score of hypothesis h (higher = closer to that goal). */
    double hypRaw(int h, double[] phi) { switch (h) { case 0: return -priorRaw(phi); case 1: return phi[5]; case 2: return phi[6]; case 3: return -phi[7];
        case 4: return phi[1]; case 5: return phi[9]; default: return phi[2]; } }
    final List<double[]> levelPhis = new ArrayList<>(); int priorStatsVersion = -1; final double[] hsum = new double[HYP.length], hsq = new double[HYP.length];
    double hypZ(int h, double[] phi) {
        if (priorStatsVersion != version) { Arrays.fill(hsum, 0); Arrays.fill(hsq, 0); for (double[] q : levelPhis) for (int k = 0; k < HYP.length; k++) { double r = hypRaw(k, q); hsum[k] += r; hsq[k] += r * r; } priorStatsVersion = version; }
        int m = levelPhis.size(); if (m < 2) return 0; double mu = hsum[h] / m, var = hsq[h] / m - mu * mu; return var < 1e-12 ? 0 : (hypRaw(h, phi) - mu) / Math.sqrt(var); }
    double priorZ(double[] phi) { if (!usePrior || n < 2) return 0; double v = 0; for (int h = 0; h < HYP.length; h++) if (hypW[h] > 0) v += hypW[h] * hypZ(h, phi); return v; }
    final ParamStore ps = new ParamStore(); final Param w = ps.add(Param.constant("goal.w", K, 1, 0)); final Random rnd = new Random(17);
    final List<double[]> dataX = new ArrayList<>(); final List<Integer> dataD = new ArrayList<>(), dataLevel = new ArrayList<>(); final List<Double> dataP = new ArrayList<>();
    public int wins = 0; boolean trained = false;
    // running statistics of the current level's visited states (standardisation)
    double[] sum = new double[K], sq = new double[K]; int n = 0; public int version = 0; int level = 0;

    /** Goal-directed behaviour needs at least one validated intention; the learned part only corrects validated hypotheses. */
    @Override public boolean active() { return usePrior && priorValidated; }
    @Override public int version() { return version; }
    @Override public double[] phi(int[][] masked) { return features(masked); }
    @Override public void newLevel() { sum = new double[K]; sq = new double[K]; n = 0; levelPhis.clear(); level++; version++; java.util.Arrays.fill(dynamic, false); }
    @Override public void see(double[] phi) { for (int k = 0; k < K; k++) { sum[k] += phi[k]; sq[k] += phi[k] * phi[k]; } levelPhis.add(phi); n++; if ((n & (n - 1)) == 0) version++; }
    double[] z(double[] phi) { double[] z = new double[K]; if (n < 2) return z;
        for (int k = 0; k < K; k++) { double mu = sum[k] / n, var = sq[k] / n - mu * mu; z[k] = var < 1e-10 ? 0 : (phi[k] - mu) / Math.sqrt(var); } return z; }
    /** Learned closeness to the goal of a state of the current level (higher = closer); 0 before the first completed level. */
    @Override public double value(double[] phi) { if (phi == null) return 0; double v = priorZ(phi); if (!trained) return v; double[] z = z(phi); for (int k = 0; k < K; k++) v += w.v[k] * z[k]; return v; }

    /** Reverse replay after a level completion: dist = observed distance of each state to the state that preceded the win. */
    @Override public void onWin(Map<String,Integer> dist, Map<String,double[]> phis) {
        wins++;
        if (usePrior) { // test every intention hypothesis against the reverse replay of this level
            List<String> ks = new ArrayList<>(); for (String k : dist.keySet()) if (phis.get(k) != null) ks.add(k);
            double[] ok = new double[HYP.length]; int pairs = 0;
            for (int t = 0; t < 4000 && ks.size() >= 2; t++) { String a = ks.get(rnd.nextInt(ks.size())), b = ks.get(rnd.nextInt(ks.size())); int da = dist.get(a), db = dist.get(b); if (da == db) continue;
                if (da > db) { String x = a; a = b; b = x; } pairs++; // a is closer to the win
                for (int h = 0; h < HYP.length; h++) { double pa = hypRaw(h, phis.get(a)), pb = hypRaw(h, phis.get(b)); ok[h] += pa > pb + 1e-12 ? 1 : Math.abs(pa - pb) <= 1e-12 ? 0.5 : 0; } }
            if (pairs >= 20) { priorValidated = false; double bestAcc = 0;
                for (int h = 0; h < HYP.length; h++) { accSum[h] += ok[h] / pairs; accN[h]++; double acc = accSum[h] / accN[h]; hypW[h] = acc >= PRIOR_ACCURACY ? 2 * (acc - 0.5) : 0;
                    if (hypW[h] > 0) priorValidated = true; bestAcc = Math.max(bestAcc, acc); }
                priorAccuracy = bestAcc; } }
        if (dist.size() < MIN_STATES) { version++; return; } // too little hindsight evidence for a learned correction
        for (var e : dist.entrySet()) { double[] phi = phis.get(e.getKey()); if (phi == null) continue; dataX.add(z(phi)); dataP.add(priorZ(phi)); dataD.add(e.getValue()); dataLevel.add(level); }
        train(); version++;
    }
    void train() {
        if (System.getenv("ARC_NOLEARN") != null) return; // development diagnostic only
        int m = dataX.size(); if (m < 4) return; boolean distinct = false; for (int i = 1; i < m; i++) if (!dataD.get(i).equals(dataD.get(0))) distinct = true; if (!distinct) return;
        for (int s = 0; s < STEPS; s++) { List<double[]> a = new ArrayList<>(), b = new ArrayList<>();
            List<Double> pd = new ArrayList<>();
            for (int t = 0; t < PAIRS * 4 && a.size() < PAIRS; t++) { int i = rnd.nextInt(m), j = rnd.nextInt(m);
                if (!dataLevel.get(i).equals(dataLevel.get(j)) || dataD.get(i).equals(dataD.get(j))) continue; // rank only within a level
                if (dataD.get(i) > dataD.get(j)) { int x = i; i = j; j = x; }
                a.add(dataX.get(i)); b.add(dataX.get(j)); pd.add(usePrior ? dataP.get(i) - dataP.get(j) : 0); }
            if (a.isEmpty()) return;
            Tape.reset(); ps.zeroGrad(); double[][] off = new double[pd.size()][1]; for (int i = 0; i < off.length; i++) off[i][0] = pd.get(i);
            Mat diff = Ops.add(Ops.sub(Ops.matmul(Mat.of(a.toArray(new double[0][])), w), Ops.matmul(Mat.of(b.toArray(new double[0][])), w)), Mat.of(off)); // closer minus farther (residual on the prior)
            double[] ones = new double[a.size()]; Arrays.fill(ones, 1);
            Mat loss = Ops.add(Ops.bceLogits(diff, ones), Ops.scale(Ops.sumAll(Ops.mul(w, w)), L2));
            Tape.backward(loss); ps.clipGlobalNorm(5); ps.adamStep(LR); Tape.reset(); }
        trained = true;
    }
    @Override public String describe() {
        StringBuilder hs = new StringBuilder(); for (int h = 0; h < HYP.length; h++) if (accN[h] > 0) hs.append(String.format(Locale.ROOT, "%s=%.2f%s ", HYP[h], accSum[h] / accN[h], hypW[h] > 0 ? "*" : ""));
        String pr = hs.toString();
        if (!trained) return pr.trim(); Integer[] idx = new Integer[K]; for (int k = 0; k < K; k++) idx[k] = k; Arrays.sort(idx, (x, y) -> Double.compare(Math.abs(w.v[y]), Math.abs(w.v[x])));
        StringBuilder b = new StringBuilder(pr); for (int i = 0; i < 4; i++) b.append(name(idx[i])).append(String.format(Locale.ROOT, "=%.2f ", w.v[idx[i]])); return b.toString().trim();
    }
    static final String[] GENERIC = {"samecol_mindist", "samecol_contacts", "shape_match_pairs", "sym_lr", "sym_ud", "sym_lr_col", "sym_ud_col", "n_objects", "n_colours", "samecol_containment"};
    static String name(int k) {
        if (k < 10) return GENERIC[k]; if (k < 26) return "frac" + (k - 10); if (k < 42) return "count" + (k - 26); if (k < 74) return (k % 2 == 0 ? "cx" : "cy") + ((k - 42) / 2);
        if (k < 90) return "samecol_d" + (k - 74); if (k >= MATCH) return "match" + (k - MATCH); int p = k - 90; for (int a = 0; a < 16; a++) for (int b = a + 1; b < 16; b++) if (p-- == 0) return "d" + a + "_" + b; return "?";
    }

    // ------------------------------------------------------------------ generic relational features of a (masked) frame
    record O(int colour, int area, int x0, int y0, int x1, int y1, long shape) {}
    static int boxDist(O a, O b) { int dx = Math.max(0, Math.max(a.x0, b.x0) - Math.min(a.x1, b.x1)), dy = Math.max(0, Math.max(a.y0, b.y0) - Math.min(a.y1, b.y1)); return Math.max(dx, dy); }
    /** 10 generic relations, then per colour: proportion, object count, centroid (x, y), same-colour distance; then colour-pair distances. */
    public static double[] features(int[][] g) {
        int h = g.length, w = g[0].length; int[] cnt = new int[17]; double[] cx = new double[16], cy = new double[16];
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) { int v = Math.min(g[y][x], 16); cnt[v]++; if (v < 16) { cx[v] += x; cy[v] += y; } }
        int bg = 0; for (int c = 1; c < 16; c++) if (cnt[c] > cnt[bg]) bg = c;
        List<O> objs = new ArrayList<>();
        for (CognitiveMap.Seg s : CognitiveMap.segments(g)) { if (s.colour() == bg || s.colour() >= CognitiveMap.MASK || s.area() > 0.3 * h * w) continue;
            int[] rel = new int[s.area()]; for (int i = 0; i < rel.length; i++) { int c = s.cells()[i]; rel[i] = (c / w - s.minY()) * 128 + (c % w - s.minX()); } Arrays.sort(rel);
            long hs = 1469598103934665603L; for (int r : rel) { hs ^= r; hs *= 1099511628211L; }
            objs.add(new O(s.colour(), s.area(), s.minX(), s.minY(), s.maxX(), s.maxY(), hs)); }
        double[] f = new double[K]; Map<Integer,Integer> minD = new HashMap<>(); double[] match = new double[16]; int[] nearest = new int[objs.size()]; Arrays.fill(nearest, 64); int contacts = 0, shapeMatch = 0, contain = 0; int[][] pair = new int[16][16]; for (int[] r : pair) Arrays.fill(r, 64);
        int[] objCount = new int[16]; for (O o : objs) objCount[o.colour]++;
        for (int i = 0; i < objs.size(); i++) for (int j = i + 1; j < objs.size(); j++) { O a = objs.get(i), b = objs.get(j); int d = boxDist(a, b);
            if (a.colour != b.colour) { int lo = Math.min(a.colour, b.colour), hi = Math.max(a.colour, b.colour); pair[lo][hi] = Math.min(pair[lo][hi], d); }
            if (a.colour == b.colour && a.shape != b.shape) { minD.merge(a.colour, d, Math::min); if (d <= 1) contacts++; nearest[i] = Math.min(nearest[i], d); nearest[j] = Math.min(nearest[j], d);
                double acx = (a.x0 + a.x1) / 2.0, acy = (a.y0 + a.y1) / 2.0, bcx = (b.x0 + b.x1) / 2.0, bcy = (b.y0 + b.y1) / 2.0;
                if ((acx >= b.x0 && acx <= b.x1 && acy >= b.y0 && acy <= b.y1) || (bcx >= a.x0 && bcx <= a.x1 && bcy >= a.y0 && bcy <= a.y1)) contain++; }
            if (a.colour != b.colour && a.shape == b.shape && a.area > 2) shapeMatch++; }
        double md = 0; for (int d : minD.values()) md += d; f[0] = minD.isEmpty() ? 0 : md / minD.size() / 64.0;
        f[1] = contacts / 10.0; f[2] = shapeMatch / 50.0;
        int lr = 0, ud = 0, lrc = 0, udc = 0;
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) { int v = g[y][x], m = g[y][w - 1 - x], u = g[h - 1 - y][x];
            if ((v == bg) == (m == bg)) lr++; if ((v == bg) == (u == bg)) ud++; if (v == m) lrc++; if (v == u) udc++; }
        double cells = h * w; f[3] = lr / cells; f[4] = ud / cells; f[5] = lrc / cells; f[6] = udc / cells;
        Set<Integer> cols = new HashSet<>(); for (O o : objs) cols.add(o.colour); f[7] = objs.size() / 100.0; f[8] = cols.size() / 16.0; f[9] = contain / 10.0;
        for (int c = 0; c < 16; c++) { f[10 + c] = cnt[c] / cells; f[26 + c] = objCount[c] / 20.0;
            f[42 + 2 * c] = cnt[c] == 0 ? 0.5 : cx[c] / cnt[c] / w; f[43 + 2 * c] = cnt[c] == 0 ? 0.5 : cy[c] / cnt[c] / h; f[74 + c] = minD.getOrDefault(c, 64) / 64.0; }
        int p = 90; for (int a = 0; a < 16; a++) for (int b = a + 1; b < 16; b++) f[p++] = pair[a][b] / 64.0;
        for (int i = 0; i < objs.size(); i++) if (nearest[i] < 64) match[objs.get(i).colour] += nearest[i] / 64.0; // matching cost of each object to its nearest same-colour, different-shape partner
        for (int c = 0; c < 16; c++) f[MATCH + c] = match[c];
        return f;
    }
}
