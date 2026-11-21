package fr.rcrn.cogloop.memory.bench;

import java.util.*;

/**
 * ORACLE d'utilite (borne HEURISTIQUE, pas un optimum) : connait les etiquettes propres et le bruit ; selection avant gloutonne de K episodes non bruites
 * minimisant l'erreur (centree par etat) d'une regression a noyau gaussien sur les candidats des sondes donnees. Selon l'ensemble de sondes : ORACLE_VAL
 * (sondes de validation, sans fuite de test) ou ORACLE_TEST (sondes de test : borne avec fuite, signalee).
 */
public final class Oracle {
    private Oracle() {}
    public static final double SIGMA = 0.3, PRIOR_W = 0.05, PRIOR_Y = 0.25;

    public static boolean[] select(Stream st, int k, ProbeSet probes) {
        int n = st.size();
        List<double[]> px = new ArrayList<>(); List<Double> py = new ArrayList<>(); List<int[]> span = new ArrayList<>();
        for (ProbeSet.Probe p : probes.probes) {
            span.add(new int[] { px.size(), px.size() + p.x().length });
            for (int i = 0; i < p.x().length; i++) { px.add(p.x()[i]); py.add(p.regret()[i] / (double) Labeler.R); }
        }
        int P = px.size(), F = px.get(0).length;
        double[][] cx = new double[n][];
        for (int c = 0; c < n; c++) { Decision d = st.d[c]; double[] v = new double[F]; int o = 0; for (double a : d.sit()) v[o++] = a; for (double a : d.goal()) v[o++] = a; for (double a : d.dec()) v[o++] = a; cx[c] = v; }
        float[][] w = new float[n][P];
        double inv = 1.0 / (2 * SIGMA * SIGMA * F);
        for (int c = 0; c < n; c++) {
            if (st.noise[c]) continue;
            for (int p = 0; p < P; p++) { double s = 0; double[] a = cx[c], b = px.get(p); for (int i = 0; i < F; i++) { double d = a[i] - b[i]; s += d * d; } w[c][p] = (float) Math.exp(-s * inv); }
        }
        double[] num = new double[P], den = new double[P], y = new double[P];
        for (int p = 0; p < P; p++) { num[p] = PRIOR_W * PRIOR_Y; den[p] = PRIOR_W; y[p] = py.get(p); }
        boolean[] keep = new boolean[n];
        double[] pred = new double[P];
        for (int step = 0; step < Math.min(k, n); step++) {
            int bestC = -1; double bestErr = Double.MAX_VALUE;
            for (int c = 0; c < n; c++) {
                if (keep[c] || st.noise[c]) continue;
                double yc = st.d[c].cleanY(), err = 0;
                for (int[] sp : span) {
                    double mp = 0, my = 0; int m = sp[1] - sp[0];
                    for (int p = sp[0]; p < sp[1]; p++) { pred[p] = (num[p] + w[c][p] * yc) / (den[p] + w[c][p]); mp += pred[p]; my += y[p]; }
                    mp /= m; my /= m;
                    for (int p = sp[0]; p < sp[1]; p++) { double e = (pred[p] - mp) - (y[p] - my); err += e * e; }
                }
                if (err < bestErr) { bestErr = err; bestC = c; }
            }
            if (bestC < 0) break;
            keep[bestC] = true;
            double yc = st.d[bestC].cleanY();
            for (int p = 0; p < P; p++) { num[p] += w[bestC][p] * yc; den[p] += w[bestC][p]; }
        }
        return keep;
    }
}
