package fr.rcrn.diagnostics;

import java.util.*;

/** Outils d'analyse des représentations : sonde linéaire (moindres carrés régularisés), variance expliquée, alignement d'axes. */
public final class Probes {
    private Probes() { }

    /** Poids d'une sonde linéaire binaire (étiquettes -1/+1), biais inclus (dernier poids). */
    public static double[] ridge(List<double[]> X, int[] y, double lambda) {
        int d = X.get(0).length + 1;
        double[][] A = new double[d][d + 1];
        for (int n = 0; n < X.size(); n++) {
            double[] x = X.get(n);
            for (int i = 0; i < d; i++) {
                double xi = i < d - 1 ? x[i] : 1;
                for (int j = 0; j < d; j++) A[i][j] += xi * (j < d - 1 ? x[j] : 1);
                A[i][d] += xi * y[n];
            }
        }
        for (int i = 0; i < d; i++) A[i][i] += lambda;
        for (int c = 0; c < d; c++) {
            int p = c;
            for (int r = c + 1; r < d; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
            double[] t = A[c]; A[c] = A[p]; A[p] = t;
            for (int r = 0; r < d; r++) {
                if (r == c) continue;
                double f = A[r][c] / A[c][c];
                for (int k = c; k <= d; k++) A[r][k] -= f * A[c][k];
            }
        }
        double[] w = new double[d];
        for (int i = 0; i < d; i++) w[i] = A[i][d] / A[i][i];
        return w;
    }

    public static double accuracy(double[] w, List<double[]> X, int[] y) {
        if (X.isEmpty()) return Double.NaN;
        int ok = 0;
        for (int n = 0; n < X.size(); n++) {
            double s = w[w.length - 1];
            for (int i = 0; i < w.length - 1; i++) s += w[i] * X.get(n)[i];
            if ((s >= 0 ? 1 : -1) == y[n]) ok++;
        }
        return (double) ok / X.size();
    }

    public static double[] mean(List<double[]> X) {
        double[] m = new double[X.get(0).length];
        for (double[] x : X) for (int i = 0; i < m.length; i++) m[i] += x[i] / X.size();
        return m;
    }

    public static double cos(double[] a, double[] b) {
        double s = 0, na = 0, nb = 0;
        for (int i = 0; i < a.length; i++) { s += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
        return s / (Math.sqrt(na * nb) + 1e-12);
    }

    public static double[] sub(double[] a, double[] b) {
        double[] r = new double[a.length];
        for (int i = 0; i < r.length; i++) r[i] = a[i] - b[i];
        return r;
    }

    public static double norm(double[] a) { double s = 0; for (double x : a) s += x * x; return Math.sqrt(s); }

    /** Part de la variance totale expliquée par une partition en groupes (eta²). */
    public static double eta2(List<double[]> X, int[] group) {
        double[] mu = mean(X);
        Map<Integer, List<double[]>> g = new HashMap<>();
        for (int i = 0; i < X.size(); i++) g.computeIfAbsent(group[i], k -> new ArrayList<>()).add(X.get(i));
        double tot = 0, between = 0;
        for (double[] x : X) for (int i = 0; i < x.length; i++) tot += (x[i] - mu[i]) * (x[i] - mu[i]);
        for (List<double[]> l : g.values()) {
            double[] m = mean(l);
            for (int i = 0; i < m.length; i++) between += l.size() * (m[i] - mu[i]) * (m[i] - mu[i]);
        }
        return between / (tot + 1e-12);
    }
}
