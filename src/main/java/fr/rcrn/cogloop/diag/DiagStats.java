package fr.rcrn.cogloop.diag;

import java.util.*;

/** Statistiques de diagnostic : AUC (Mann-Whitney, ex aequo = 1/2), Brier, ECE (bins egaux sur [0,1]), precision/rappel. */
public final class DiagStats {
    private DiagStats() {}

    public static double sigmoid(double x) { return 1.0 / (1.0 + Math.exp(-x)); }

    /** AUC de scores (positifs bien classes avant negatifs) ; NaN si une seule classe. */
    public static double auc(double[] score, boolean[] pos) {
        int n = score.length; Integer[] idx = new Integer[n]; for (int i = 0; i < n; i++) idx[i] = i;
        Arrays.sort(idx, Comparator.comparingDouble(i -> score[i]));
        double rankSumPos = 0; long nPos = 0, nNeg = 0;
        int i = 0;
        while (i < n) {
            int j = i; while (j + 1 < n && score[idx[j + 1]] == score[idx[i]]) j++;
            double avgRank = (i + j) / 2.0 + 1;
            for (int k = i; k <= j; k++) if (pos[idx[k]]) { rankSumPos += avgRank; nPos++; } else nNeg++;
            i = j + 1;
        }
        if (nPos == 0 || nNeg == 0) return Double.NaN;
        return (rankSumPos - nPos * (nPos + 1) / 2.0) / ((double) nPos * nNeg);
    }

    public static double brier(double[] p, boolean[] y) { double s = 0; for (int i = 0; i < p.length; i++) { double d = p[i] - (y[i] ? 1 : 0); s += d * d; } return p.length == 0 ? Double.NaN : s / p.length; }

    /** ECE a 10 bins. */
    public static double ece(double[] p, boolean[] y) {
        int B = 10; double[] sp = new double[B], sy = new double[B]; int[] c = new int[B];
        for (int i = 0; i < p.length; i++) { int b = Math.min(B - 1, (int) (p[i] * B)); sp[b] += p[i]; sy[b] += y[i] ? 1 : 0; c[b]++; }
        double e = 0;
        for (int b = 0; b < B; b++) if (c[b] > 0) e += (double) c[b] / p.length * Math.abs(sp[b] / c[b] - sy[b] / c[b]);
        return e;
    }

    /** {precision, rappel} au seuil sur la probabilite. */
    public static double[] precisionRecall(double[] p, boolean[] y, double thr) {
        int tp = 0, fp = 0, fn = 0;
        for (int i = 0; i < p.length; i++) { boolean pr = p[i] >= thr; if (pr && y[i]) tp++; else if (pr) fp++; else if (y[i]) fn++; }
        return new double[] { tp + fp == 0 ? Double.NaN : (double) tp / (tp + fp), tp + fn == 0 ? Double.NaN : (double) tp / (tp + fn) };
    }
}
