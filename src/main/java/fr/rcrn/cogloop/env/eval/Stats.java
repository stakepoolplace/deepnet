package fr.rcrn.cogloop.env.eval;

/** Statistiques : intervalle de Wilson (95 %), moyenne, ecart-type. */
public final class Stats {
    private Stats() {}
    public static double[] wilson(int k, int n) {
        if (n == 0) return new double[]{0, 1};
        double z = 1.959964, p = (double) k / n, z2 = z * z;
        double den = 1 + z2 / n, c = (p + z2 / (2 * n)) / den, h = z * Math.sqrt(p * (1 - p) / n + z2 / (4.0 * n * n)) / den;
        return new double[]{Math.max(0, c - h), Math.min(1, c + h)};
    }
    public static double mean(double[] a) { if (a.length == 0) return Double.NaN; double s = 0; for (double v : a) s += v; return s / a.length; }
    public static double sd(double[] a) {
        if (a.length < 2) return 0; double m = mean(a), s = 0; for (double v : a) s += (v - m) * (v - m); return Math.sqrt(s / (a.length - 1));
    }
}
