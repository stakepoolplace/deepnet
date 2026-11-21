package fr.rcrn.cogloop.memory.bench;

/** Statistiques : test exact de permutation par retournement de signe (unilateral, H1 : moyenne > 0), moyenne, ecart-type. */
public final class Stats {
    private Stats() {}
    public static double mean(double[] v) { double s = 0; for (double x : v) s += x; return s / v.length; }
    public static double sd(double[] v) { double m = mean(v), s = 0; for (double x : v) s += (x - m) * (x - m); return v.length > 1 ? Math.sqrt(s / (v.length - 1)) : 0; }

    /** P(somme >= somme observee) sur les 2^n retournements de signe. */
    public static double signFlipP(double[] d) {
        int n = d.length;
        if (n > 20) throw new IllegalArgumentException("n trop grand pour l'enumeration exacte");
        double obs = 0; for (double x : d) obs += x;
        long total = 1L << n, ge = 0;
        for (long m = 0; m < total; m++) {
            double s = 0;
            for (int i = 0; i < n; i++) s += ((m >> i) & 1) == 0 ? d[i] : -d[i];
            if (s >= obs - 1e-12) ge++;
        }
        return ge / (double) total;
    }
    public static double[] diff(double[] a, double[] b) { double[] r = new double[a.length]; for (int i = 0; i < r.length; i++) r[i] = a[i] - b[i]; return r; }
}
