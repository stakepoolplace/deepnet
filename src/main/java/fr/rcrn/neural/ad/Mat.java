package fr.rcrn.neural.ad;

/** Matrice dense (row-major, double) et nœud du graphe de calcul (autodiff en mode inverse). */
public class Mat {
    public final int r, c;
    public final double[] v;
    /** Gradient dL/dv ; null pour une constante. */
    public double[] g;
    final boolean needsGrad;
    Runnable back;

    protected Mat(int r, int c, boolean needsGrad) {
        this.r = r;
        this.c = c;
        this.v = new double[r * c];
        this.needsGrad = needsGrad;
        if (needsGrad) this.g = new double[r * c];
    }

    /** Constante (aucun gradient). */
    public Mat(int r, int c) { this(r, c, false); }

    public static Mat of(double[][] a) {
        Mat m = new Mat(a.length, a[0].length);
        for (int i = 0; i < m.r; i++) System.arraycopy(a[i], 0, m.v, i * m.c, m.c);
        return m;
    }

    public static Mat row(double... a) {
        Mat m = new Mat(1, a.length);
        System.arraycopy(a, 0, m.v, 0, a.length);
        return m;
    }

    public double get(int i, int j) { return v[i * c + j]; }
    public void set(int i, int j, double x) { v[i * c + j] = x; }
    public boolean needsGrad() { return needsGrad; }
    public double scalar() {
        if (v.length != 1) throw new IllegalStateException("pas un scalaire : " + r + "x" + c);
        return v[0];
    }

    public double[] copyOfRow(int i) {
        double[] out = new double[c];
        System.arraycopy(v, i * c, out, 0, c);
        return out;
    }

    /** Copie détachée (aucun lien avec le graphe de calcul). */
    public Mat detach() {
        Mat m = new Mat(r, c);
        System.arraycopy(v, 0, m.v, 0, v.length);
        return m;
    }
}
