package fr.rcrn.neural.ad;

import java.util.Random;

/** Paramètre entraînable : valeur, gradient accumulé et moments d'Adam. */
public final class Param extends Mat {
    public final String name;
    final double[] m1, m2;

    public Param(String name, int r, int c) {
        super(r, c, true);
        this.name = name;
        this.m1 = new double[r * c];
        this.m2 = new double[r * c];
    }

    public static Param xavier(String name, int r, int c, Random rnd) {
        Param p = new Param(name, r, c);
        double lim = Math.sqrt(6.0 / (r + c));
        for (int i = 0; i < p.v.length; i++) p.v[i] = (rnd.nextDouble() * 2 - 1) * lim;
        return p;
    }

    public static Param normal(String name, int r, int c, double std, Random rnd) {
        Param p = new Param(name, r, c);
        for (int i = 0; i < p.v.length; i++) p.v[i] = rnd.nextGaussian() * std;
        return p;
    }

    public static Param constant(String name, int r, int c, double x) {
        Param p = new Param(name, r, c);
        java.util.Arrays.fill(p.v, x);
        return p;
    }

    public void zeroGrad() { java.util.Arrays.fill(g, 0.0); }
}
