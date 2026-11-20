package fr.rcrn.neural.ad;

import java.util.ArrayList;
import java.util.List;

/** Ensemble de paramètres d'un modèle + optimiseur Adam + clipping global. */
public final class ParamStore {
    private final List<Param> params = new ArrayList<>();
    private int step = 0;

    public Param add(Param p) { params.add(p); return p; }
    public List<Param> all() { return params; }

    public long count() {
        long n = 0;
        for (Param p : params) n += p.v.length;
        return n;
    }

    public void zeroGrad() { for (Param p : params) p.zeroGrad(); }

    public double gradNorm() {
        double s = 0;
        for (Param p : params) for (double x : p.g) s += x * x;
        return Math.sqrt(s);
    }

    public boolean allFinite() {
        for (Param p : params) {
            for (double x : p.v) if (Double.isNaN(x) || Double.isInfinite(x)) return false;
            for (double x : p.g) if (Double.isNaN(x) || Double.isInfinite(x)) return false;
        }
        return true;
    }

    /** Norme globale ; divise tous les gradients si elle dépasse maxNorm. Retourne la norme avant clipping. */
    public double clipGlobalNorm(double maxNorm) {
        double n = gradNorm();
        if (n > maxNorm && n > 0) {
            double k = maxNorm / n;
            for (Param p : params) for (int i = 0; i < p.g.length; i++) p.g[i] *= k;
        }
        return n;
    }

    /** Un pas d'Adam sur les gradients accumulés (déjà moyennés par l'appelant). */
    public void adamStep(double lr) {
        step++;
        final double b1 = 0.9, b2 = 0.999, eps = 1e-8;
        double c1 = 1 - Math.pow(b1, step), c2 = 1 - Math.pow(b2, step);
        for (Param p : params) {
            for (int i = 0; i < p.v.length; i++) {
                double gi = p.g[i];
                p.m1[i] = b1 * p.m1[i] + (1 - b1) * gi;
                p.m2[i] = b2 * p.m2[i] + (1 - b2) * gi * gi;
                p.v[i] -= lr * (p.m1[i] / c1) / (Math.sqrt(p.m2[i] / c2) + eps);
            }
        }
    }

    public void scaleGrad(double k) { for (Param p : params) for (int i = 0; i < p.g.length; i++) p.g[i] *= k; }

    // ---- sérialisation brute (valeurs seulement) ----
    public List<double[]> snapshot() {
        List<double[]> out = new ArrayList<>();
        for (Param p : params) out.add(p.v.clone());
        return out;
    }

    public void restore(List<double[]> snap) {
        if (snap.size() != params.size()) throw new IllegalArgumentException("nombre de paramètres différent");
        for (int i = 0; i < params.size(); i++) {
            if (snap.get(i).length != params.get(i).v.length) throw new IllegalArgumentException("forme différente : " + params.get(i).name);
            System.arraycopy(snap.get(i), 0, params.get(i).v, 0, snap.get(i).length);
        }
    }
}
