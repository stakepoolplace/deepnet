package fr.rcrn.cogloop.memory;

import java.util.Arrays;

/**
 * Saillance = fonction a PARAMETRES APPRIS des signaux (aucune formule gagnante en dur). Les signaux sont standardises en ligne
 * (moyenne/ecart-type du passe seulement, bornes +-3) par {@link Standardizer}. `mask` neutralise un signal (ablation).
 */
public interface SaliencyScorer {
    String name();
    double score(double[] standardizedSignals);
    double[] params();
    void setParams(double[] p);
    SaliencyScorer copy();

    /** Combinaison lineaire w.s + b ; parametres = [w0..w3, b]. */
    final class Linear implements SaliencyScorer {
        private final double[] p = new double[Signals.COUNT + 1];
        private final boolean[] mask;
        public Linear(double[] init, boolean[] mask) { System.arraycopy(init, 0, p, 0, p.length); this.mask = mask.clone(); }
        public static Linear equalWeights(boolean[] mask) { return new Linear(new double[] { 1, 1, 1, 1, 0 }, mask); }
        public String name() { return "LINEAR"; }
        public double score(double[] s) { double o = p[Signals.COUNT]; for (int i = 0; i < Signals.COUNT; i++) if (mask[i]) o += p[i] * s[i]; return o; }
        public double[] params() { return p.clone(); }
        public void setParams(double[] q) { System.arraycopy(q, 0, p, 0, p.length); }
        public SaliencyScorer copy() { return new Linear(p, mask); }
    }

    /** MLP 4 -> H (tanh) -> 1 ; parametres = [W1 (4xH), b1 (H), w2 (H), b2]. Permet les interactions (ex. surprise elevee ET nouveaute elevee). */
    final class Mlp implements SaliencyScorer {
        private final int h; private final double[] p; private final boolean[] mask;
        public Mlp(int hidden, double[] init, boolean[] mask) { h = hidden; p = init.clone(); this.mask = mask.clone(); }
        public static int paramCount(int hidden) { return Signals.COUNT * hidden + hidden + hidden + 1; }
        public static Mlp random(int hidden, java.util.Random rnd, double std, boolean[] mask) {
            double[] q = new double[paramCount(hidden)];
            for (int i = 0; i < q.length; i++) q[i] = rnd.nextGaussian() * std;
            return new Mlp(hidden, q, mask);
        }
        public String name() { return "MLP" + h; }
        public double score(double[] s) {
            double out = p[Signals.COUNT * h + 2 * h];
            for (int j = 0; j < h; j++) {
                double a = p[Signals.COUNT * h + j];
                for (int i = 0; i < Signals.COUNT; i++) if (mask[i]) a += s[i] * p[i * h + j];
                out += Math.tanh(a) * p[Signals.COUNT * h + h + j];
            }
            return out;
        }
        public double[] params() { return p.clone(); }
        public void setParams(double[] q) { System.arraycopy(q, 0, p, 0, p.length); }
        public SaliencyScorer copy() { return new Mlp(h, p, mask); }
    }

    /** Un seul signal (surprise seule, nouveaute seule, cout seul). */
    final class Single implements SaliencyScorer {
        private final int idx;
        public Single(int idx) { this.idx = idx; }
        public String name() { return "SINGLE_" + Signals.NAMES[idx]; }
        public double score(double[] s) { return s[idx]; }
        public double[] params() { return new double[0]; }
        public void setParams(double[] q) { }
        public SaliencyScorer copy() { return this; }
    }

    /** Standardisation en ligne (Welford) : n'utilise que les signaux deja vus. */
    final class Standardizer {
        private long n; private final double[] mean = new double[Signals.COUNT], m2 = new double[Signals.COUNT];
        public double[] apply(double[] raw) {
            double[] z = new double[Signals.COUNT];
            for (int i = 0; i < z.length; i++) {
                double sd = n > 1 ? Math.sqrt(m2[i] / (n - 1)) : 0;
                z[i] = sd > 1e-9 ? Math.max(-3, Math.min(3, (raw[i] - mean[i]) / sd)) : 0;
            }
            return z;
        }
        /** Intègre le signal brut APRES l'avoir utilise (le signal d'un episode ne se standardise pas avec lui-meme). */
        public void update(double[] raw) {
            n++;
            for (int i = 0; i < raw.length; i++) { double d = raw[i] - mean[i]; mean[i] += d / n; m2[i] += d * (raw[i] - mean[i]); }
        }
        public String digest() { return Arrays.toString(mean) + n; }
    }
}
