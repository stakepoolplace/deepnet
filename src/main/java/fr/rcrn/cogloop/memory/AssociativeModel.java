package fr.rcrn.cogloop.memory;

import fr.rcrn.neural.ad.*;

import java.util.List;
import java.util.Random;

/**
 * RECUPERATION associative + tete parametrique. Prediction de la consequence d'un vecteur x :
 *   y^(x) = g(x) + sum_j a_j(x) * (y_j - g(x_j)),  a = softmax([q.k_j]_j , 0)   (q = x.Wk ; k_j = x_j.Wk ; logit nul = "rien de pertinent")
 * g = MLP F->H->1 (tanh), derniere couche initialisee a ZERO (g = 0 avant tout rejeu) ; Wk = projection des cles. Les poids ne changent
 * que par ReplayConsolidator (apprentissage hors ligne) : ecrire/lire la memoire n'en modifie aucun.
 */
public final class AssociativeModel {
    private final int f, h, d;
    final Param w1, b1, w2, b2, wk;
    final ParamStore store = new ParamStore();
    private long version = 0;

    public AssociativeModel(int inputDim, int hidden, int keyDim, long seed) {
        f = inputDim; h = hidden; d = keyDim;
        Random rnd = new Random(seed);
        w1 = store.add(Param.xavier("w1", f, h, rnd));
        b1 = store.add(Param.constant("b1", 1, h, 0));
        w2 = store.add(Param.constant("w2", h, 1, 0));
        b2 = store.add(Param.constant("b2", 1, 1, 0));
        wk = store.add(Param.normal("wk", f, d, 0.3, rnd));
    }

    public int inputDim() { return f; }
    public int keyDim() { return d; }
    public ParamStore store() { return store; }
    public long version() { return version; }
    void bump() { version++; }

    /** Tete parametrique g(x) (sans memoire). */
    public double head(double[] x) {
        double out = b2.v[0];
        for (int j = 0; j < h; j++) {
            double s = b1.v[j];
            for (int i = 0; i < f; i++) s += x[i] * w1.v[i * h + j];
            out += Math.tanh(s) * w2.v[j];
        }
        return out;
    }

    public double[] key(double[] x) {
        double[] k = new double[d];
        for (int i = 0; i < f; i++) { double xi = x[i]; if (xi != 0) for (int j = 0; j < d; j++) k[j] += xi * wk.v[i * d + j]; }
        return k;
    }

    private void refresh(EpisodicMemory.Entry e) {
        if (e.cacheVersion == version) return;
        e.key = key(e.vector());
        e.residual = e.record().consequence - head(e.vector());
        e.cacheVersion = version;
    }

    /** Poids d'attention (derniere case = logit nul) sur la memoire pour la requete x. */
    public double[] attention(double[] x, List<EpisodicMemory.Entry> mem) {
        int m = mem.size();
        double[] q = key(x), a = new double[m + 1];
        double mx = 0;
        for (int j = 0; j < m; j++) {
            EpisodicMemory.Entry e = mem.get(j); refresh(e);
            double s = 0; for (int i = 0; i < d; i++) s += q[i] * e.key[i];
            a[j] = s; mx = Math.max(mx, s);
        }
        a[m] = 0;
        double z = 0;
        for (int j = 0; j <= m; j++) { a[j] = Math.exp(a[j] - mx); z += a[j]; }
        for (int j = 0; j <= m; j++) a[j] /= z;
        return a;
    }

    /** Prediction complete (tete + residu episodique). */
    public double predict(double[] x, List<EpisodicMemory.Entry> mem) {
        double g = head(x);
        if (mem.isEmpty()) return g;
        double[] a = attention(x, mem);
        double r = 0;
        for (int j = 0; j < mem.size(); j++) r += a[j] * mem.get(j).residual;
        return g + r;
    }

    /** Graphe differentiable de la perte de rejeu sur (lot, memoire de reference disjointe) : MSE(g(xb),yb) + MSE(prediction avec residus, yb). */
    public Mat replayLoss(double[][] xb, double[] yb, double[][] xm, double[] ym) {
        Mat Xb = Mat.of(xb), Xm = Mat.of(xm);
        Mat Yb = col(yb), Ym = col(ym);
        Mat gb = headMat(Xb), gm = headMat(Xm);
        Mat resid = Ops.sub(Ym, gm);                                     // [M x 1]
        Mat s = Ops.matmul(Ops.matmul(Xb, wk), Ops.transpose(Ops.matmul(Xm, wk)));   // [B x M]
        Mat zeros = new Mat(xb.length, 1);
        Mat a = Ops.softmaxRows(Ops.concatCols(List.of(s, zeros)));
        Mat aM = Ops.sliceCols(a, 0, xm.length);
        Mat pred = Ops.add(gb, Ops.matmul(aM, resid));
        return Ops.add(Ops.mse(gb, Yb), Ops.mse(pred, Yb));
    }

    private Mat headMat(Mat X) { return Ops.addRow(Ops.matmul(Ops.tanh(Ops.addRow(Ops.matmul(X, w1), b1)), w2), b2); }
    private static Mat col(double[] v) { Mat m = new Mat(v.length, 1); System.arraycopy(v, 0, m.v, 0, v.length); return m; }

    /** Remet les poids a l'etat initial de tete nulle (utile pour REPLAY_OFF : tete = 0, cles = initiales). */
    public List<double[]> snapshot() { return store.snapshot(); }
}
