package fr.rcrn.neural.ad;

import java.util.List;

/** Opérations différentiables sur Mat. Chaque opération enregistre sa rétropropagation sur le ruban. */
public final class Ops {
    private Ops() { }

    private static Mat make(int r, int c, boolean ng, Runnable back) {
        Mat m = new Mat(r, c, ng);
        if (ng) { m.back = back; }
        return m;
    }

    private static Mat out(int r, int c, Mat... parents) {
        boolean ng = false;
        for (Mat p : parents) ng |= p.needsGrad;
        return new Mat(r, c, ng);
    }

    private static void rec(Mat m, Runnable back) {
        if (m.needsGrad) { m.back = back; Tape.record(m); }
    }

    private static void same(Mat a, Mat b, String op) {
        if (a.r != b.r || a.c != b.c) throw new IllegalArgumentException(op + " : formes " + a.r + "x" + a.c + " et " + b.r + "x" + b.c);
    }

    public static Mat constant(double[][] a) { return Mat.of(a); }

    public static Mat matmul(Mat a, Mat b) {
        if (a.c != b.r) throw new IllegalArgumentException("matmul : " + a.r + "x" + a.c + " · " + b.r + "x" + b.c);
        final int m = a.r, k = a.c, n = b.c;
        Mat o = out(m, n, a, b);
        for (int i = 0; i < m; i++)
            for (int p = 0; p < k; p++) {
                double x = a.v[i * k + p];
                if (x == 0) continue;
                for (int j = 0; j < n; j++) o.v[i * n + j] += x * b.v[p * n + j];
            }
        rec(o, () -> {
            if (a.needsGrad) for (int i = 0; i < m; i++) for (int p = 0; p < k; p++) {
                double s = 0;
                for (int j = 0; j < n; j++) s += o.g[i * n + j] * b.v[p * n + j];
                a.g[i * k + p] += s;
            }
            if (b.needsGrad) for (int p = 0; p < k; p++) for (int j = 0; j < n; j++) {
                double s = 0;
                for (int i = 0; i < m; i++) s += a.v[i * k + p] * o.g[i * n + j];
                b.g[p * n + j] += s;
            }
        });
        return o;
    }

    public static Mat add(Mat a, Mat b) {
        same(a, b, "add");
        Mat o = out(a.r, a.c, a, b);
        for (int i = 0; i < o.v.length; i++) o.v[i] = a.v[i] + b.v[i];
        rec(o, () -> {
            if (a.needsGrad) for (int i = 0; i < o.g.length; i++) a.g[i] += o.g[i];
            if (b.needsGrad) for (int i = 0; i < o.g.length; i++) b.g[i] += o.g[i];
        });
        return o;
    }

    public static Mat sub(Mat a, Mat b) {
        same(a, b, "sub");
        Mat o = out(a.r, a.c, a, b);
        for (int i = 0; i < o.v.length; i++) o.v[i] = a.v[i] - b.v[i];
        rec(o, () -> {
            if (a.needsGrad) for (int i = 0; i < o.g.length; i++) a.g[i] += o.g[i];
            if (b.needsGrad) for (int i = 0; i < o.g.length; i++) b.g[i] -= o.g[i];
        });
        return o;
    }

    /** a [m×n] + b [1×n] diffusé sur les lignes. */
    public static Mat addRow(Mat a, Mat b) {
        if (b.r != 1 || b.c != a.c) throw new IllegalArgumentException("addRow : " + a.r + "x" + a.c + " + " + b.r + "x" + b.c);
        Mat o = out(a.r, a.c, a, b);
        for (int i = 0; i < a.r; i++) for (int j = 0; j < a.c; j++) o.v[i * a.c + j] = a.v[i * a.c + j] + b.v[j];
        rec(o, () -> {
            for (int i = 0; i < a.r; i++) for (int j = 0; j < a.c; j++) {
                double gi = o.g[i * a.c + j];
                if (a.needsGrad) a.g[i * a.c + j] += gi;
                if (b.needsGrad) b.g[j] += gi;
            }
        });
        return o;
    }

    public static Mat mul(Mat a, Mat b) {
        same(a, b, "mul");
        Mat o = out(a.r, a.c, a, b);
        for (int i = 0; i < o.v.length; i++) o.v[i] = a.v[i] * b.v[i];
        rec(o, () -> {
            if (a.needsGrad) for (int i = 0; i < o.g.length; i++) a.g[i] += o.g[i] * b.v[i];
            if (b.needsGrad) for (int i = 0; i < o.g.length; i++) b.g[i] += o.g[i] * a.v[i];
        });
        return o;
    }

    public static Mat scale(Mat a, double s) {
        Mat o = out(a.r, a.c, a);
        for (int i = 0; i < o.v.length; i++) o.v[i] = a.v[i] * s;
        rec(o, () -> { if (a.needsGrad) for (int i = 0; i < o.g.length; i++) a.g[i] += o.g[i] * s; });
        return o;
    }

    public static Mat tanh(Mat a) {
        Mat o = out(a.r, a.c, a);
        for (int i = 0; i < o.v.length; i++) o.v[i] = Math.tanh(a.v[i]);
        rec(o, () -> { if (a.needsGrad) for (int i = 0; i < o.g.length; i++) a.g[i] += o.g[i] * (1 - o.v[i] * o.v[i]); });
        return o;
    }

    public static Mat relu(Mat a) {
        Mat o = out(a.r, a.c, a);
        for (int i = 0; i < o.v.length; i++) o.v[i] = Math.max(0, a.v[i]);
        rec(o, () -> { if (a.needsGrad) for (int i = 0; i < o.g.length; i++) if (a.v[i] > 0) a.g[i] += o.g[i]; });
        return o;
    }

    public static Mat sigmoid(Mat a) {
        Mat o = out(a.r, a.c, a);
        for (int i = 0; i < o.v.length; i++) o.v[i] = 1.0 / (1.0 + Math.exp(-a.v[i]));
        rec(o, () -> { if (a.needsGrad) for (int i = 0; i < o.g.length; i++) a.g[i] += o.g[i] * o.v[i] * (1 - o.v[i]); });
        return o;
    }

    /** log(a + eps) élément par élément (a >= 0) : a priori de proximité stabilisé ; l'epsilon garantit une influence résiduelle non nulle. */
    public static Mat logEps(Mat a, double eps) {
        Mat o = out(a.r, a.c, a);
        for (int i = 0; i < o.v.length; i++) o.v[i] = Math.log(Math.max(a.v[i], 0.0) + eps);
        rec(o, () -> { if (a.needsGrad) for (int i = 0; i < o.g.length; i++) a.g[i] += o.g[i] / (Math.max(a.v[i], 0.0) + eps); });
        return o;
    }

    /** Normalisation L1 de chaque ligne (entrées >= 0) : a_ij / (somme_j a_ij + 1e-12). */
    public static Mat normRows(Mat a) {
        Mat o = out(a.r, a.c, a);
        final double[] s = new double[a.r];
        for (int i = 0; i < a.r; i++) {
            for (int j = 0; j < a.c; j++) s[i] += a.v[i * a.c + j];
            s[i] += 1e-12;
            for (int j = 0; j < a.c; j++) o.v[i * a.c + j] = a.v[i * a.c + j] / s[i];
        }
        rec(o, () -> {
            if (!a.needsGrad) return;
            for (int i = 0; i < a.r; i++) {
                double dot = 0;
                for (int j = 0; j < a.c; j++) dot += o.g[i * a.c + j] * o.v[i * a.c + j];
                for (int j = 0; j < a.c; j++) a.g[i * a.c + j] += (o.g[i * a.c + j] - dot) / s[i];
            }
        });
        return o;
    }

    public static Mat transpose(Mat a) {
        Mat o = out(a.c, a.r, a);
        for (int i = 0; i < a.r; i++) for (int j = 0; j < a.c; j++) o.v[j * a.r + i] = a.v[i * a.c + j];
        rec(o, () -> { if (a.needsGrad) for (int i = 0; i < a.r; i++) for (int j = 0; j < a.c; j++) a.g[i * a.c + j] += o.g[j * a.r + i]; });
        return o;
    }

    public static Mat reshape(Mat a, int r, int c) {
        if (r * c != a.v.length) throw new IllegalArgumentException("reshape incompatible");
        Mat o = out(r, c, a);
        System.arraycopy(a.v, 0, o.v, 0, a.v.length);
        rec(o, () -> { if (a.needsGrad) for (int i = 0; i < o.g.length; i++) a.g[i] += o.g[i]; });
        return o;
    }

    /** Softmax par ligne (stable numériquement). */
    public static Mat softmaxRows(Mat a) {
        Mat o = out(a.r, a.c, a);
        for (int i = 0; i < a.r; i++) {
            double mx = Double.NEGATIVE_INFINITY;
            for (int j = 0; j < a.c; j++) mx = Math.max(mx, a.v[i * a.c + j]);
            double s = 0;
            for (int j = 0; j < a.c; j++) { double e = Math.exp(a.v[i * a.c + j] - mx); o.v[i * a.c + j] = e; s += e; }
            for (int j = 0; j < a.c; j++) o.v[i * a.c + j] /= s;
        }
        rec(o, () -> {
            if (!a.needsGrad) return;
            for (int i = 0; i < a.r; i++) {
                double dot = 0;
                for (int j = 0; j < a.c; j++) dot += o.g[i * a.c + j] * o.v[i * a.c + j];
                for (int j = 0; j < a.c; j++) a.g[i * a.c + j] += o.v[i * a.c + j] * (o.g[i * a.c + j] - dot);
            }
        });
        return o;
    }

    /** LayerNorm par ligne : gamma * (x - mu) / sqrt(var + eps) + beta. gamma, beta : 1×n. */
    public static Mat layerNorm(Mat a, Mat gamma, Mat beta) {
        final double eps = 1e-5;
        final int n = a.c;
        Mat o = out(a.r, n, a, gamma, beta);
        final double[] xhat = new double[a.v.length], inv = new double[a.r];
        for (int i = 0; i < a.r; i++) {
            double mu = 0;
            for (int j = 0; j < n; j++) mu += a.v[i * n + j];
            mu /= n;
            double var = 0;
            for (int j = 0; j < n; j++) { double d = a.v[i * n + j] - mu; var += d * d; }
            var /= n;
            inv[i] = 1.0 / Math.sqrt(var + eps);
            for (int j = 0; j < n; j++) {
                xhat[i * n + j] = (a.v[i * n + j] - mu) * inv[i];
                o.v[i * n + j] = gamma.v[j] * xhat[i * n + j] + beta.v[j];
            }
        }
        rec(o, () -> {
            for (int i = 0; i < a.r; i++) {
                double sg = 0, sgx = 0;
                for (int j = 0; j < n; j++) {
                    double gj = o.g[i * n + j] * gamma.v[j];
                    sg += gj;
                    sgx += gj * xhat[i * n + j];
                    if (gamma.needsGrad) gamma.g[j] += o.g[i * n + j] * xhat[i * n + j];
                    if (beta.needsGrad) beta.g[j] += o.g[i * n + j];
                }
                if (a.needsGrad) for (int j = 0; j < n; j++) {
                    double gj = o.g[i * n + j] * gamma.v[j];
                    a.g[i * n + j] += inv[i] * (gj - sg / n - xhat[i * n + j] * sgx / n);
                }
            }
        });
        return o;
    }

    public static Mat concatCols(List<Mat> parts) {
        int r = parts.get(0).r, c = 0;
        for (Mat p : parts) { if (p.r != r) throw new IllegalArgumentException("concatCols : lignes différentes"); c += p.c; }
        Mat[] arr = parts.toArray(new Mat[0]);
        final int rr = r, cc = c;
        Mat o = out(rr, cc, arr);
        int off = 0;
        for (Mat p : parts) {
            for (int i = 0; i < rr; i++) System.arraycopy(p.v, i * p.c, o.v, i * cc + off, p.c);
            off += p.c;
        }
        rec(o, () -> {
            int of = 0;
            for (Mat p : arr) {
                if (p.needsGrad) for (int i = 0; i < rr; i++) for (int j = 0; j < p.c; j++) p.g[i * p.c + j] += o.g[i * cc + of + j];
                of += p.c;
            }
        });
        return o;
    }

    public static Mat concatRows(List<Mat> parts) {
        int c = parts.get(0).c, r = 0;
        for (Mat p : parts) { if (p.c != c) throw new IllegalArgumentException("concatRows : colonnes différentes"); r += p.r; }
        Mat[] arr = parts.toArray(new Mat[0]);
        Mat o = out(r, c, arr);
        int off = 0;
        for (Mat p : parts) { System.arraycopy(p.v, 0, o.v, off * c, p.v.length); off += p.r; }
        rec(o, () -> {
            int of = 0;
            for (Mat p : arr) {
                if (p.needsGrad) for (int i = 0; i < p.v.length; i++) p.g[i] += o.g[of * c + i];
                of += p.r;
            }
        });
        return o;
    }

    public static Mat sliceRows(Mat a, int from, int to) {
        Mat o = out(to - from, a.c, a);
        System.arraycopy(a.v, from * a.c, o.v, 0, (to - from) * a.c);
        rec(o, () -> { if (a.needsGrad) for (int i = 0; i < o.g.length; i++) a.g[from * a.c + i] += o.g[i]; });
        return o;
    }

    public static Mat sliceCols(Mat a, int from, int to) {
        int w = to - from;
        Mat o = out(a.r, w, a);
        for (int i = 0; i < a.r; i++) System.arraycopy(a.v, i * a.c + from, o.v, i * w, w);
        rec(o, () -> { if (a.needsGrad) for (int i = 0; i < a.r; i++) for (int j = 0; j < w; j++) a.g[i * a.c + from + j] += o.g[i * w + j]; });
        return o;
    }

    /** Lignes idx[k] de la table E (embedding) ; gradient en scatter-add. */
    public static Mat gatherRows(Mat table, int[] idx) {
        Mat o = out(idx.length, table.c, table);
        for (int k = 0; k < idx.length; k++) System.arraycopy(table.v, idx[k] * table.c, o.v, k * table.c, table.c);
        rec(o, () -> {
            if (table.needsGrad) for (int k = 0; k < idx.length; k++)
                for (int j = 0; j < table.c; j++) table.g[idx[k] * table.c + j] += o.g[k * table.c + j];
        });
        return o;
    }

    /** Somme sur les lignes -> 1×n. */
    public static Mat sumRows(Mat a) {
        Mat o = out(1, a.c, a);
        for (int i = 0; i < a.r; i++) for (int j = 0; j < a.c; j++) o.v[j] += a.v[i * a.c + j];
        rec(o, () -> { if (a.needsGrad) for (int i = 0; i < a.r; i++) for (int j = 0; j < a.c; j++) a.g[i * a.c + j] += o.g[j]; });
        return o;
    }

    public static Mat meanRows(Mat a) { return scale(sumRows(a), 1.0 / a.r); }

    public static Mat sumAll(Mat a) {
        Mat o = out(1, 1, a);
        double s = 0;
        for (double x : a.v) s += x;
        o.v[0] = s;
        rec(o, () -> { if (a.needsGrad) for (int i = 0; i < a.g.length; i++) a.g[i] += o.g[0]; });
        return o;
    }

    public static Mat meanAll(Mat a) { return scale(sumAll(a), 1.0 / a.v.length); }

    // ------------------------------------------------------------------ pertes
    /** Entropie croisée sur des logits [m×n] avec une cible par ligne ; moyenne sur les lignes. */
    public static Mat crossEntropyRows(Mat logits, int[] targets) {
        if (targets.length != logits.r) throw new IllegalArgumentException("cibles/lignes");
        final int m = logits.r, n = logits.c;
        final double[] p = new double[m * n];
        double loss = 0;
        for (int i = 0; i < m; i++) {
            double mx = Double.NEGATIVE_INFINITY;
            for (int j = 0; j < n; j++) mx = Math.max(mx, logits.v[i * n + j]);
            double s = 0;
            for (int j = 0; j < n; j++) s += Math.exp(logits.v[i * n + j] - mx);
            double lse = mx + Math.log(s);
            for (int j = 0; j < n; j++) p[i * n + j] = Math.exp(logits.v[i * n + j] - lse);
            loss += lse - logits.v[i * n + targets[i]];
        }
        Mat o = out(1, 1, logits);
        o.v[0] = loss / m;
        rec(o, () -> {
            if (!logits.needsGrad) return;
            for (int i = 0; i < m; i++) for (int j = 0; j < n; j++)
                logits.g[i * n + j] += o.g[0] / m * (p[i * n + j] - (j == targets[i] ? 1 : 0));
        });
        return o;
    }

    public static Mat crossEntropy(Mat logitsRow, int target) { return crossEntropyRows(logitsRow, new int[] { target }); }

    /** -log(p[idx] + eps) pour une distribution 1×n déjà normalisée (pointeurs d'attention). */
    public static Mat nll(Mat probRow, int idx) {
        final double eps = 1e-9;
        Mat o = out(1, 1, probRow);
        o.v[0] = -Math.log(probRow.v[idx] + eps);
        rec(o, () -> { if (probRow.needsGrad) probRow.g[idx] += -o.g[0] / (probRow.v[idx] + eps); });
        return o;
    }

    /** Entropie croisée binaire sur logits (moyenne) ; targets de même taille que logits. */
    public static Mat bceLogits(Mat logits, double[] targets) {
        if (targets.length != logits.v.length) throw new IllegalArgumentException("bce : tailles");
        double loss = 0;
        for (int i = 0; i < targets.length; i++) {
            double x = logits.v[i], t = targets[i];
            loss += Math.max(x, 0) - x * t + Math.log1p(Math.exp(-Math.abs(x)));
        }
        Mat o = out(1, 1, logits);
        o.v[0] = loss / targets.length;
        rec(o, () -> {
            if (!logits.needsGrad) return;
            for (int i = 0; i < targets.length; i++) {
                double s = 1.0 / (1.0 + Math.exp(-logits.v[i]));
                logits.g[i] += o.g[0] / targets.length * (s - targets[i]);
            }
        });
        return o;
    }

    public static Mat mse(Mat a, Mat b) {
        same(a, b, "mse");
        Mat o = out(1, 1, a, b);
        double s = 0;
        for (int i = 0; i < a.v.length; i++) { double d = a.v[i] - b.v[i]; s += d * d; }
        o.v[0] = s / a.v.length;
        rec(o, () -> {
            for (int i = 0; i < a.v.length; i++) {
                double d = 2.0 * (a.v[i] - b.v[i]) / a.v.length * o.g[0];
                if (a.needsGrad) a.g[i] += d;
                if (b.needsGrad) b.g[i] -= d;
            }
        });
        return o;
    }

    /** Entropie croisée à cibles douces (distribution cible par ligne) ; moyenne sur les lignes. */
    public static Mat softCrossEntropyRows(Mat logits, double[][] targets) {
        final int m = logits.r, n = logits.c;
        final double[] p = new double[m * n];
        double loss = 0;
        for (int i = 0; i < m; i++) {
            double mx = Double.NEGATIVE_INFINITY;
            for (int j = 0; j < n; j++) mx = Math.max(mx, logits.v[i * n + j]);
            double sum = 0;
            for (int j = 0; j < n; j++) sum += Math.exp(logits.v[i * n + j] - mx);
            double lse = mx + Math.log(sum);
            for (int j = 0; j < n; j++) {
                p[i * n + j] = Math.exp(logits.v[i * n + j] - lse);
                loss -= targets[i][j] * (logits.v[i * n + j] - lse);
            }
        }
        Mat o = out(1, 1, logits);
        o.v[0] = loss / m;
        rec(o, () -> {
            if (!logits.needsGrad) return;
            for (int i = 0; i < m; i++) {
                double ts = 0;
                for (int j = 0; j < n; j++) ts += targets[i][j];
                for (int j = 0; j < n; j++) logits.g[i * n + j] += o.g[0] / m * (ts * p[i * n + j] - targets[i][j]);
            }
        });
        return o;
    }

    /** Répète une ligne [1×n] sur n lignes -> [m×n] (gradient : somme sur les lignes). */
    public static Mat repeatRows(Mat row, int m) {
        if (row.r != 1) throw new IllegalArgumentException("repeatRows : une ligne attendue");
        Mat o = out(m, row.c, row);
        for (int i = 0; i < m; i++) System.arraycopy(row.v, 0, o.v, i * row.c, row.c);
        rec(o, () -> { if (row.needsGrad) for (int i = 0; i < m; i++) for (int j = 0; j < row.c; j++) row.g[j] += o.g[i * row.c + j]; });
        return o;
    }
}
