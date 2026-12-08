package fr.rcrn.arc;

import fr.rcrn.neural.ad.*;
import java.util.*;

/** RCRN effect-prediction network for ARC-AGI-3 (docs/ARC3_RCRN_PREREGISTRATION_2026-11-29.md), built on the RCRN Java autodiff.
 * Input per candidate action: its own features, the mean features of candidates of the same colour and of the whole scene
 * (DeepSets-style relational context; zeroed when relational=false). Two sigmoid outputs: P(the action changes the state) and
 * P(it leads to a never-seen state), and optionally (v4) a third: P(it makes progress toward the goal inferred by GoalModel), trained
 * only on transitions observed while a goal hypothesis exists. Trained online, only on transitions actually executed
 * (efference copy vs. observed outcome). */
public final class ArcNet implements CognitiveMap.Prior {
    public static final int F = 38, IN = 3 * F, H1 = 64, H2 = 32, BUF = 2000, TRAIN_EVERY = 8, STEPS = 4, BATCH = 64, READY = 30, REFRESH = 64;
    public static final double LR = 0.01;
    final ParamStore ps = new ParamStore(); final Param w1, b1, w2, b2, w3, b3; final boolean relational; final Random rnd; final int outputs;
    /** Raw features per candidate (F, or F + extra features in v5) and network input size (3 x features). */
    public final int features, in;
    final double[][] bx = new double[BUF][]; final double[][] by = new double[BUF][]; int seen = 0, version = 0;

    public ArcNet(boolean relational, long seed) { this(relational, seed, 2); }
    public ArcNet(boolean relational, long seed, int outputs) { this(relational, seed, outputs, F); }
    public ArcNet(boolean relational, long seed, int outputs, int features) {
        this.relational = relational; this.outputs = outputs; this.features = features; in = 3 * features; rnd = new Random(seed);
        w1 = ps.add(Param.xavier("arc.w1", in, H1, rnd)); b1 = ps.add(Param.constant("arc.b1", 1, H1, 0));
        w2 = ps.add(Param.xavier("arc.w2", H1, H2, rnd)); b2 = ps.add(Param.constant("arc.b2", 1, H2, 0));
        w3 = ps.add(Param.xavier("arc.w3", H2, outputs, rnd)); b3 = ps.add(Param.constant("arc.b3", 1, outputs, 0));
    }
    Mat logits(Mat x) { Mat h = Ops.relu(Ops.addRow(Ops.matmul(x, w1), b1)); h = Ops.relu(Ops.addRow(Ops.matmul(h, w2), b2)); return Ops.addRow(Ops.matmul(h, w3), b3); }

    /** Relational inputs (n x IN) from raw candidate features (n x F); kind[i] groups candidates (colour, or -1 for simple actions). */
    public double[][] inputs(double[][] f, int[] kind) {
        final int F = features; int n = f.length; double[][] x = new double[n][in]; double[] all = new double[F]; Map<Integer,double[]> sum = new HashMap<>(); Map<Integer,Integer> cnt = new HashMap<>();
        for (int i = 0; i < n; i++) { double[] s = sum.computeIfAbsent(kind[i], k -> new double[F]); cnt.merge(kind[i], 1, Integer::sum);
            for (int j = 0; j < F; j++) { s[j] += f[i][j]; all[j] += f[i][j]; } }
        for (int i = 0; i < n; i++) { System.arraycopy(f[i], 0, x[i], 0, F);
            if (!relational) continue; double[] s = sum.get(kind[i]); int c = cnt.get(kind[i]);
            for (int j = 0; j < F; j++) { x[i][F + j] = s[j] / c; x[i][2 * F + j] = all[j] / n; } }
        return x;
    }
    @Override public boolean ready() { return seen >= READY; }
    @Override public int version() { return version; }
    /** Rows: {P(change), P(novel)[, P(progress)]}. */
    @Override public double[][] predict(double[][] x) {
        if (x.length == 0) return new double[0][outputs]; Tape.reset(); Mat l = logits(Mat.of(x)); Tape.reset();
        double[][] p = new double[x.length][outputs]; for (int i = 0; i < x.length; i++) for (int k = 0; k < outputs; k++) p[i][k] = 1 / (1 + Math.exp(-l.v[i * outputs + k])); return p;
    }
    /** Adds one executed transition; trains every TRAIN_EVERY transitions on replayed mini-batches. */
    public void observe(double[] x, boolean changed, boolean novel) { observe(x, changed, novel, Double.NaN); }
    /** progress: 1/0, or NaN when unknown (no gradient on that output). */
    @Override public void observe(double[] x, boolean changed, boolean novel, double progress) {
        bx[seen % BUF] = x; by[seen % BUF] = outputs == 2 ? new double[]{changed ? 1 : 0, novel ? 1 : 0} : new double[]{changed ? 1 : 0, novel ? 1 : 0, progress}; seen++;
        if (seen % TRAIN_EVERY == 0) train();
        if (seen % REFRESH == 0) version++;
    }
    void train() {
        int n = Math.min(seen, BUF);
        for (int s = 0; s < STEPS; s++) { double[][] xb = new double[BATCH][]; double[] yb = new double[BATCH * outputs];
            for (int i = 0; i < BATCH; i++) { int k = rnd.nextInt(n); xb[i] = bx[k]; for (int o = 0; o < outputs; o++) yb[outputs * i + o] = by[k][o]; }
            Tape.reset(); ps.zeroGrad(); Mat l = logits(Mat.of(xb));
            for (int i = 0; i < yb.length; i++) if (Double.isNaN(yb[i])) yb[i] = 1 / (1 + Math.exp(-l.v[i])); // unknown label: target = prediction, zero gradient
            Mat loss = Ops.bceLogits(l, yb); Tape.backward(loss); ps.clipGlobalNorm(5); ps.adamStep(LR); Tape.reset(); }
    }
}
