package fr.rcrn.unit;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.Arrays;
import java.util.Random;

import org.junit.jupiter.api.Test;

/** Chaque opération différentiable est vérifiée par différences finies (double précision). */
public class AutodiffTest {
    private static final double TOL = 1e-6;

    private static Mat randInput(int r, int c, long seed) {
        Random rnd = new Random(seed);
        Mat m = new Mat(r, c);
        for (int i = 0; i < m.v.length; i++) m.v[i] = rnd.nextGaussian();
        return m;
    }

    @Test
    public void testAffineTanhMse() {
        Random rnd = new Random(1);
        ParamStore ps = new ParamStore();
        Mlp mlp = new Mlp(ps, "m", 4, 6, 3, rnd);
        Mat x = randInput(5, 4, 2), t = randInput(5, 3, 3);
        double e = GradCheck.maxRelError(() -> Ops.mse(mlp.forward(x), t), ps, 50, 7);
        assertTrue(e < TOL, "erreur relative " + e);
    }

    @Test
    public void testSoftmaxAndCrossEntropy() {
        Random rnd = new Random(2);
        ParamStore ps = new ParamStore();
        Linear l = new Linear(ps, "l", 4, 5, rnd);
        Mat x = randInput(3, 4, 4);
        int[] tg = { 0, 3, 4 };
        double e = GradCheck.maxRelError(() -> Ops.crossEntropyRows(l.forward(x), tg), ps, 50, 8);
        assertTrue(e < TOL, "CE : " + e);
        e = GradCheck.maxRelError(() -> Ops.nll(Ops.softmaxRows(l.forward(x)).r == 0 ? null : Ops.sliceRows(Ops.softmaxRows(l.forward(x)), 1, 2), 2), ps, 50, 9);
        assertTrue(e < TOL, "NLL softmax : " + e);
    }

    @Test
    public void testLayerNorm() {
        Random rnd = new Random(3);
        ParamStore ps = new ParamStore();
        Linear l = new Linear(ps, "l", 4, 6, rnd);
        LayerNormLayer ln = new LayerNormLayer(ps, "ln", 6);
        for (Param p : ps.all()) if (p.name.endsWith("gamma")) for (int i = 0; i < p.v.length; i++) p.v[i] = 0.5 + rnd.nextDouble();
        Mat x = randInput(3, 4, 5), t = randInput(3, 6, 6);
        double e = GradCheck.maxRelError(() -> Ops.mse(ln.forward(l.forward(x)), t), ps, 60, 10);
        assertTrue(e < TOL, "LayerNorm : " + e);
    }

    @Test
    public void testStructuralOps() {
        Random rnd = new Random(4);
        ParamStore ps = new ParamStore();
        Embedding emb = new Embedding(ps, "e", 7, 4, rnd);
        Linear l = new Linear(ps, "l", 8, 4, rnd);
        Mat t = randInput(1, 4, 11);
        double e = GradCheck.maxRelError(() -> {
            Mat g = emb.lookup(1, 3, 3, 6);                                        // [4x4], lignes répétées
            Mat both = Ops.concatCols(Arrays.asList(Ops.sliceRows(g, 0, 2), Ops.sliceRows(g, 2, 4))); // [2x8]
            Mat y = l.forward(both);                                               // [2x4]
            Mat z = Ops.add(Ops.sumRows(Ops.transpose(Ops.transpose(y))), Ops.meanRows(g));
            Mat r = Ops.reshape(Ops.concatRows(Arrays.asList(z, Ops.sliceRows(y, 0, 1))), 1, 8);
            return Ops.mse(Ops.sliceCols(r, 2, 6), t);
        }, ps, 40, 12);
        assertTrue(e < TOL, "structure : " + e);
    }

    @Test
    public void testElementwiseAndLosses() {
        Random rnd = new Random(5);
        ParamStore ps = new ParamStore();
        Linear l = new Linear(ps, "l", 3, 4, rnd);
        Mat x = randInput(2, 3, 13);
        double[] tgt = { 1, 0, 1, 1, 0, 0, 1, 0 };
        double e = GradCheck.maxRelError(() -> {
            Mat a = l.forward(x);
            Mat b = Ops.sigmoid(Ops.scale(a, 0.7));
            Mat c = Ops.mul(Ops.relu(a), b);
            Mat d = Ops.sub(c, Ops.tanh(a));
            return Ops.add(Ops.bceLogits(d, tgt), Ops.scale(Ops.meanAll(Ops.mul(d, d)), 0.3));
        }, ps, 40, 14);
        assertTrue(e < TOL, "élémentaire/pertes : " + e);
    }

    @Test
    public void testAdamMinimisesAndClippingBoundsTheNorm() {
        ParamStore ps = new ParamStore();
        Param w = ps.add(Param.constant("w", 1, 3, 2.0));
        Mat target = Mat.row(-1, 0.5, 3);
        double first = 0, last = 0;
        for (int it = 0; it < 400; it++) {
            Tape.reset();
            ps.zeroGrad();
            Mat l = Ops.mse(w, target);
            if (it == 0) first = l.scalar();
            last = l.scalar();
            Tape.backward(l);
            ps.adamStep(0.05);
        }
        assertTrue(last < 1e-6 && first > 1, "Adam doit converger : " + first + " -> " + last);
        // clipping
        Tape.reset();
        ps.zeroGrad();
        Mat l = Ops.scale(Ops.sumAll(w), 1000);
        Tape.backward(l);
        double before = ps.clipGlobalNorm(1.0);
        assertTrue(before > 1000 && Math.abs(ps.gradNorm() - 1.0) < 1e-9, "norme avant " + before + ", après " + ps.gradNorm());
    }

    @Test
    public void testShapeErrorsAreExplicit() {
        assertThrows(IllegalArgumentException.class, () -> Ops.matmul(new Mat(2, 3), new Mat(2, 3)));
        assertThrows(IllegalArgumentException.class, () -> Ops.add(new Mat(2, 3), new Mat(3, 2)));
        assertThrows(IllegalArgumentException.class, () -> Ops.addRow(new Mat(2, 3), new Mat(1, 2)));
    }
}
