package fr.rcrn.cogloop.memory;

import fr.rcrn.neural.ad.*;
import org.junit.jupiter.api.Test;

import java.util.*;

import static fr.rcrn.cogloop.memory.MemoryTestSupport.*;
import static org.junit.jupiter.api.Assertions.*;

class ModelAndReplayTest {
    private static final int F = 10;

    private static EpisodicMemory toyMemory(int n, long seed) {
        EpisodicMemory m = new EpisodicMemory(n, new RetentionPolicy.Fifo(), 1);
        Random r = new Random(seed);
        for (int i = 0; i < n; i++) { double[] x = randomX(r, F); m.offer(rec(i, x, Math.max(0, Math.min(1, 0.8 * x[4] + 0.2 * x[1]))), 0); }
        return m;
    }

    @Test void replayLossGradientsMatchFiniteDifferences() {
        AssociativeModel model = new AssociativeModel(F, 5, 3, 11);
        Random r = new Random(12);
        for (Param p : model.store().all()) for (int i = 0; i < p.v.length; i++) p.v[i] += 0.3 * r.nextGaussian();   // sortir de la tete nulle
        double[][] xb = new double[4][], xm = new double[6][]; double[] yb = new double[4], ym = new double[6];
        for (int i = 0; i < 4; i++) { xb[i] = randomX(r, F); yb[i] = r.nextDouble(); }
        for (int i = 0; i < 6; i++) { xm[i] = randomX(r, F); ym[i] = r.nextDouble(); }
        Tape.reset(); model.store().zeroGrad();
        Tape.backward(model.replayLoss(xb, yb, xm, ym));
        int checked = 0;
        for (Param p : model.store().all()) {
            double[] g = p.g.clone();
            for (int i = 0; i < p.v.length; i += Math.max(1, p.v.length / 7)) {
                double old = p.v[i], h = 1e-5;
                p.v[i] = old + h; Tape.reset(); double lp = model.replayLoss(xb, yb, xm, ym).scalar();
                p.v[i] = old - h; Tape.reset(); double lm = model.replayLoss(xb, yb, xm, ym).scalar();
                p.v[i] = old;
                double fd = (lp - lm) / (2 * h);
                assertEquals(fd, g[i], 1e-6 + 1e-4 * Math.abs(fd), p.name + "[" + i + "]");
                checked++;
            }
        }
        assertTrue(checked > 20);
    }

    @Test void headIsZeroBeforeReplayAndPredictionIsPureRetrieval() {
        AssociativeModel model = new AssociativeModel(F, 5, 3, 1);
        EpisodicMemory m = toyMemory(8, 1);
        double[] x = randomX(new Random(5), F);
        assertEquals(0.0, model.head(x), 0);
        double[] a = model.attention(x, m.entries());
        double s = 0; for (double v : a) s += v;
        assertEquals(1.0, s, 1e-12);
        assertEquals(9, a.length);
        double manual = 0; for (int j = 0; j < 8; j++) manual += a[j] * m.entries().get(j).record().consequence;
        assertEquals(manual, model.predict(x, m.entries()), 1e-12);
        assertEquals(0.0, model.predict(x, List.of()), 0);
    }

    @Test void disabledReplayChangesNoWeight() {
        AssociativeModel model = new AssociativeModel(F, 5, 3, 1);
        List<double[]> before = model.snapshot();
        double l = new ReplayConsolidator(false, 8, 16, 0.01, 1).replay(model, toyMemory(40, 2), 50);
        assertTrue(Double.isNaN(l));
        for (int i = 0; i < before.size(); i++) assertArrayEquals(before.get(i), model.snapshot().get(i), 0);
    }

    @Test void memoryReadsAndWritesNeverChangeWeights() {
        AssociativeModel model = new AssociativeModel(F, 5, 3, 1);
        List<double[]> before = model.snapshot();
        EpisodicMemory m = toyMemory(30, 3);
        Random r = new Random(9);
        for (int i = 0; i < 30; i++) model.predict(randomX(r, F), m.entries());
        for (int i = 0; i < before.size(); i++) assertArrayEquals(before.get(i), model.snapshot().get(i), 0);
    }

    @Test void replayLearnsAndIsDeterministic() {
        EpisodicMemory mem = toyMemory(120, 4);
        double[] mse = new double[2]; List<List<double[]>> snaps = new ArrayList<>();
        for (int run = 0; run < 2; run++) {
            AssociativeModel model = new AssociativeModel(F, 8, 4, 1);
            Random r = new Random(21); double e0 = 0, e1 = 0;
            double[][] xs = new double[60][]; for (int i = 0; i < 60; i++) xs[i] = randomX(r, F);
            for (double[] x : xs) { double t = 0.8 * x[4] + 0.2 * x[1]; e0 += Math.pow(model.head(x) - t, 2) / 60; }
            new ReplayConsolidator(true, 24, 48, 0.02, 5).replay(model, mem, 400);
            for (double[] x : xs) { double t = 0.8 * x[4] + 0.2 * x[1]; e1 += Math.pow(model.head(x) - t, 2) / 60; }
            assertTrue(e1 < 0.4 * e0, "e0=" + e0 + " e1=" + e1);
            mse[run] = e1; snaps.add(model.snapshot());
        }
        assertEquals(mse[0], mse[1], 0);
        for (int i = 0; i < snaps.get(0).size(); i++) assertArrayEquals(snaps.get(0).get(i), snaps.get(1).get(i), 0);
    }
}
