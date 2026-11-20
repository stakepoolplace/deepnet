package fr.rcrn.unit;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.attention.ContextualAttention;
import fr.rcrn.neural.ad.*;

import java.util.Random;

import org.junit.jupiter.api.Test;

public class ContextualAttentionTest {

    private static Mat rnd(int r, int c, long seed) {
        Random x = new Random(seed);
        Mat m = new Mat(r, c);
        for (int i = 0; i < m.v.length; i++) m.v[i] = x.nextGaussian();
        return m;
    }

    private static double[][][] relFeatures(int nRel, int nq, int nk, long seed) {
        Random x = new Random(seed);
        double[][][] r = new double[nRel][nq][nk];
        for (double[][] a : r) for (double[] b : a) for (int j = 0; j < nk; j++) b[j] = x.nextInt(3) == 0 ? 1 : 0;
        return r;
    }

    @Test
    public void testGradientsOfAllBiasTermsAreExact() {
        ParamStore ps = new ParamStore();
        ContextualAttention att = new ContextualAttention(ps, "att", 8, 2, 3, true, true, new Random(1));
        Mat q = rnd(2, 8, 1), k = rnd(5, 8, 2), ctx = rnd(1, 8, 3), goal = rnd(1, 8, 4), tgt = rnd(2, 8, 5);
        double[][][] rel = relFeatures(3, 2, 5, 6);
        boolean[] mask = { true, true, false, true, true };
        double e = GradCheck.maxRelError(() -> Ops.mse(att.forward(q, k, rel, ctx, goal, mask).out, tgt), ps, 40, 9);
        assertTrue(e < 1e-6, "erreur relative " + e);
    }

    @Test
    public void testWeightsAreDistributionsAndMaskedKeysGetNoMass() {
        ParamStore ps = new ParamStore();
        ContextualAttention att = new ContextualAttention(ps, "att", 8, 4, 2, true, true, new Random(2));
        boolean[] mask = { true, false, true, true };
        ContextualAttention.Result r = att.forward(rnd(3, 8, 7), rnd(4, 8, 8), relFeatures(2, 3, 4, 9), rnd(1, 8, 10), rnd(1, 8, 11), mask);
        for (int i = 0; i < 3; i++) {
            double s = 0;
            for (int j = 0; j < 4; j++) s += r.weights.get(i, j);
            assertEquals(1.0, s, 1e-9);
            assertTrue(r.weights.get(i, 1) < 1e-8, "clé masquée : " + r.weights.get(i, 1));
        }
    }

    @Test
    public void testRelationBiasMovesAttentionToTheRelatedConcept() {
        ParamStore ps = new ParamStore();
        ContextualAttention att = new ContextualAttention(ps, "att", 8, 2, 1, true, false, new Random(3));
        Mat q = rnd(1, 8, 12), k = rnd(4, 8, 13);
        double[][][] none = new double[1][1][4], onJ2 = new double[1][1][4];
        onJ2[0][0][2] = 1.0;
        for (Param p : ps.all()) if (p.name.endsWith("theta")) java.util.Arrays.fill(p.v, 0.0);
        double before = att.forward(q, k, onJ2, null, null, null).weights.get(0, 2);   // theta = 0 : aucun effet
        for (Param p : ps.all()) if (p.name.endsWith("theta")) java.util.Arrays.fill(p.v, 4.0);
        double after = att.forward(q, k, onJ2, null, null, null).weights.get(0, 2);
        double unflagged = att.forward(q, k, none, null, null, null).weights.get(0, 2);
        assertTrue(after > before + 0.3, "le biais de relation doit concentrer l'attention : " + before + " -> " + after);
        assertEquals(before, unflagged, 1e-9, "sans relation le biais ne doit rien changer, même avec theta élevé");
    }

    @Test
    public void testVariantWithoutContextualMechanismHasFewerParameters() {
        ParamStore a = new ParamStore(), b = new ParamStore();
        new ContextualAttention(a, "x", 16, 4, 5, true, true, new Random(1));
        new ContextualAttention(b, "x", 16, 4, 5, false, false, new Random(1));
        assertTrue(a.count() > b.count());
    }
}
