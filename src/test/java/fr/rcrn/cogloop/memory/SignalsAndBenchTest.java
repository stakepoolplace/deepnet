package fr.rcrn.cogloop.memory;

import fr.rcrn.cogloop.memory.bench.*;
import org.junit.jupiter.api.Test;

import java.util.*;

import static fr.rcrn.cogloop.memory.MemoryTestSupport.*;
import static org.junit.jupiter.api.Assertions.*;

class SignalsAndBenchTest {
    private static final int F = 10;

    @Test void signalOfAnEpisodeDoesNotDependOnTheFuture() {
        Random r = new Random(1);
        List<EpisodeRecord> stream = new ArrayList<>();
        for (int i = 0; i < 60; i++) stream.add(rec(i, randomX(r, F), r.nextDouble()));
        double[][] sig = new double[2][];
        for (int run = 0; run < 2; run++) {
            AssociativeModel model = new AssociativeModel(F, 5, 3, 1);
            EpisodicMemory m = new EpisodicMemory(8, new RetentionPolicy.TopScore(), 1);
            ReplayConsolidator rep = new ReplayConsolidator(true, 8, 8, 0.02, 3);
            for (int i = 0; i < 30; i++) {
                Signals s = SignalComputer.compute(stream.get(i), m.entries(), model);
                m.offer(stream.get(i), s.surprise() + s.novelty());
                if (i % 10 == 9) rep.replay(model, m, 10);
            }
            // a l'instant 30 : on calcule le signal de l'episode 30 ; l'avenir (31..59) differe entre les deux runs MAIS n'a pas encore ete vu
            sig[run] = SignalComputer.compute(stream.get(30), m.entries(), model).vector();
            // pertuber le futur apres coup ne change rien a ce qui a ete calcule
            for (int i = 31; i < 60; i++) m.offer(rec(i, randomX(new Random(run * 100 + i), F), run), run);
        }
        assertArrayEquals(sig[0], sig[1], 0);
    }

    @Test void signalDefinitionsByHand() {
        AssociativeModel model = new AssociativeModel(F, 5, 3, 1);
        EpisodeRecord e = rec(0, randomX(new Random(1), F), 0.6);
        Signals s = SignalComputer.compute(e, List.of(), model);
        assertEquals(1.0, s.novelty(), 0, "memoire vide : tout est nouveau");
        assertEquals(0.6, s.surprise(), 1e-12, "tete nulle, pas de memoire : prediction 0");
        assertEquals(0.6, s.cost(), 1e-12);
        assertEquals(0.5, s.utility(), 1e-12);
        EpisodicMemory m = new EpisodicMemory(4, new RetentionPolicy.Fifo(), 1);
        m.offer(e, 0);
        assertEquals(0.0, SignalComputer.compute(e, m.entries(), model).novelty(), 1e-12, "doublon exact : nouveaute 0");
    }

    @Test void standardizerUsesOnlyThePast() {
        SaliencyScorer.Standardizer s = new SaliencyScorer.Standardizer();
        assertArrayEquals(new double[4], s.apply(new double[] { 1, 1, 1, 1 }), 0);
        s.update(new double[] { 0, 0, 0, 0 }); s.update(new double[] { 1, 1, 1, 1 });
        double[] z = s.apply(new double[] { 1, 1, 1, 1 });
        assertTrue(z[0] > 0.5);
    }

    @Test void scorersAreParametricAndMaskable() {
        boolean[] mask = { true, false, true, true };
        SaliencyScorer lin = SaliencyScorer.Linear.equalWeights(mask);
        assertEquals(1 + 3 + 4, lin.score(new double[] { 1, 99, 3, 4 }), 1e-12);
        SaliencyScorer mlp = SaliencyScorer.Mlp.random(4, new Random(1), 0.5, mask);
        double a = mlp.score(new double[] { 1, 0, 3, 4 }), b = mlp.score(new double[] { 1, 99, 3, 4 });
        assertEquals(a, b, 0, "signal masque : sans effet");
        SaliencyScorer c = mlp.copy(); c.setParams(new double[mlp.params().length]);
        assertEquals(0, c.score(new double[] { 1, 2, 3, 4 }), 0);
        assertNotEquals(0, mlp.score(new double[] { 1, 2, 3, 4 }), 0);
    }

    @Test void streamIsDeterministicAndRecordsHideTruth() {
        Stream.PoolData pool = synthPool(300, 1);
        Setup su = new Setup(); su.n = 400; su.noise = 0.3;
        Stream a = Stream.draw(pool, su, 5), b = Stream.draw(pool, su, 5), c = Stream.draw(pool, su, 6);
        assertArrayEquals(a.observed, b.observed, 0);
        assertFalse(Arrays.equals(a.observed, c.observed));
        int nz = 0; for (boolean x : a.noise) if (x) nz++;
        assertEquals(0.3, nz / 400.0, 0.07);
        for (int i = 0; i < a.size(); i++) {
            EpisodeRecord r = a.record(i, false);
            assertEquals(a.observed[i], r.consequence, 0);
            if (!a.noise[i]) assertEquals(a.d[i].cleanY(), r.consequence, 0);
            assertEquals(a.d[i].source(), r.provenance.source());
            assertEquals(i, r.provenance.streamIndex());
        }
    }

    @Test void pipelineIsDeterministicAndRespectsCapacity() {
        Stream.PoolData pool = synthPool(300, 2);
        Setup su = new Setup(); su.n = 400; su.k = 20; su.noise = 0.3; su.blockSize = 100; su.stepsPerBlock = 5; su.finalSteps = 10;
        Stream st = Stream.draw(pool, su, 3);
        Random r = new Random(1);
        List<ProbeSet.Probe> ps = new ArrayList<>();
        for (int i = 0; i < 30; i++) { double[][] x = new double[4][]; int[] g = new int[4]; for (int j = 0; j < 4; j++) { x[j] = randomX(r, 19); g[j] = j == 0 ? 0 : 3; } ps.add(new ProbeSet.Probe("ID", "p" + i, x, g)); }
        Map<String, ProbeSet> probes = Map.of("ID", new ProbeSet(ps));
        for (Arm arm : List.of(Arm.uniform(), Arm.fifo(), Arm.single("S", Signals.SURPRISE), Arm.scored("L", SaliencyScorer.Linear.equalWeights(new boolean[] { true, true, true, true }), true))) {
            Pipeline.Result a = Pipeline.run(arm, su, st, probes, 7), b = Pipeline.run(arm, su, st, probes, 7);
            assertEquals(a.acc("ID"), b.acc("ID"), 0, arm.name);
            assertEquals(a.noiseShare, b.noiseShare, 0);
            assertTrue(a.retained <= 20);
            assertEquals(20, a.retained);
        }
    }

    @Test void errorOnlyRetentionIsTheTrap() {
        Stream.PoolData pool = synthPool(500, 3);
        Setup su = new Setup(); su.n = 900; su.k = 40; su.noise = 0.3; su.blockSize = 300; su.stepsPerBlock = 2; su.finalSteps = 2;
        Stream st = Stream.draw(pool, su, 4);
        Map<String, ProbeSet> probes = Map.of();
        Pipeline.Result u = Pipeline.run(Arm.uniform(), su, st, probes, 1), e = Pipeline.run(Arm.single("E", Signals.COST), su, st, probes, 1);
        assertTrue(e.noiseShare > u.noiseShare + 0.2, "retenir le cout d'erreur seul aspire le bruit : " + e.noiseShare + " vs " + u.noiseShare);
        assertEquals(0.3, u.streamNoiseRate, 0.05);
    }

    @Test void oracleNeverSelectsNoiseAndIsDeterministic() {
        Stream.PoolData pool = synthPool(200, 4);
        Setup su = new Setup(); su.n = 300; su.noise = 0.3;
        Stream st = Stream.draw(pool, su, 2);
        Random r = new Random(1);
        List<ProbeSet.Probe> ps = new ArrayList<>();
        for (int i = 0; i < 20; i++) { double[][] x = new double[3][]; int[] g = new int[3]; for (int j = 0; j < 3; j++) { x[j] = randomX(r, 19); g[j] = (int) (8 * x[j][9]); } ps.add(new ProbeSet.Probe("ID", "p" + i, x, g)); }
        boolean[] k1 = Oracle.select(st, 25, new ProbeSet(ps)), k2 = Oracle.select(st, 25, new ProbeSet(ps));
        assertArrayEquals(k1, k2);
        int n = 0; for (int i = 0; i < k1.length; i++) if (k1[i]) { n++; assertFalse(st.noise[i]); }
        assertEquals(25, n);
    }

    @Test void signFlipExactTestAndEs() {
        assertEquals(1.0 / 1024, Stats.signFlipP(new double[] { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 }), 1e-15);
        assertEquals(1.0, Stats.signFlipP(new double[] { 0, 0, 0, 0 }), 0);
        assertEquals(0.75, Stats.signFlipP(new double[] { 1, -1 }), 1e-12);
        Es.Result r1 = Es.train(new double[] { 2, -2, 1 }, 12, 4, 30, 0.5, 0.95, t -> -(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]), 3);
        Es.Result r2 = Es.train(new double[] { 2, -2, 1 }, 12, 4, 30, 0.5, 0.95, t -> -(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]), 3);
        assertTrue(r1.finalFitness() > r1.initFitness() + 3);
        assertArrayEquals(r1.mean(), r2.mean(), 0);
    }
}
