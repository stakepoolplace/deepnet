package fr.rcrn.cogloop.memory;

import fr.rcrn.context.CognitiveContext;
import fr.rcrn.context.ContextMemory;
import org.junit.jupiter.api.Test;

import java.util.*;

import static fr.rcrn.cogloop.memory.MemoryTestSupport.*;
import static org.junit.jupiter.api.Assertions.*;

class EpisodicMemoryTest {
    private static final int F = 10;

    @Test void capacityNeverExceededAndIntegrityForEveryPolicy() {
        for (RetentionPolicy p : List.of(new RetentionPolicy.TopScore(), new RetentionPolicy.Fifo(), new RetentionPolicy.Reservoir())) {
            EpisodicMemory m = new EpisodicMemory(7, p, 1);
            Random r = new Random(2);
            for (int i = 0; i < 200; i++) {
                m.offer(rec(i, randomX(r, F), r.nextDouble()), r.nextDouble());
                assertTrue(m.size() <= 7, p.name());
                assertTrue(m.checkIntegrity().isEmpty(), m.checkIntegrity().toString());
            }
            assertEquals(7, m.size());
            assertEquals(200, m.seen());
            assertEquals(200, m.size() + m.evictions() + m.rejections());
        }
    }

    @Test void topScoreEvictsLowestAndRejectsWeakerNewcomers() {
        EpisodicMemory m = new EpisodicMemory(3, new RetentionPolicy.TopScore(), 1);
        Random r = new Random(3);
        double[] sc = { 5, 1, 3 };
        for (int i = 0; i < 3; i++) m.offer(rec(i, randomX(r, F), 0), sc[i]);
        EpisodicMemory.Offer o = m.offer(rec(3, randomX(r, F), 0), 4);
        assertEquals(EpisodicMemory.Outcome.REPLACED, o.outcome());
        assertEquals("e1", o.evicted().id);
        assertEquals(EpisodicMemory.Outcome.REJECTED, m.offer(rec(4, randomX(r, F), 0), 0.5).outcome());
        assertEquals(EpisodicMemory.Outcome.REJECTED, m.offer(rec(5, randomX(r, F), 0), 3).outcome(), "egalite : on garde l'ancien");
        Set<String> ids = new TreeSet<>(); for (EpisodeRecord e : m.records()) ids.add(e.id);
        assertEquals(Set.of("e0", "e2", "e3"), ids);
    }

    @Test void fifoKeepsTheLastK() {
        EpisodicMemory m = new EpisodicMemory(4, new RetentionPolicy.Fifo(), 1);
        Random r = new Random(4);
        for (int i = 0; i < 20; i++) m.offer(rec(i, randomX(r, F), 0), 0);
        Set<String> ids = new TreeSet<>(); for (EpisodeRecord e : m.records()) ids.add(e.id);
        assertEquals(Set.of("e16", "e17", "e18", "e19"), ids);
    }

    @Test void reservoirIsUniform() {
        int K = 10, N = 100, runs = 4000; int[] hits = new int[N];
        for (int s = 0; s < runs; s++) {
            EpisodicMemory m = new EpisodicMemory(K, new RetentionPolicy.Reservoir(), s);
            Random r = new Random(5);
            for (int i = 0; i < N; i++) m.offer(rec(i, randomX(r, F), 0), 0);
            for (EpisodeRecord e : m.records()) hits[(int) e.provenance.streamIndex()]++;
        }
        double expect = runs * K / (double) N;
        for (int i = 0; i < N; i++) assertEquals(expect, hits[i], 5 * Math.sqrt(expect), "indice " + i);
    }

    @Test void provenanceAndContentAreUntouched() {
        EpisodicMemory m = new EpisodicMemory(5, new RetentionPolicy.TopScore(), 1);
        Random r = new Random(6);
        Map<String, EpisodeRecord> offered = new HashMap<>();
        for (int i = 0; i < 40; i++) { EpisodeRecord e = rec(i, randomX(r, F), r.nextDouble()); offered.put(e.id, e); m.offer(e, r.nextDouble()); }
        for (EpisodicMemory.Entry en : m.entries()) {
            EpisodeRecord a = en.record(), b = offered.get(a.id);
            assertSame(b, a);
            assertEquals(b.provenance, a.provenance);
            assertArrayEquals(b.vector(), a.vector(), 0);
        }
        assertThrows(IllegalStateException.class, () -> { EpisodicMemory k = new EpisodicMemory(5, new RetentionPolicy.Fifo(), 1); EpisodeRecord e = rec(1, randomX(new Random(1), F), 0); k.offer(e, 0); k.offer(e, 0); });
    }

    @Test void recordIsImmutableAndRejectsNonFinite() {
        double[] x = randomX(new Random(1), F);
        EpisodeRecord e = rec(0, x, 0.2);
        double[] v = e.vector(); v[0] = 99;
        assertNotEquals(99, e.vector()[0]);
        double[] bad = x.clone(); bad[2] = Double.NaN;
        assertThrows(IllegalArgumentException.class, () -> rec(1, bad, 0));
    }

    @Test void contextMemoryAdapterKeepsProvenanceAndConsolidatesNothing() {
        AssociativeModel model = new AssociativeModel(F, 6, 4, 1);
        List<double[]> before = model.snapshot();
        EpisodicMemory m = new EpisodicMemory(6, new RetentionPolicy.Fifo(), 1);
        Random r = new Random(7);
        for (int i = 0; i < 12; i++) m.offer(rec(i, randomX(r, F), r.nextDouble()), 0);
        ContextMemory cm = m.toContextMemory(model);
        assertEquals(6, cm.size());
        for (CognitiveContext c : cm.contexts()) {
            assertFalse(c.consolidated, "rien n'est consolide dans les poids");
            assertTrue(c.provenance.startsWith("SRC"));
        }
        cm.consolidate(List.of("e11"));
        for (List<double[]> unused : List.of(before)) for (int i = 0; i < before.size(); i++) assertArrayEquals(before.get(i), model.snapshot().get(i), 0, "l'ecriture/consolidate marqueur ne modifie aucun poids");
    }
}
