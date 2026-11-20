package fr.rcrn.unit;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.concept.*;
import fr.rcrn.graph.*;
import fr.rcrn.neural.RcrnConfig;
import fr.rcrn.neural.RcrnModel;
import fr.rcrn.neural.ad.*;
import fr.rcrn.world.WorldVocabulary;

import java.util.*;

import org.junit.jupiter.api.Test;

public class ComposerReifierTest {

    private RcrnModel model() {
        RcrnConfig c = new RcrnConfig();
        c.d = 16; c.hidden = 32; c.heads = 2; c.seed = 3;
        return new RcrnModel(c);
    }

    private Concept primitiveFact(RcrnModel m, ConceptGraph g, String id, List<String> names) {
        ConceptComposer.Composed c = m.composer.composeNames(names);
        Concept f = new Concept(id, id, ConceptType.PROPOSITION, EpistemicStatus.FACT, c.embedding);
        g.add(f);
        return f;
    }

    @Test
    public void testComposeShapesAndInputValidation() {
        RcrnModel m = model();
        ConceptComposer.Composed c = m.composer.composeNames(List.of("REJOINDRE_ABSENT".isEmpty() ? "" : "TRAJET_MAISON_AEROPORT", WorldVocabulary.HAS_DURATION, WorldVocabulary.dur(2)));
        assertEquals(1, c.embedding.r);
        assertEquals(16, c.embedding.c);
        assertThrows(IllegalArgumentException.class, () -> m.composer.composeNames(List.of()));
        assertThrows(IllegalArgumentException.class, () -> m.composer.composeNames(List.of("HOUR_1", "HOUR_2", "HOUR_3", "HOUR_4", "HOUR_5")));
        assertThrows(IllegalArgumentException.class, () -> m.encoder.embed("CONCEPT_INCONNU"));
    }

    @Test
    public void testReificationCreatesAManipulableConceptWithoutTouchingWeights() {
        RcrnModel m = model();
        ConceptGraph g = new ConceptGraph();
        primitiveFact(m, g, "P1", List.of("TRAJET_MAISON_AEROPORT", WorldVocabulary.HAS_DURATION, WorldVocabulary.dur(2)));
        primitiveFact(m, g, "P2", List.of("DECOLLAGE_AVION", WorldVocabulary.AT_TIME, WorldVocabulary.hour(11)));
        long paramsBefore = m.ps.count();
        List<double[]> snap = m.ps.snapshot();

        ConceptComposer.Composed prop = m.composer.compose(List.of("P1", "P2"), List.of(g.get("P1").embedding, g.get("P2").embedding));
        Concept c1 = m.reifier.reify(g, prop, ConceptType.PROPOSITION, "TRAJET_DURE_2H", "COMPOSE", 1, EpistemicStatus.HYPOTHESIS, 0.7);

        assertTrue(c1.isDerived());
        assertEquals(EpistemicStatus.HYPOTHESIS, c1.status, "une proposition construite n'est pas automatiquement un fait");
        assertEquals(1, c1.depth);
        assertTrue(g.hasRelation(c1.id, "P1", RelationType.DERIVED_FROM) && g.hasRelation(c1.id, "P2", RelationType.DERIVED_FROM));
        assertEquals(16, c1.embedding.c);
        assertEquals(paramsBefore, m.ps.count(), "créer un concept ne crée aucun paramètre");
        List<double[]> after = m.ps.snapshot();
        for (int i = 0; i < snap.size(); i++) assertArrayEquals(snap.get(i), after.get(i), 0.0, "aucun poids modifié");
    }

    @Test
    public void testReifiedConceptIsReusableAndGradientsFlowThroughTwoLevels() {
        Tape.reset();
        RcrnModel m = model();
        ConceptGraph g = new ConceptGraph();
        primitiveFact(m, g, "P1", List.of("TRAJET_MAISON_AEROPORT", WorldVocabulary.HAS_DURATION, WorldVocabulary.dur(2)));
        primitiveFact(m, g, "P2", List.of("DECOLLAGE_AVION", WorldVocabulary.AT_TIME, WorldVocabulary.hour(11)));
        primitiveFact(m, g, "P3", List.of("MARGE_AVANT_DECOLLAGE", WorldVocabulary.HAS_DURATION, WorldVocabulary.dur(2)));
        Concept c1 = m.reifier.reify(g, m.composer.compose(List.of("P2", "P3"), List.of(g.get("P2").embedding, g.get("P3").embedding)),
                ConceptType.PROPOSITION, "C1", "COMPOSE", 1, EpistemicStatus.HYPOTHESIS, 0.5);
        Concept c2 = m.reifier.reify(g, m.composer.compose(List.of(c1.id, "P1"), List.of(c1.embedding, g.get("P1").embedding)),
                ConceptType.PROPOSITION, "C2", "COMPOSE", 2, EpistemicStatus.HYPOTHESIS, 0.5);
        assertEquals(2, c2.depth);
        assertEquals(2, g.derivationDepth(c2.id));
        assertTrue(g.dependents("P2").contains(c2.id), "c2 dépend transitivement de P2 via le concept réifié c1");
        // le gradient d'une perte sur c2 atteint le moteur de composition ET le réificateur
        m.ps.zeroGrad();
        Mat loss = Ops.meanAll(Ops.mul(c2.embedding, c2.embedding));
        Tape.backward(loss);
        double gc = 0, gr = 0;
        for (Param p : m.ps.all()) {
            double s = 0;
            for (double x : p.g) s += Math.abs(x);
            if (p.name.startsWith("comp.mlp")) gc += s;
            if (p.name.startsWith("reify")) gr += s;
        }
        assertTrue(gc > 0 && gr > 0, "gradients composition=" + gc + " réification=" + gr);
        assertTrue(m.ps.allFinite());
    }

    @Test
    public void testReificationRejectsMissingComponentsAndCycles() {
        RcrnModel m = model();
        ConceptGraph g = new ConceptGraph();
        primitiveFact(m, g, "P1", List.of("DECOLLAGE_AVION", WorldVocabulary.AT_TIME, WorldVocabulary.hour(11)));
        ConceptComposer.Composed bad = m.composer.compose(List.of("P1", "N_EXISTE_PAS"), List.of(g.get("P1").embedding, g.get("P1").embedding));
        assertThrows(IllegalArgumentException.class, () -> m.reifier.reify(g, bad, ConceptType.PROPOSITION, "X", "COMPOSE", 1, EpistemicStatus.HYPOTHESIS, 0.5));
        assertEquals(1, g.nodeCount(), "aucun nœud partiel n'est ajouté après un échec");
    }
}
