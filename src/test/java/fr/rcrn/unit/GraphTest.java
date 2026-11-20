package fr.rcrn.unit;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.concept.*;
import fr.rcrn.graph.*;
import fr.rcrn.neural.ad.Mat;

import java.util.*;

import org.junit.jupiter.api.Test;

public class GraphTest {

    private static Concept node(String id, EpistemicStatus st, String s, String p, String o) {
        Concept c = new Concept(id, id, ConceptType.PROPOSITION, st, Mat.row(1, 2, 3));
        c.subject = s; c.predicate = p; c.object = o;
        return c;
    }

    @Test
    public void testRelationsRequireExistingNodes() {
        ConceptGraph g = new ConceptGraph();
        g.add(node("A", EpistemicStatus.FACT, "x", "p", "1"));
        assertThrows(IllegalArgumentException.class, () -> g.relate("A", "ABSENT", RelationType.REQUIRES));
        assertThrows(IllegalArgumentException.class, () -> g.get("ABSENT"));
        assertThrows(IllegalArgumentException.class, () -> g.add(node("A", EpistemicStatus.FACT, "x", "p", "1")));
    }

    @Test
    public void testDerivationCyclesAreRefusedAndDependentsAreTransitive() {
        ConceptGraph g = new ConceptGraph();
        for (String id : List.of("C1", "C2", "C3", "C4")) g.add(node(id, EpistemicStatus.HYPOTHESIS, null, null, null));
        g.relate("C2", "C1", RelationType.DERIVED_FROM);
        g.relate("C3", "C2", RelationType.DERIVED_FROM);
        g.relate("C4", "C3", RelationType.DERIVED_FROM);
        assertThrows(IllegalStateException.class, () -> g.relate("C1", "C4", RelationType.DERIVED_FROM), "C1 dériverait de C4 : cycle");
        assertFalse(g.hasCycle());
        assertEquals(new HashSet<>(List.of("C2", "C3", "C4")), new HashSet<>(g.dependents("C1")));
        assertEquals(3, g.derivationDepth("C4"));
    }

    @Test
    public void testContradictionDetectionAndRevisionOfDependents() {
        ConceptGraph g = new ConceptGraph();
        g.add(node("T2", EpistemicStatus.FACT, "TRAJET", "HAS_DURATION", "DUR_2"));
        g.add(node("D1", EpistemicStatus.HYPOTHESIS, null, null, null));     // pensée construite à partir de T2
        g.add(node("D2", EpistemicStatus.HYPOTHESIS, null, null, null));     // pensée construite à partir de D1
        g.add(node("D3", EpistemicStatus.HYPOTHESIS, null, null, null));     // indépendante
        g.relate("D1", "T2", RelationType.DERIVED_FROM);
        g.relate("D2", "D1", RelationType.DERIVED_FROM);
        assertTrue(g.detectContradictions(Set.of("HAS_DURATION")).isEmpty());
        g.add(node("T3", EpistemicStatus.FACT, "TRAJET", "HAS_DURATION", "DUR_3"));
        List<Contradiction> cs = g.detectContradictions(Set.of("HAS_DURATION"));
        assertEquals(1, cs.size());
        assertEquals(Set.of("T2", "T3"), Set.of(cs.get(0).a(), cs.get(0).b()));
        // révision : on invalide l'ancien fait ; ce qui en dérive est invalidé, le reste est conservé
        List<String> inv = g.revise("T2");
        assertEquals(new HashSet<>(List.of("T2", "D1", "D2")), new HashSet<>(inv));
        assertTrue(g.get("D3").isActive());
        assertFalse(g.get("D2").isActive());
        assertTrue(g.detectContradictions(Set.of("HAS_DURATION")).isEmpty(), "le conflit disparaît une fois l'ancien fait invalidé");
    }

    @Test
    public void testNegationEdgeIsAContradiction() {
        ConceptGraph g = new ConceptGraph();
        g.add(node("TAXI_OK", EpistemicStatus.FACT, "TAXI", "AVAILABLE", "VRAI"));
        g.add(node("TAXI_KO", EpistemicStatus.FACT, "TAXI", "AVAILABLE", "FAUX"));
        g.relate("TAXI_KO", "TAXI_OK", RelationType.NEGATES);
        assertEquals(1, g.detectContradictions(Set.of()).size());
    }

    @Test
    public void testMemoryLimitStopsGraphGrowth() {
        ConceptGraph g = new ConceptGraph(5);
        for (int i = 0; i < 5; i++) g.add(node("N" + i, EpistemicStatus.FACT, null, null, null));
        assertThrows(IllegalStateException.class, () -> g.add(node("N5", EpistemicStatus.FACT, null, null, null)));
    }

    @Test
    public void testJsonRoundTripKeepsConceptsRelationsAndProvenance() {
        ConceptGraph g = new ConceptGraph();
        g.add(node("A0", EpistemicStatus.FACT, "DECOLLAGE", "AT_TIME", "HOUR_11"));
        g.add(node("D0", EpistemicStatus.FACT, "MARGE", "HAS_DURATION", "DUR_2"));
        Concept c = node(g.freshId(), EpistemicStatus.HYPOTHESIS, "A0", "BEFORE_BY", "D0");
        c.provenance = new Provenance("COMPOSE_TEMPORAL", List.of("A0", "D0"), 1);
        c.decodedValue = 9; c.depth = 1; c.confidence = 0.8;
        c.components.addAll(List.of("A0", "D0"));
        g.add(c);
        g.relate(c.id, "A0", RelationType.DERIVED_FROM);
        g.relate(c.id, "D0", RelationType.DERIVED_FROM);
        ConceptGraph h = ConceptGraph.fromJson(g.toJson());
        assertEquals(g.nodeCount(), h.nodeCount());
        assertEquals(g.relations().size(), h.relations().size());
        Concept d = h.get(c.id);
        assertEquals(c.type, d.type);
        assertEquals(c.status, d.status);
        assertEquals(9, d.decodedValue);
        assertEquals(List.of("A0", "D0"), d.provenance.sources());
        assertArrayEquals(c.embedding.v, d.embedding.v, 0.0);
        assertEquals(g.freshId(), h.freshId(), "le compteur d'identifiants est restauré");
        assertThrows(IllegalStateException.class, () -> ConceptGraph.fromJson("{ pas du json"));
    }
}
