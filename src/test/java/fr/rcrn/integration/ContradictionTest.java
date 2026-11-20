package fr.rcrn.integration;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.concept.*;
import fr.rcrn.graph.*;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;
import fr.rcrn.world.*;

import java.util.*;

import org.junit.jupiter.api.Test;

/** TEST 7 — Contradiction : TRAJET = 2H puis TRAJET = 3H. */
public class ContradictionTest {

    @Test
    public void test07_conflictIsDetectedAndDependentThoughtsAreRevised() {
        Tape.reset();
        RcrnConfig cfg = new RcrnConfig();
        cfg.seed = 7;
        RcrnModel m = new RcrnModel(cfg);
        ConceptGraph g = new ConceptGraph();
        Concept t2 = new Concept("T2", "TRAJET=2H", ConceptType.PROPOSITION, EpistemicStatus.FACT, m.composer.composeNames(List.of("TRAJET_MAISON_AEROPORT", WorldVocabulary.HAS_DURATION, "DUR_2")).embedding);
        t2.subject = "TRAJET_MAISON_AEROPORT"; t2.predicate = WorldVocabulary.HAS_DURATION; t2.object = "DUR_2";
        g.add(t2);
        // deux pensées construites à partir de T2
        ConceptComposer.Composed p1 = m.composer.compose(List.of("T2"), List.of(t2.embedding));
        Concept c1 = m.reifier.commit(g, p1, m.reifier.project(p1), ConceptType.PROPOSITION, "DEPART", "COMPOSE", 1, EpistemicStatus.HYPOTHESIS, 0.5);
        ConceptComposer.Composed p2 = m.composer.compose(List.of(c1.id), List.of(c1.embedding));
        Concept c2 = m.reifier.commit(g, p2, m.reifier.project(p2), ConceptType.PROPOSITION, "REVEIL", "COMPOSE", 2, EpistemicStatus.HYPOTHESIS, 0.5);
        Concept other = new Concept("X", "AUTRE", ConceptType.PROPOSITION, EpistemicStatus.FACT, m.encoder.embed("DECOLLAGE_AVION"));
        g.add(other);
        assertTrue(g.detectContradictions(ConflictData.FUNCTIONAL).isEmpty());

        // nouvelle observation : TRAJET = 3H
        Concept t3 = new Concept("T3", "TRAJET=3H", ConceptType.PROPOSITION, EpistemicStatus.FACT, m.composer.composeNames(List.of("TRAJET_MAISON_AEROPORT", WorldVocabulary.HAS_DURATION, "DUR_3")).embedding);
        t3.subject = "TRAJET_MAISON_AEROPORT"; t3.predicate = WorldVocabulary.HAS_DURATION; t3.object = "DUR_3";
        g.add(t3);
        List<Contradiction> found = g.detectContradictions(ConflictData.FUNCTIONAL);
        assertEquals(1, found.size());
        assertEquals(Set.of("T2", "T3"), Set.of(found.get(0).a(), found.get(0).b()));

        // le détecteur NEURONAL signale lui aussi le conflit (paire jamais vue ou non : on vérifie la cohérence avec l'étalon symbolique)
        KnowledgeModel km = TestModels.knowledge();
        Tape.reset();
        boolean neural = km.predictConflict(List.of("TRAJET_MAISON_AEROPORT", WorldVocabulary.HAS_DURATION, "DUR_2"),
                List.of("TRAJET_MAISON_AEROPORT", WorldVocabulary.HAS_DURATION, "DUR_3"));
        boolean compatible = km.predictConflict(List.of("TRAJET_MAISON_AEROPORT", WorldVocabulary.HAS_DURATION, "DUR_2"),
                List.of("ENREGISTREMENT", WorldVocabulary.HAS_DURATION, "DUR_3"));
        System.out.println("TEST07 détecteur neuronal : conflit=" + neural + " ; paire compatible signalée=" + compatible);
        assertTrue(neural, "le détecteur neuronal doit signaler TRAJET=2H contre TRAJET=3H");
        assertFalse(compatible, "deux durées d'activités différentes ne sont pas en conflit");

        // révision : on invalide l'ancien fait ; les pensées qui en dépendent sont invalidées, le reste demeure
        List<String> invalid = g.revise("T2");
        assertEquals(new HashSet<>(List.of("T2", c1.id, c2.id)), new HashSet<>(invalid));
        assertTrue(g.get("X").isActive());
        assertTrue(g.detectContradictions(ConflictData.FUNCTIONAL).isEmpty());
    }
}
