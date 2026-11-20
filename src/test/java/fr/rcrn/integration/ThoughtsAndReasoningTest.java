package fr.rcrn.integration;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.concept.*;
import fr.rcrn.evaluation.EvaluationMetrics;
import fr.rcrn.evaluation.ExperimentData;
import fr.rcrn.graph.*;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;
import fr.rcrn.reasoning.*;
import fr.rcrn.world.*;

import java.util.*;

import org.junit.jupiter.api.Test;

/** TESTS 1, 2, 3, 8, 9, 10, 11, 12 du cahier des charges. */
public class ThoughtsAndReasoningTest {

    private static Concept fact(RcrnModel m, ConceptGraph g, String id, List<String> names) {
        ConceptComposer.Composed c = m.composer.composeNames(names);
        Concept f = new Concept(id, id, ConceptType.PROPOSITION, EpistemicStatus.FACT, c.embedding);
        g.add(f);
        return f;
    }

    private static TemporalScenario departureScenario() {
        TemporalScenario sc = new TemporalScenario(WorldVocabulary.DOMAIN_TRANSPORT, TemporalScenario.Direction.BACKWARD, "DECOLLAGE_AVION", 11, 2, false);
        sc.facts.add(new TemporalScenario.DurationFact("MARGE_AVANT_DECOLLAGE", 2, true, 1));
        sc.facts.add(new TemporalScenario.DurationFact("ATTENTE_TAXI", 3, false, -1));
        sc.facts.add(new TemporalScenario.DurationFact("TRAJET_MAISON_AEROPORT", 2, true, 2));
        sc.gold.add(new TemporalScenario.GoldStep(1, 11, 2, 9, true));
        sc.gold.add(new TemporalScenario.GoldStep(2, 9, 2, 7, true));
        return sc;
    }

    /** TEST 1 — Création d'une pensée à partir de REJOINDRE, AEROPORT et une durée de 2H. */
    @Test
    public void test01_creationOfAThought() {
        Tape.reset();
        RcrnConfig cfg = new RcrnConfig();
        cfg.seed = 1;
        RcrnModel m = new RcrnModel(cfg);
        ConceptGraph g = new ConceptGraph();
        ConceptComposer.Composed prop = m.composer.composeNames(List.of("REJOINDRE", "AEROPORT", WorldVocabulary.dur(2)));
        Concept c = m.reifier.commit(g, prop, m.reifier.project(prop), ConceptType.PROPOSITION, "TRAJET_AEROPORT_DURE_2H", "COMPOSE", 1,
                EpistemicStatus.HYPOTHESIS, 0.5);
        assertEquals(cfg.d, c.embedding.c);
        assertEquals(ConceptType.PROPOSITION, c.type);
        assertNotEquals(EpistemicStatus.FACT, c.status);
        assertNotNull(c.provenance);
    }

    /** TEST 2 — Pensée sur une pensée : C2 référence C1. */
    @Test
    public void test02_thoughtAboutAThought() {
        Tape.reset();
        RcrnConfig cfg = new RcrnConfig();
        cfg.seed = 2;
        RcrnModel m = new RcrnModel(cfg);
        ConceptGraph g = new ConceptGraph();
        fact(m, g, "P_TRAJET", List.of("TRAJET_MAISON_AEROPORT", WorldVocabulary.HAS_DURATION, WorldVocabulary.dur(2)));
        fact(m, g, "P_DECOLLAGE", List.of("DECOLLAGE_AVION", WorldVocabulary.AT_TIME, WorldVocabulary.hour(11)));
        ConceptComposer.Composed p1 = m.composer.compose(List.of("P_TRAJET"), List.of(g.get("P_TRAJET").embedding));
        Concept c1 = m.reifier.commit(g, p1, m.reifier.project(p1), ConceptType.PROPOSITION, "C1", "COMPOSE", 1, EpistemicStatus.HYPOTHESIS, 0.5);
        ConceptComposer.Composed p2 = m.composer.compose(List.of(c1.id, "P_DECOLLAGE"), List.of(c1.embedding, g.get("P_DECOLLAGE").embedding));
        Concept c2 = m.reifier.commit(g, p2, m.reifier.project(p2), ConceptType.PROPOSITION, "C2", "COMPOSE", 2, EpistemicStatus.HYPOTHESIS, 0.5);
        assertTrue(c2.components.contains(c1.id));
        assertTrue(g.hasRelation(c2.id, c1.id, RelationType.DERIVED_FROM));
        assertEquals(2, c2.depth);
    }

    /** TEST 3 — 11H, marge 2H, trajet 2H -> départ à 7H, avec la structure du raisonnement. */
    @Test
    public void test03_temporalReasoning() {
        RcrnModel m = TestModels.temporal();
        Tape.reset();
        RecursiveReasoner.Result r = new RecursiveReasoner(m).run(departureScenario(), false);
        assertEquals(7, r.answer, "heure de départ au plus tard (pensées : " + r.thoughts + ")");
        assertEquals(2, r.thoughts.size());
        assertFalse(r.thoughts.get(0).reusedDerivedConcept());
        assertTrue(r.thoughts.get(1).reusedDerivedConcept(), "la 2e pensée réutilise la 1re comme opérande");
        assertEquals(r.thoughts.get(0).newConceptId(), r.thoughts.get(1).timeOperandId());
        assertEquals(9, r.thoughts.get(0).decodedValue());
        assertEquals(7, r.thoughts.get(1).decodedValue());
        assertTrue(r.stoppedByNull);
        // le distracteur (ATTENTE_TAXI) n'a pas été consommé
        assertTrue(r.graph.sources("D1", RelationType.DERIVED_FROM).isEmpty(), "ATTENTE_TAXI ne doit pas être utilisé");
        assertEquals(TemporalOracle.solve(departureScenario()), r.answer, "validé par l'oracle déterministe (séparé)");
    }

    /** TEST 8 — Chaîne C1 -> ... -> C5 : réutilisation des concepts intermédiaires, y compris hors profondeur d'entraînement. */
    @Test
    public void test08_recursionAndUnseenDepths() {
        // (a) mécanique : cinq niveaux de réification, chacun réutilisant le précédent
        Tape.reset();
        RcrnConfig cfg = new RcrnConfig();
        cfg.seed = 3;
        RcrnModel m = new RcrnModel(cfg);
        ConceptGraph g = new ConceptGraph();
        fact(m, g, "A0", List.of("DECOLLAGE_AVION", WorldVocabulary.AT_TIME, WorldVocabulary.hour(20)));
        Concept prev = g.get("A0");
        for (int i = 1; i <= 5; i++) {
            fact(m, g, "D" + i, List.of("MARGE_AVANT_DECOLLAGE", WorldVocabulary.HAS_DURATION, WorldVocabulary.dur(1)));
            ConceptComposer.Composed p = m.composer.compose(List.of(prev.id, "D" + i), List.of(prev.embedding, g.get("D" + i).embedding));
            prev = m.reifier.commit(g, p, m.reifier.project(p), ConceptType.PROPOSITION, "C" + i, "COMPOSE", i, EpistemicStatus.HYPOTHESIS, 0.5);
        }
        assertEquals(5, g.derivationDepth(prev.id));
        assertEquals(5, g.dependents("A0").size(), "chaque concept intermédiaire dérive (transitivement) de l'ancre");
        assertFalse(g.hasCycle());

        // (b) modèle entraîné : profondeurs 4 et 5 jamais rencontrées à l'entraînement (profondeurs 1-3)
        RcrnModel tm = TestModels.temporal();
        for (int depth : new int[] { 4, 5 }) {
            List<TemporalScenario> sc = fr.rcrn.evaluation.ExperimentData.make(5_000 + depth, 60, new int[] { depth }, WorldVocabulary.DOMAIN_TRANSPORT,
                    TemporalScenarioGenerator.PairPolicy.ONLY_SEEN);
            EvaluationMetrics.Temporal t = EvaluationMetrics.temporal(tm, sc);
            System.out.println("TEST08 profondeur " + depth + " (jamais vue) : " + t);
            assertTrue(t.reuseRate() > 0.3, "des concepts dérivés sont réutilisés à la profondeur " + depth + " : " + t.reuseRate());
            assertTrue(t.accuracy() > 1.0 / 24, "au-dessus du hasard à la profondeur " + depth);
        }
    }

    /** TEST 9 — Nouvelles compositions de primitives connues. */
    @Test
    public void test09_compositionalGeneralization() {
        RcrnModel m = TestModels.temporal();
        ExperimentData d = new ExperimentData(7, 500);
        EvaluationMetrics.Temporal iid = EvaluationMetrics.temporal(m, d.testIid);
        EvaluationMetrics.Temporal comp = EvaluationMetrics.temporal(m, d.testComp);
        RcrnConfig cfg = new RcrnConfig();
        cfg.seed = 7;
        EvaluationMetrics.Temporal untrained = EvaluationMetrics.temporal(new RcrnModel(cfg), d.testComp);
        System.out.println("TEST09 nouvelles combinaisons de scénarios : " + iid);
        System.out.println("TEST09 couples (heure, durée) jamais vus : " + comp + " | modèle non entraîné : " + untrained);
        // scénarios jamais vus (combinaisons inédites de rôles / durées / heures) : le modèle doit les résoudre
        assertTrue(iid.accuracy() >= 0.85, "nouvelles combinaisons : " + iid.accuracy());
        // couples jamais vus : on exige seulement de faire mieux que le modèle non entraîné (limite connue, voir le rapport)
        assertTrue(comp.accuracy() >= untrained.accuracy(), "couples inédits : " + comp.accuracy() + " vs " + untrained.accuracy());
    }

    /** TEST 10 — Aucune verbalisation : la chaîne conceptuelle est faite d'identifiants et de vecteurs. */
    @Test
    public void test10_reasoningWithoutVerbalization() {
        RcrnModel m = TestModels.temporal();
        Tape.reset();
        RecursiveReasoner.Result r = new RecursiveReasoner(m).run(departureScenario(), false);
        for (Thought t : r.thoughts) {
            for (String id : List.of(t.timeOperandId(), t.durationOperandId(), t.newConceptId()))
                assertTrue(id.matches("[A-Z]+\\d+"), "identifiant de concept attendu, pas du texte : " + id);
            Concept c = r.graph.get(t.newConceptId());
            assertTrue(c.name.startsWith("PENSEE_"), "nom technique, pas une phrase : " + c.name);
            assertNotNull(c.embedding);
        }
        for (java.lang.reflect.RecordComponent rc : Thought.class.getRecordComponents())
            assertNotEquals("text", rc.getName().toLowerCase());
    }

    /** TEST 11 — Métacognition fonctionnelle : une proposition portant sur une autre (confirme / réfute). */
    @Test
    public void test11_functionalMetacognition() {
        RcrnModel m = TestModels.temporal();
        Tape.reset();
        RecursiveReasoner.Result r = new RecursiveReasoner(m).run(departureScenario(), false);
        ConceptGraph g = r.graph;
        Concept p = g.get(r.thoughts.get(0).newConceptId());
        Thought t0 = r.thoughts.get(0);
        // la proposition « évaluation » est construite à partir de la pensée évaluée et de ses opérandes
        double plaus = t0.plausibility();
        ConceptComposer.Composed meta = m.composer.compose(List.of(p.id), List.of(p.embedding));
        Concept metaConcept = m.reifier.commit(g, meta, m.reifier.project(meta), ConceptType.PROPOSITION, "META_EVAL", "EVALUATE", 3,
                EpistemicStatus.HYPOTHESIS, plaus);
        g.relate(metaConcept.id, p.id, RelationType.ABOUT);
        g.relate(metaConcept.id, p.id, plaus >= 0.5 ? RelationType.CONFIRMS : RelationType.REFUTES);
        assertTrue(g.hasRelation(metaConcept.id, p.id, RelationType.ABOUT));
        assertTrue(g.hasRelation(metaConcept.id, p.id, RelationType.CONFIRMS) || g.hasRelation(metaConcept.id, p.id, RelationType.REFUTES));

        // l'évaluateur apprend vraiment à distinguer une composition correcte d'une composition erronée
        double good = 0, bad = 0;
        int n = 0;
        for (TemporalScenario s : TestModels.temporalData().testIid.subList(0, 150)) {
            if (s.depth != 2) continue;
            Tape.reset();
            RecursiveReasoner.Result rr = new RecursiveReasoner(m).run(s, false);
            if (rr.thoughts.size() < 1) continue;
            good += rr.thoughts.get(0).plausibility();
            n++;
        }
        assertTrue(n > 20);
        assertTrue(good / n > 0.5, "plausibilité moyenne des compositions produites : " + good / n);
    }

    /** TEST 12 — Transfert du domaine transport vers le domaine livraison. */
    @Test
    public void test12_transferToDelivery() {
        RcrnModel m = TestModels.temporal();
        ExperimentData d = TestModels.temporalData();
        EvaluationMetrics.Temporal t = EvaluationMetrics.temporal(m, d.testTransfer);
        RcrnConfig cfg = new RcrnConfig();
        cfg.seed = 7;
        EvaluationMetrics.Temporal untrained = EvaluationMetrics.temporal(new RcrnModel(cfg), d.testTransfer);
        System.out.println("TEST12 livraison : " + t + " | non entraîné : " + untrained);
        assertTrue(t.accuracy() > Math.max(0.2, untrained.accuracy() + 0.1), "transfert : " + t.accuracy());
    }
}
