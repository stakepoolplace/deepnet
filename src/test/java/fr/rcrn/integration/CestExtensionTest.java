package fr.rcrn.integration;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.concept.*;
import fr.rcrn.context.*;
import fr.rcrn.evaluation.CestMetrics;
import fr.rcrn.graph.*;
import fr.rcrn.math.*;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;
import fr.rcrn.reasoning.CestReasoner;
import fr.rcrn.skill.*;
import fr.rcrn.world.cest.*;

import java.lang.reflect.Field;
import java.util.*;

import org.junit.jupiter.api.Test;

/**
 * CEST-01 à CEST-16. Critères pré-enregistrés avant la lecture des résultats de test : chaque assertion énonce l'hypothèse
 * mesurée ; si elle n'est pas vérifiée, le test échoue (aucun seuil n'a été ajusté après coup).
 */
public class CestExtensionTest {

    private static CestReasoner.Episode free(CestModel m, CestScenario s) {
        Tape.reset();
        return new CestReasoner(m).runSession(CestSession.single(s), CestReasoner.Mode.FREE, true, false).get(0);
    }

    private static CestScenario airport(int hour) {
        CestScenario s = new CestScenario("DEMO", "ORGANISER_VOYAGE", "GOAL_ARRIVAL_TIME", "DECOLLAGE_AVION");
        s.facts.add(new CestFact("DECOLLAGE_AVION", "AT_TIME", "NUM_" + hour, "UNIT_HEURE_ABS", TypedValue.clock(hour)));
        s.facts.add(new CestFact("MARGE", "BEFORE_BY", "NUM_2", "UNIT_HEURES", TypedValue.duration(2, "HEURES")));
        s.facts.add(new CestFact("TRAJET_AEROPORT", "BEFORE_BY", "NUM_2", "UNIT_HEURES", TypedValue.duration(2, "HEURES")));
        s.facts.add(new CestFact("DEPART_TRAIN", "AT_TIME", "NUM_9", "UNIT_HEURE_ABS", TypedValue.clock(9)));
        s.follows.add(new int[] { 1, 0 });
        s.follows.add(new int[] { 2, 1 });
        s.answer = TypedValue.clock(hour - 4);
        return s;
    }

    private static CestModel c() throws Exception { return CestTestModels.get(CestConfig.Variant.C_EMERGENT); }

    /** CEST-01 — Une proposition contextuelle devient un nœud du graphe : embedding, relations, provenance. */
    @Test
    public void cest01_dynamicContextConstruction() throws Exception {
        CestModel m = c();
        int withContext = 0, n = 0;
        for (CestSession s : CestTestModels.data().tests.get("IID").subList(160, 200)) {
            CestReasoner.Episode ep = free(m, s.episodes.get(0));
            n++;
            if (ep.created.isEmpty()) continue;
            withContext++;
            for (CognitiveContext ctx : ep.created) {
                Concept node = ep.graph.get(ctx.conceptId);
                assertEquals(ConceptType.ABSTRACTION, node.type);
                assertEquals(EpistemicStatus.HYPOTHESIS, node.status, "un contexte construit n'est pas un fait");
                assertNotNull(node.provenance);
                assertEquals("EMERGE_CONTEXT", node.provenance.operation());
                assertTrue(ContextEmbedding.isValid(node.embedding, m.cfg.d));
                assertFalse(node.components.isEmpty());
                for (String comp : node.components) {
                    assertTrue(ep.graph.contains(comp));
                    assertTrue(ep.graph.hasRelation(node.id, comp, RelationType.DERIVED_FROM), "dépendance enregistrée vers " + comp);
                }
            }
        }
        assertTrue(withContext >= 0.8 * n, "au moins 80 % des épisodes construisent un contexte : " + withContext + "/" + n);
    }

    /** CEST-02 — Aucune liste fermée : contextes en nombre quelconque, stockés, activés et réutilisés sans énumération. */
    @Test
    public void cest02_noClosedList() throws Exception {
        for (Field f : CognitiveContext.class.getDeclaredFields())
            if (f.getType().isEnum()) assertEquals(EpistemicStatus.class, f.getType(), "aucune énumération de contextes dans CognitiveContext");
        CestModel mc = c();
        Set<String> distinct = new HashSet<>();
        for (CestSession s : CestTestModels.data().tests.get("IID").subList(0, 300)) {
            CestReasoner.Episode ep = free(mc, s.episodes.get(0));
            for (CognitiveContext ctx : ep.created) distinct.add(Arrays.toString(Arrays.stream(ctx.embedding.v).map(x -> Math.round(x * 100) / 100.0).toArray()));
        }
        assertTrue(distinct.size() >= 30, "bien plus que les 4 catégories d'un routeur prédéfini : " + distinct.size() + " embeddings distincts");

        // un contexte construit à l'exécution, absent de tout vocabulaire de contextes, est mémorisé puis RAPPELÉ et utilisé
        CestModel md = CestTestModels.get(CestConfig.Variant.D_EMERGENT_MEMORY);
        Tape.reset();
        ConceptComposer.Composed comp = md.composer.composeNames(List.of("BUS", "VOIE", "NUM_7", "UNIT_NONE"));
        CognitiveContext novel = new CognitiveContext("C999", md.reifier.project(comp), List.of("F0"), List.of(), "RUNTIME", EpistemicStatus.HYPOTHESIS, 1.0, 1);
        ContextMemory mem = new ContextMemory(8, md.cfg.d);
        mem.add(novel);
        CestReasoner.Episode ep = new CestReasoner(md).run(airport(11), mem, CestReasoner.Mode.FREE, false);
        assertTrue(ep.retrievedMemory, "le contexte inédit est activé par la lecture de mémoire");
        assertTrue(ep.retrievedContexts.stream().anyMatch(x -> x.startsWith("C999:")));
        assertTrue(mem.contains("C999"));
    }

    /** CEST-03 — Composition de contextes : un contexte composé à partir d'un contexte précédemment réifié. */
    @Test
    public void cest03_contextComposition() throws Exception {
        CestModel m = c();
        Tape.reset();
        ConceptGraph g = new ConceptGraph();
        for (String id : List.of("F0", "F1", "F2")) {
            Concept f = new Concept(id, id, ConceptType.PROPOSITION, EpistemicStatus.FACT, m.composer.composeNames(List.of("DECOLLAGE_AVION", "AT_TIME", "NUM_11", "UNIT_HEURE_ABS")).embedding);
            g.add(f);
        }
        ConceptComposer.Composed p1 = m.composer.compose(List.of("F0", "F1"), List.of(g.get("F0").embedding, g.get("F1").embedding));
        Concept c1 = m.reifier.commit(g, p1, m.reifier.project(p1), ConceptType.ABSTRACTION, "CTX_1", "EMERGE_CONTEXT", 1, EpistemicStatus.HYPOTHESIS, 0.9);
        ConceptComposer.Composed p2 = m.composer.compose(List.of(c1.id, "F2"), List.of(c1.embedding, g.get("F2").embedding));
        Concept c2 = m.reifier.commit(g, p2, m.reifier.project(p2), ConceptType.ABSTRACTION, "CTX_2", "EMERGE_CONTEXT", 2, EpistemicStatus.HYPOTHESIS, 0.9);
        assertTrue(g.hasRelation(c2.id, c1.id, RelationType.DERIVED_FROM), "c2 est composé à partir du contexte c1");
        assertEquals(2, g.derivationDepth(c2.id));
        assertTrue(g.dependents("F0").contains(c2.id), "dépendance transitive : c2 dépend de F0 via c1");
        // mesure empirique (rapportée, non seuillée) : fréquence à laquelle le réseau compose spontanément un contexte avec un contexte antérieur
        int multi = 0, composed = 0;
        for (CestSession s : CestTestModels.data().tests.get("COMPOSITIONAL").subList(0, 100)) {
            CestReasoner.Episode ep = free(m, s.episodes.get(0));
            if (ep.steps.size() >= 3) { multi++; if (ep.composedFromContext) composed++; }
        }
        System.out.println("CEST03 composition spontanée de contextes : " + composed + "/" + multi + " épisodes à >= 3 pas");
    }

    /** CEST-04 — Le contexte modifie l'attention ; effet mesuré sur des épisodes de test indépendants. */
    @Test
    public void cest04_contextModulatesAttention() throws Exception {
        CestModel m = c();
        CestMetrics.Result r = CestMetrics.evaluate(m, CestTestModels.data().tests.get("IID"), true, true);
        System.out.printf("CEST04 masse d'attention sur les opérandes de référence : avec contexte %.3f, contexte supprimé %.3f%n", r.attentionRelevance(), r.attentionRelevanceAblated());
        assertTrue(Math.abs(r.attentionRelevance() - r.attentionRelevanceAblated()) > 1e-3, "supprimer le contexte change effectivement l'attention");
        assertTrue(r.attentionRelevance() >= r.attentionRelevanceAblated(), "le contexte ne dégrade pas la pertinence : " + r.attentionRelevance() + " vs " + r.attentionRelevanceAblated());
    }

    /** CEST-05 — Le réseau sélectionne la compétence de calcul quand elle est nécessaire. */
    @Test
    public void cest05_mathematicalSkillActivation() throws Exception {
        CestMetrics.Result r = CestMetrics.evaluate(c(), CestTestModels.data().tests.get("IID"), true, true);
        System.out.println("CEST05 compétence (IID) = " + r.skillAccuracy());
        assertTrue(r.skillAccuracy() >= 0.95, "exactitude de sélection de la compétence : " + r.skillAccuracy());
        assertTrue(r.family("EXPLICIT") >= 0.95 && r.family("IMPLICIT_PHYS") >= 0.95);
    }

    /** CEST-06 — Des identifiants numériques ne déclenchent pas systématiquement le calcul. */
    @Test
    public void cest06_noUselessActivation() throws Exception {
        CestModel m = c();
        int lookupFirst = 0, n = 0;
        for (CestSession s : CestTestModels.data().tests.get("IID").subList(320, 400)) {      // famille NO_COMPUTE : des nombres partout
            assertEquals("NO_COMPUTE", s.episodes.get(0).family);
            CestReasoner.Episode ep = free(m, s.episodes.get(0));
            n++;
            if (ep.steps.get(0).skillPred.equals("LOOKUP")) lookupFirst++;
        }
        assertTrue(lookupFirst >= 0.95 * n, "compétence de lecture choisie : " + lookupFirst + "/" + n);
        CestMetrics.Result look = CestMetrics.evaluate(m, CestTestModels.data().tests.get("CONTROL_LOOKUP"), true, false);
        CestMetrics.Result comp = CestMetrics.evaluate(m, CestTestModels.data().tests.get("CONTROL_COMPUTE"), true, false);
        System.out.printf("CEST06 mêmes faits : lecture %.3f, calcul %.3f%n", look.endToEnd(), comp.endToEnd());
        assertTrue(look.endToEnd() >= 0.9, "mêmes faits, objectif de lecture : pas de calcul inutile");
        assertTrue(comp.endToEnd() >= 0.9, "mêmes faits, objectif de calcul : calcul effectué");
    }

    /** CEST-07 — Sélection de l'opération : addition, soustraction, multiplication, comparaison. */
    @Test
    public void cest07_operationSelection() throws Exception {
        CestModel m = c();
        Map<String, int[]> byOp = new TreeMap<>();
        CestReasoner rr = new CestReasoner(m);
        for (CestSession s : CestTestModels.data().tests.get("IID").subList(0, 80)) {     // famille EXPLICIT : les 4 opérations
            Tape.reset();
            for (CestReasoner.StepTrace st : rr.runSession(s, CestReasoner.Mode.TF, true, false).get(0).steps) {
                if (st.opGold.equals("NONE")) continue;
                int[] c = byOp.computeIfAbsent(st.opGold, k -> new int[2]);
                c[1]++;
                if (st.opOk) c[0]++;
            }
        }
        System.out.println("CEST07 exactitude par opération : " + byOp.entrySet().stream().map(e -> e.getKey() + "=" + e.getValue()[0] + "/" + e.getValue()[1]).toList());
        for (String op : List.of("ADD", "SUB", "MUL", "CMP")) {
            int[] c = byOp.get(op);
            assertNotNull(c, op);
            assertTrue(c[1] >= 10 && c[0] >= 0.95 * c[1], op + " : " + c[0] + "/" + c[1]);
        }
    }

    /** CEST-08 — Sélection des opérandes parmi des distracteurs numériques. */
    @Test
    public void cest08_operandSelection() throws Exception {
        CestModel m = c();
        CestMetrics.Result r = CestMetrics.evaluate(m, CestTestModels.data().tests.get("IID"), true, true);
        int withDistractors = 0;
        for (CestSession s : CestTestModels.data().tests.get("IID")) {
            CestScenario e = s.episodes.get(0);
            if (!e.family.equals("NO_COMPUTE") && e.facts.size() > e.depth + 1) withDistractors++;
        }
        assertTrue(withDistractors >= 100, "les épisodes contiennent des nombres distracteurs : " + withDistractors);
        assertTrue(r.operandAccuracy() >= 0.95, "opérandes de référence désignés : " + r.operandAccuracy());
    }

    /** CEST-09 — Un calcul produit une proposition réifiée dans le graphe. */
    @Test
    public void cest09_resultReification() throws Exception {
        CestModel m = c();
        CestReasoner.Episode ep = free(m, airport(11));
        assertTrue(ep.correct, "le calcul est correct : " + ep.answer);
        assertFalse(ep.resultIds.isEmpty());
        for (String rid : ep.resultIds) {
            Concept r = ep.graph.get(rid);
            assertEquals("SKILL_RESULT", r.provenance.operation());
            assertEquals(EpistemicStatus.PREDICTION, r.status, "un résultat n'est pas un fait avant validation");
            assertNotNull(ep.values.get(rid), "valeur typée conservée");
            assertTrue(ContextEmbedding.isValid(r.embedding, m.cfg.d));
            assertFalse(ep.graph.targets(rid, RelationType.DERIVED_FROM).isEmpty(), "dépendances vers les opérandes");
        }
        // le 2e résultat dérive du 1er : le résultat est réutilisé comme concept
        assertTrue(ep.graph.hasRelation(ep.resultIds.get(1), ep.resultIds.get(0), RelationType.DERIVED_FROM));
    }

    /** CEST-10 — Le résultat est réintégré dans le raisonnement initial (retour à la racine, pensées conservées). */
    @Test
    public void cest10_returnToInitialContext() throws Exception {
        CestModel m = c();
        int ok = 0, n = 0;
        for (CestSession s : CestTestModels.data().tests.get("IID").subList(240, 320)) {
            assertEquals("NESTED", s.episodes.get(0).family);
            CestReasoner.Episode ep = free(m, s.episodes.get(0));
            n++;
            boolean usesResult = ep.answerNode != null && ep.resultIds.contains(ep.answerNode);
            if (ep.correct && ep.returnedToRoot && ep.resultsPreserved && usesResult && ep.stack.peek().conceptId.equals("R0") && "G".equals(ep.stack.preserved("goal"))) ok++;
        }
        System.out.println("CEST10 retour au contexte initial : " + ok + "/" + n);
        assertTrue(ok >= 0.9 * n, "retour correct : " + ok + "/" + n);
    }

    /** CEST-11 — Transfert interdomaines : entités, unités et événements jamais vus dans un raisonnement. */
    @Test
    public void cest11_crossDomainTransfer() throws Exception {
        CestModel m = c();
        CestMetrics.Result r = CestMetrics.evaluate(m, CestTestModels.data().tests.get("NEW_SURFACE"), true, true);
        System.out.printf("CEST11 transfert (NEW_SURFACE) bout-en-bout=%.3f compétence=%.3f%n", r.endToEnd(), r.skillAccuracy());
        assertTrue(r.endToEnd() >= 0.7, "transfert vers une surface inédite : " + r.endToEnd());
    }

    /** CEST-12 — Un contexte créé dans un premier épisode améliore un épisode ultérieur SANS modifier les poids. */
    @Test
    public void cest12_reuseOfAnEmergentContext() throws Exception {
        CestModel m = CestTestModels.get(CestConfig.Variant.D_EMERGENT_MEMORY);
        List<double[]> before = m.ps.snapshot();
        List<CestSession> sessions = CestTestModels.data().tests.get("CONVENTION");
        CestMetrics.Result with = CestMetrics.evaluate(m, sessions, true, false);
        CestMetrics.Result without = CestMetrics.evaluate(m, sessions, false, false);
        List<double[]> after = m.ps.snapshot();
        for (int i = 0; i < before.size(); i++) assertArrayEquals(before.get(i), after.get(i), 0.0, "aucun poids modifié par la mémoire");
        System.out.printf("CEST12 réutilisation : avec mémoire %.3f, sans mémoire %.3f%n", with.contextReuse(), without.contextReuse());
        assertTrue(with.contextReuse() >= 0.9, "épisodes de test résolus grâce à la mémoire : " + with.contextReuse());
        assertTrue(with.contextReuse() >= without.contextReuse() + 0.3, "amélioration par rapport à l'exécution sans mémoire");
        Tape.reset();
        List<CestReasoner.Episode> eps = new CestReasoner(m).runSession(sessions.get(0), CestReasoner.Mode.FREE, true, false);
        assertTrue(eps.get(1).retrievedMemory && !eps.get(1).retrievedContexts.isEmpty(), "un contexte de la démonstration est réactivé");
    }

    /** CEST-13 — Contextes imbriqués : plusieurs transitions, informations conservées. */
    @Test
    public void cest13_nestedContexts() throws Exception {
        CestModel m = c();
        int ok = 0, pushes = 0, n = 0;
        for (CestSession s : CestTestModels.data().tests.get("IID").subList(240, 320)) {
            CestReasoner.Episode ep = free(m, s.episodes.get(0));
            n++;
            long p = ep.stack.transitions().stream().filter(t -> t.type() == ContextTransition.Type.PUSH).count();
            pushes += p;
            boolean popsMatch = ep.stack.transitions().stream().filter(t -> t.type() == ContextTransition.Type.POP).count() == p;
            if (ep.correct && popsMatch && ep.resultNodes == 3) ok++;
        }
        assertTrue(ok >= 0.9 * n, "épisodes imbriqués menés à bien : " + ok + "/" + n);
        assertTrue(pushes >= n, "plusieurs transitions de contexte par épisode : " + pushes);
    }

    /** CEST-14 — Révision : modifier une information essentielle invalide les résultats qui en dépendent ; ils sont réévalués. */
    @Test
    public void cest14_contextualRevision() throws Exception {
        CestModel m = c();
        CestReasoner.Episode e1 = free(m, airport(11));
        assertEquals(TypedValue.clock(7), e1.answer);
        List<String> dependents = e1.graph.dependents("F0");
        assertTrue(dependents.containsAll(e1.resultIds), "les résultats dépendent du fait modifié");
        List<String> invalid = e1.graph.revise("F0");
        for (String r : e1.resultIds) assertFalse(e1.graph.get(r).isActive(), "résultat invalidé : " + r);
        assertTrue(invalid.containsAll(dependents));
        // réévaluation avec l'information corrigée (décollage à 13H)
        CestReasoner.Episode e2 = free(m, airport(13));
        assertEquals(TypedValue.clock(9), e2.answer);
        assertTrue(e2.correct);
    }

    /**
     * CEST-15 — ACCEPTATION (critère pré-enregistré 0,50). NON SATISFAIT par le prototype : ~0,37 mesuré.
     * Ce test est volontairement laissé ROUGE : il documente un échec réel, il ne doit être ni désactivé ni assoupli.
     */
    @Test
    public void cest15_acceptance_compositionalGeneralization_NOT_SATISFIED() throws Exception {
        CestMetrics.Result r = CestMetrics.evaluate(c(), CestTestModels.data().tests.get("COMPOSITIONAL"), true, true);
        System.out.printf("CEST15 acceptation : bout-en-bout=%.3f (critère 0.50) ; contextes composés réussis=%.3f%n", r.endToEnd(), r.contextComposition());
        assertTrue(r.endToEnd() >= 0.50, "CRITÈRE D'ACCEPTATION NON SATISFAIT : " + r.endToEnd() + " < 0.50");
    }

    /** CEST-15bis — NON-DÉGÉNÉRESCENCE uniquement (plancher 0,25) ; ne vaut pas acceptation de CEST-15. */
    @Test
    public void cest15bis_nonDegeneracyFloor() throws Exception {
        CestMetrics.Result r = CestMetrics.evaluate(c(), CestTestModels.data().tests.get("COMPOSITIONAL"), true, true);
        assertTrue(r.endToEnd() >= 0.25, "comportement dégénéré : " + r.endToEnd());
    }

    /** CEST-16 — Robustesse. */
    @Test
    public void cest16_robustness() throws Exception {
        CestModel md = CestTestModels.get(CestConfig.Variant.D_EMERGENT_MEMORY);
        // contextes contradictoires : deux conventions opposées dans la même mémoire, aucune exception
        CestGenerator g = new CestGenerator(1616);
        ContextMemory mem = new ContextMemory(8, md.cfg.d);
        for (Operation conv : new Operation[] { Operation.ADD, Operation.SUB }) {
            CestSession s;
            do { s = g.convention(CestGenerator.Surface.TRAIN, true, 1); } while (s.episodes.get(0).conventionOp != conv);
            Tape.reset();
            for (CognitiveContext c : new CestReasoner(md).run(s.episodes.get(0), null, CestReasoner.Mode.FREE, false).created) mem.add(c);
        }
        CestReasoner.Episode contradictory = new CestReasoner(md).run(g.convention(CestGenerator.Surface.TRAIN, true, 1).episodes.get(1), mem, CestReasoner.Mode.FREE, false);
        assertTrue(contradictory.finished || contradictory.executionError, "l'épisode se termine proprement malgré des contextes contradictoires");
        // contexte inactif : attention sans contexte
        Tape.reset();
        assertNotNull(new CestReasoner(md).run(airport(11), null, CestReasoner.Mode.FREE, true));
        // concept manquant
        CestScenario unknown = airport(11);
        unknown.facts.add(new CestFact("CONCEPT_INCONNU", "AT_TIME", "NUM_3", "UNIT_HEURE_ABS", TypedValue.clock(3)));
        Tape.reset();
        assertThrows(IllegalArgumentException.class, () -> new CestReasoner(md).run(unknown, null, CestReasoner.Mode.FREE, false));
        // embedding invalide
        assertThrows(IllegalArgumentException.class, () -> mem.add(new CognitiveContext("NAN", Mat.row(Double.NaN), List.of(), List.of(), "T", EpistemicStatus.HYPOTHESIS, 1, 1)));
        // dépassement de profondeur : pile limitée à 1 -> aucun contexte empilé, l'épisode se déroule
        CestConfig tiny = new CestConfig();
        tiny.variant = CestConfig.Variant.C_EMERGENT;
        tiny.stackDepth = 1;
        CestModel shallow = new CestModel(tiny);
        Tape.reset();
        CestReasoner.Episode ep = new CestReasoner(shallow).run(airport(11), null, CestReasoner.Mode.FREE, false);
        assertEquals(0, ep.contextNodes, "aucun contexte empilé quand la profondeur maximale est 1");
        // explosion du graphe : plafond de nœuds
        CestConfig cap = new CestConfig();
        cap.variant = CestConfig.Variant.C_EMERGENT;
        cap.maxNodes = 5;
        Tape.reset();
        assertThrows(IllegalStateException.class, () -> new CestReasoner(new CestModel(cap)).run(airport(11), null, CestReasoner.Mode.FREE, false));
        // unités incompatibles : échec explicite, jamais un résultat inventé (opération imposée par la trace de référence)
        CestScenario bad = new CestScenario("BAD", "COURSES", "GOAL_COMPUTE", "PANIER");
        bad.facts.add(new CestFact("PANIER", "HAS_VALUE", "NUM_5", "UNIT_KG", TypedValue.quantity(5, "KG")));
        bad.facts.add(new CestFact("AJUSTEMENT", "REL_PLUS", "NUM_3", "UNIT_EUROS", TypedValue.quantity(3, "EUROS")));
        bad.follows.add(new int[] { 1, 0 });
        bad.gold.add(new GoldStep("ARITHMETIC", Operation.ADD, 0, 1, null));
        Tape.reset();
        CestReasoner.Episode be = new CestReasoner(md).run(bad, null, CestReasoner.Mode.TF, false);
        assertTrue(be.executionError && be.error.contains("incompatibles"), "unités incompatibles : " + be.error);
        assertFalse(be.correct);
        // absence de compétence applicable
        assertFalse(SkillExecutor.run(null, Operation.ADD, TypedValue.number(1), TypedValue.number(2)).success());
        // transitions répétitives détectées par la pile
        ContextStack st = new ContextStack(new CognitiveContext("R0", Mat.row(0), List.of(), List.of(), "R", EpistemicStatus.FACT, 1, 0), 3, 1);
        for (int i = 0; i < 3; i++) { st.push(new CognitiveContext("X", Mat.row(1), List.of(), List.of(), "T", EpistemicStatus.HYPOTHESIS, 1, i), i, 1); st.pop(i); }
        assertTrue(st.repetitive());
    }
}
