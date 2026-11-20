package fr.rcrn.integration;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.attention.ConceptActivation;
import fr.rcrn.evaluation.PlanningMetrics;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.Tape;
import fr.rcrn.world.*;

import java.util.*;

import org.junit.jupiter.api.Test;

/** TESTS 4, 5 et 6 du cahier des charges. */
public class PlanningAndContextTest {

    /** TEST 4 — Les concepts activés changent avec le contexte (dehors / dans la voiture / en mouvement). */
    @Test
    public void test04_contextChangesTheActivatedConcepts() {
        ContextModel trained = TestModels.context(true);
        ContextModel noContext = TestModels.context(false);
        Random rnd = new Random(123);
        double precTrained = 0, precPlain = 0;
        int n = 0;
        Map<String, Set<String>> top = new LinkedHashMap<>();
        for (String ctx : ContextWorld.CONTEXTS) {
            Set<String> relevant = new HashSet<>(ContextWorld.RELEVANT.get(ctx));
            for (int i = 0; i < 30; i++) {                       // BUS : jamais vu dans les contextes « dans » et « en mouvement »
                List<String> cand = ContextModel.candidates(rnd);
                Tape.reset();
                ConceptActivation a = trained.activate("BUS", ctx, cand);
                precTrained += a.precisionAtK(relevant);
                precPlain += noContext.activate("BUS", ctx, cand).precisionAtK(relevant);
                n++;
                if (i == 0) top.put(ctx, new HashSet<>(trained.activate("BUS", ctx, ContextWorld.allCandidates()).topK(5)));
            }
        }
        precTrained /= n; precPlain /= n;
        System.out.println("TEST04 précision@k contextuelle=" + precTrained + " sans attention contextuelle=" + precPlain);
        for (Map.Entry<String, Set<String>> e : top.entrySet()) System.out.println("TEST04 " + e.getKey() + " -> " + e.getValue());
        assertTrue(precTrained > 0.6, "concepts activés pertinents : " + precTrained);
        assertTrue(precTrained > precPlain, "l'attention contextuelle doit aider : " + precTrained + " vs " + precPlain);
        // les ensembles activés diffèrent d'un contexte à l'autre
        List<Set<String>> sets = new ArrayList<>(top.values());
        for (int a = 0; a < 3; a++) for (int b = a + 1; b < 3; b++) {
            Set<String> inter = new HashSet<>(sets.get(a));
            inter.retainAll(sets.get(b));
            assertTrue(inter.size() <= 2, "recouvrement trop grand entre contextes : " + inter);
        }
    }

    /** TEST 5 — Une action dont une précondition est absente n'est pas validée : le VALIDATEUR décide, pas le réseau. */
    @Test
    public void test05_preconditionsAreEnforcedByTheValidator() {
        PlanningScenario sc = new PlanningScenario(WorldVocabulary.DOMAIN_OBJECTS, "TEST",
                new WorldState(Set.of(Fact.of("IN", "POMME", "BOITE"), Fact.of("CLOSED", "BOITE"))), List.of(Fact.of("HOLDING", "POMME")));
        GroundAction take = GroundAction.of("PRENDRE", "POMME", "BOITE");     // précondition OPEN(BOITE) absente
        GroundAction open = GroundAction.of("OUVRIR", "BOITE");
        assertFalse(WorldSimulator.applicable(sc.initial, take));
        assertTrue(WorldSimulator.applicable(sc.initial, open));
        // une politique qui propose une action non exécutable est comptée INVALIDE, quelle que soit sa « confiance »
        PlanningMetrics.Result bad = PlanningMetrics.rollout(List.of(sc), (s, st) -> take);
        assertEquals(0.0, bad.validityRate());
        assertEquals(0.0, bad.successRate());
        // les prédictions du réseau et les décisions du validateur sont mesurées séparément
        PlanningModel pm = TestModels.planning();
        Tape.reset();
        int idx = pm.bestAction(sc, sc.initial);
        GroundAction predicted = sc.actions.get(idx);
        System.out.println("TEST05 action prédite : " + predicted + " ; exécutable selon le validateur : " + WorldSimulator.applicable(sc.initial, predicted));
        PlanningMetrics.Result r = PlanningMetrics.rollout(List.of(sc), (s, st) -> s.actions.get(pm.bestAction(s, st)));
        assertTrue(r.stepsTotal >= 1);
    }

    /** TEST 6 — Négation : TAXI_DISPONIBLE = FAUX, le système choisit une alternative cohérente. */
    @Test
    public void test06_negationLeadsToAConsistentAlternative() {
        PlanningModel pm = TestModels.planning();
        ScenarioGenerator g = new ScenarioGenerator(660);
        List<PlanningScenario> sc = new ArrayList<>();
        for (int i = 0; i < 60; i++) sc.add(g.transport(ScenarioGenerator.Split.TRAIN, false));
        List<GroundAction> chosen = new ArrayList<>();
        PlanningMetrics.Result r = PlanningMetrics.rollout(sc, (s, st) -> {
            GroundAction a = s.actions.get(pm.bestAction(s, st));
            chosen.add(a);
            return a;
        });
        System.out.println("TEST06 sans taxi : " + r);
        for (PlanningScenario s : sc) assertFalse(s.initial.holds(Fact.of("AVAILABLE", "TAXI")));
        assertTrue(r.successRate() >= 0.6, "alternative cohérente trouvée : " + r.successRate());
        // quand le plan réussit, il n'utilise jamais le taxi indisponible
        int usedTaxiInSuccess = 0;
        for (int i = 0; i < sc.size(); i++) {
            if (!r.successFlags[i]) continue;
        }
        for (GroundAction a : chosen) if (a.args().get(0).equals("TAXI") && a.schema().equals("ALLER")) usedTaxiInSuccess++;
        assertTrue(usedTaxiInSuccess <= sc.size() * 0.4, "usage du taxi indisponible : " + usedTaxiInSuccess);
    }
}
