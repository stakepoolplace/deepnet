package fr.rcrn.unit;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.world.*;

import java.util.*;

import org.junit.jupiter.api.Test;

public class WorldTest {

    @Test
    public void testPlanLengthsMatchTheDesignedStructures() {
        ScenarioGenerator g = new ScenarioGenerator(1);
        Set<Integer> train = new TreeSet<>(), comp = new TreeSet<>(), deep = new TreeSet<>();
        for (int i = 0; i < 200; i++) {
            train.add(g.objects(ScenarioGenerator.Split.TRAIN).optimalLength);
            comp.add(g.objects(ScenarioGenerator.Split.COMP).optimalLength);
        }
        for (int i = 0; i < 20; i++) deep.add(g.objects(ScenarioGenerator.Split.DEEP).optimalLength);
        assertEquals(Set.of(1, 2, 5), train, "BOITE/REFRIGERATEUR : déjà ouvert 1, fermé 2, verrouillé 5");
        assertEquals(Set.of(2, 5), comp, "ARMOIRE : fermée 2, verrouillée 5");
        assertEquals(Set.of(8), deep, "double verrouillage : 8");
        Set<Integer> kit = new TreeSet<>();
        for (int i = 0; i < 100; i++) kit.add(g.kitchen(ScenarioGenerator.Split.TRAIN).optimalLength);
        assertEquals(Set.of(4, 6), kit, "cuisine : objet en main 4, dans le réfrigérateur 6");
    }

    @Test
    public void testNegatedPreconditionAndAlternativeRoute() {
        ScenarioGenerator g = new ScenarioGenerator(2);
        for (int i = 0; i < 50; i++) {
            PlanningScenario noTaxi = g.transport(ScenarioGenerator.Split.TRAIN, false);
            assertFalse(noTaxi.initial.holds(Fact.of("AVAILABLE", "TAXI")));
            List<GroundAction> plan = noTaxi.optimalPlan();
            assertEquals(2, plan.size(), "sans taxi ni voiture : BUS puis TRAIN");
            assertEquals("BUS", plan.get(0).args().get(0));
            PlanningScenario taxi = g.transport(ScenarioGenerator.Split.TRAIN, true);
            assertEquals(1, taxi.optimalPlan().size());
        }
        // OUVRIR exige NON verrouillé : précondition négative
        WorldState st = new WorldState(Set.of(Fact.of("CLOSED", "ARMOIRE"), Fact.of("LOCKED", "ARMOIRE")));
        assertFalse(WorldSimulator.applicable(st, GroundAction.of("OUVRIR", "ARMOIRE")));
        WorldState unlocked = new WorldState(Set.of(Fact.of("CLOSED", "ARMOIRE")));
        assertTrue(WorldSimulator.applicable(unlocked, GroundAction.of("OUVRIR", "ARMOIRE")));
    }

    @Test
    public void testOptimalFirstActionsAreApplicableAndProgress() {
        ScenarioGenerator g = new ScenarioGenerator(3);
        for (int i = 0; i < 40; i++) {
            PlanningScenario s = g.any(ScenarioGenerator.Split.TRAIN);
            List<GroundAction> first = WorldSimulator.optimalFirstActions(s.initial, s.goal, s.actions, 12);
            assertFalse(first.isEmpty());
            for (GroundAction a : first) {
                assertTrue(WorldSimulator.applicable(s.initial, a));
                List<GroundAction> rest = WorldSimulator.shortestPlan(WorldSimulator.apply(s.initial, a), s.goal, s.actions, 12);
                assertEquals(s.optimalLength - 1, rest.size());
            }
        }
    }

    @Test
    public void testTemporalOracleAndPairSplit() {
        TemporalScenarioGenerator gen = new TemporalScenarioGenerator(4);
        int unseenSeen = 0;
        for (int depth = 1; depth <= 6; depth++) {
            for (TemporalScenarioGenerator.PairPolicy pol : TemporalScenarioGenerator.PairPolicy.values()) {
                for (int i = 0; i < 30; i++) {
                    TemporalScenario s = gen.generate(depth, WorldVocabulary.DOMAIN_TRANSPORT,
                            i % 2 == 0 ? TemporalScenario.Direction.BACKWARD : TemporalScenario.Direction.FORWARD, pol);
                    assertEquals(depth, s.requiredInChainOrder().size());
                    assertEquals(TemporalOracle.solve(s), s.answer(), "l'oracle et la dérivation de référence doivent coïncider");
                    assertTrue(s.answer() >= 0 && s.answer() <= WorldVocabulary.MAX_HOUR);
                    boolean allSeen = true;
                    for (TemporalScenario.GoldStep st : s.gold) allSeen &= TemporalScenarioGenerator.seenPair(st.operandHour, st.duration);
                    if (pol == TemporalScenarioGenerator.PairPolicy.ONLY_SEEN) assertTrue(allSeen);
                    if (pol == TemporalScenarioGenerator.PairPolicy.AT_LEAST_ONE_UNSEEN) { assertFalse(allSeen); unseenSeen++; }
                    assertTrue(s.facts.size() >= depth && s.facts.size() <= 8, "au plus 8 rôles distincts");
                }
            }
        }
        assertTrue(unseenSeen > 0);
        // environ 80 % des couples sont « vus »
        int seen = 0, tot = 0;
        for (int h = 0; h <= 23; h++) for (int d = 1; d <= 8; d++) { tot++; if (TemporalScenarioGenerator.seenPair(h, d)) seen++; }
        assertTrue(seen / (double) tot > 0.7 && seen / (double) tot < 0.9, "part de couples vus : " + (double) seen / tot);
    }
}
