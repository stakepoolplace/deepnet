package fr.rcrn.unit;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.math.*;
import fr.rcrn.world.cest.*;

import java.util.*;

import org.junit.jupiter.api.Test;

/** Le générateur CEST est cohérent avec l'exécuteur déterministe ; aucune fuite entre TRAIN/VALIDATION/TEST. */
public class CestWorldTest {

    private static void checkGold(CestScenario s) {
        List<TypedValue> results = new ArrayList<>();
        for (GoldStep g : s.gold) {
            if (g.op == Operation.NONE) {
                assertEquals("LOOKUP", g.skill);
                if (s.answerFact >= 0) assertEquals(s.answerFact, g.a);
                else assertTrue(GoldStep.isResult(g.a), "la lecture finale désigne le dernier résultat : " + s.family);
                continue;
            }
            TypedValue a = valueOf(s, g.a, results), b = g.b == GoldStep.NULL_REF ? null : valueOf(s, g.b, results);
            assertEquals(g.result, ArithmeticExecutor.execute(g.op, a, b), s.family + " : trace de référence");
            results.add(g.result);
        }
        if (s.answerFact < 0) assertEquals(results.get(results.size() - 1), s.answer);
        for (int[] f : s.follows) { assertTrue(f[0] >= 0 && f[0] < s.facts.size() && f[1] >= 0 && f[1] < s.facts.size()); assertNotEquals(f[0], f[1]); }
    }

    private static TypedValue valueOf(CestScenario s, int ref, List<TypedValue> results) {
        if (GoldStep.isResult(ref)) return results.get(GoldStep.resultIndex(ref));
        assertTrue(ref >= 0 && ref < s.facts.size(), "référence valide : " + ref);
        return s.facts.get(ref).value;
    }

    @Test
    public void testExecutorTypeRules() {
        assertEquals(TypedValue.quantity(11, "OBJETS"), ArithmeticExecutor.execute(Operation.SUB, TypedValue.quantity(15, "OBJETS"), TypedValue.quantity(4, "OBJETS")));
        assertEquals(TypedValue.duration(11, "MINUTES"), ArithmeticExecutor.execute(Operation.SUB, TypedValue.duration(15, "MINUTES"), TypedValue.duration(4, "MINUTES")));
        assertEquals(TypedValue.clock(9), ArithmeticExecutor.execute(Operation.SUB, TypedValue.clock(11), TypedValue.duration(2, "HEURES")));
        assertEquals(TypedValue.duration(2, "HEURES"), ArithmeticExecutor.execute(Operation.SUB, TypedValue.clock(11), TypedValue.clock(9)));
        assertEquals(TypedValue.quantity(14, "KG"), ArithmeticExecutor.execute(Operation.MUL, TypedValue.quantity(7, "KG"), TypedValue.number(2)));
        assertEquals(TypedValue.bool(true), ArithmeticExecutor.execute(Operation.CMP, TypedValue.quantity(9, "EUROS"), TypedValue.quantity(4, "EUROS")));
        assertEquals(TypedValue.duration(2, "HEURES"), ArithmeticExecutor.execute(Operation.CONV, TypedValue.duration(120, "MINUTES"), null));
        // incompatibilités : unités, genres, domaines
        assertThrows(IncompatibleOperandsException.class, () -> ArithmeticExecutor.execute(Operation.ADD, TypedValue.quantity(1, "KG"), TypedValue.quantity(1, "EUROS")));
        assertThrows(IncompatibleOperandsException.class, () -> ArithmeticExecutor.execute(Operation.ADD, TypedValue.clock(5), TypedValue.clock(6)));
        assertThrows(IncompatibleOperandsException.class, () -> ArithmeticExecutor.execute(Operation.SUB, TypedValue.clock(1), TypedValue.duration(3, "HEURES")));
        assertThrows(IncompatibleOperandsException.class, () -> ArithmeticExecutor.execute(Operation.CONV, TypedValue.duration(90, "MINUTES"), null));
        assertThrows(IncompatibleOperandsException.class, () -> ArithmeticExecutor.execute(Operation.CMP, TypedValue.quantity(2, "KG"), TypedValue.duration(1, "HEURES")));
        assertThrows(IncompatibleOperandsException.class, () -> ArithmeticExecutor.execute(Operation.NONE, TypedValue.number(1), null));
        assertThrows(IncompatibleOperandsException.class, () -> ArithmeticExecutor.execute(Operation.ADD, null, TypedValue.number(1)));
    }

    @Test
    public void testEveryFamilyHasAConsistentReferenceTrace() {
        CestGenerator g = new CestGenerator(1);
        for (int i = 0; i < 300; i++) {
            checkGold(g.explicit(CestGenerator.Surface.TRAIN));
            checkGold(g.explicit(CestGenerator.Surface.NEW));
            checkGold(g.implicitPhys(CestGenerator.Surface.TRAIN));
            checkGold(g.implicitTemp(CestGenerator.Surface.TRAIN, 1 + i % 3, false, false));
            checkGold(g.implicitTemp(CestGenerator.Surface.NEW, 1 + i % 2, true, true));
            checkGold(g.nested(CestGenerator.Surface.TRAIN));
            checkGold(g.noCompute(CestGenerator.Surface.NEW));
            checkGold(g.compositionalPhys(2 + i % 2));
            CestScenario c = g.control(g.implicitPhys(CestGenerator.Surface.TRAIN));
            checkGold(c);
            for (CestScenario e : g.convention(CestGenerator.Surface.TRAIN, i % 2 == 0, 2).episodes) checkGold(e);
        }
    }

    @Test
    public void testNumbersAloneDoNotImplyComputation() {
        CestGenerator g = new CestGenerator(2);
        int lookups = 0;
        for (int i = 0; i < 200; i++) {
            CestScenario s = g.noCompute(CestGenerator.Surface.TRAIN);
            assertEquals(1, s.gold.size());
            assertEquals(Operation.NONE, s.gold.get(0).op);
            boolean hasNumber = false;
            for (CestFact f : s.facts) hasNumber |= f.valueConcept.startsWith("NUM_");
            assertTrue(hasNumber, "l'épisode contient bien des nombres");
            lookups++;
        }
        // contrôle : mêmes faits, objectif de lecture -> aucune opération
        CestScenario b = g.implicitPhys(CestGenerator.Surface.TRAIN);
        CestScenario c = g.control(b);
        assertEquals(b.facts, c.facts);
        assertEquals(Operation.NONE, c.gold.get(0).op);
        assertNotEquals(b.goalConcept, c.goalConcept);
        assertEquals(200, lookups);
    }

    @Test
    public void testConventionSessionsShareOneHiddenConvention() {
        CestGenerator g = new CestGenerator(3);
        Set<Operation> seen = new HashSet<>();
        for (int i = 0; i < 100; i++) {
            CestSession s = g.convention(CestGenerator.Surface.TRAIN, i % 2 == 0, 3);
            assertEquals(4, s.episodes.size());
            assertTrue(s.episodes.get(0).explicitOperatorGiven);
            Operation c = s.episodes.get(0).conventionOp;
            seen.add(c);
            boolean demoHasOperatorFact = false;
            for (CestFact f : s.episodes.get(0).facts) demoHasOperatorFact |= f.predicate.equals("HAS_OPERATOR");
            assertTrue(demoHasOperatorFact);
            for (int k = 1; k < 4; k++) {
                CestScenario t = s.episodes.get(k);
                assertEquals(c, t.conventionOp);
                assertFalse(t.explicitOperatorGiven);
                for (CestFact f : t.facts) assertNotEquals("HAS_OPERATOR", f.predicate, "aucun opérateur explicite dans les tests");
                assertEquals(c, t.gold.get(0).op);
            }
        }
        assertEquals(Set.of(Operation.ADD, Operation.SUB), seen, "la convention varie d'une session à l'autre");
    }

    @Test
    public void testNoLeakBetweenTrainValidationAndTest() {
        CestData d = new CestData(5, 120);
        Set<String> test = new HashSet<>();
        for (List<CestSession> l : d.tests.values()) for (CestSession s : l) for (CestScenario e : s.episodes) test.add(CestData.signature(e));
        for (CestSession s : d.train) for (CestScenario e : s.episodes) assertFalse(test.contains(CestData.signature(e)), "fuite train->test : " + e.family);
        for (CestSession s : d.validation) for (CestScenario e : s.episodes) assertFalse(test.contains(CestData.signature(e)), "fuite validation->test : " + e.family);
        for (CestScenario e : d.exposure) assertFalse(test.contains(CestData.signature(e)));
        Set<String> tr = new HashSet<>();
        for (CestSession s : d.train) for (CestScenario e : s.episodes) tr.add(CestData.signature(e));
        for (CestSession s : d.validation) for (CestScenario e : s.episodes) assertFalse(tr.contains(CestData.signature(e)), "fuite train->validation");
        assertTrue(d.train.size() > 400);
        for (String k : List.of("IID", "NEW_SURFACE", "CONTROL_COMPUTE", "CONTROL_LOOKUP", "COMPOSITIONAL", "CONVENTION")) assertFalse(d.tests.get(k).isEmpty(), k);
    }

    @Test
    public void testNewSurfaceReallyUsesUnseenConcepts() {
        CestData d = new CestData(6, 60);
        Set<String> trainSubjects = new HashSet<>();
        for (CestSession s : d.train) for (CestScenario e : s.episodes) for (CestFact f : e.facts) trainSubjects.add(f.subject);
        int unseen = 0, total = 0;
        for (CestSession s : d.tests.get("NEW_SURFACE")) for (CestScenario e : s.episodes) {
            if (e.family.equals("NO_COMPUTE")) continue;
            total++;
            boolean any = false;
            for (CestFact f : e.facts) any |= !trainSubjects.contains(f.subject) && !f.subject.equals("EXPR") && !f.subject.equals("AJUSTEMENT");
            if (any) unseen++;
        }
        assertEquals(total, unseen, "chaque épisode NEW_SURFACE contient au moins un sujet jamais vu à l'entraînement");
    }
}
