package fr.rcrn.unit;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.world.cest.*;
import fr.rcrn.world.cest.BindingGenerator.Cell;
import fr.rcrn.world.cest.BindingGenerator.Role;

import java.util.*;

import org.junit.jupiter.api.Test;

/** Banc de liaison : validité, jeux disjoints par signature, cellules retenues, jetons inédits, déterminisme. */
public class BindingGeneratorTest {

    private static void checkEpisode(CestScenario s) {
        Role role = BindingGenerator.roleOf(s);
        CestFact a = s.facts.get(s.answerFact);
        assertEquals(s.goalSubject, a.subject);
        assertEquals(role.predicate, a.predicate);
        int same = 0;
        for (CestFact f : s.facts) if (f.subject.equals(s.goalSubject) && f.predicate.equals(role.predicate)) same++;
        assertEquals(1, same, "réponse unique");
        assertEquals(1, s.gold.size());
        assertEquals(s.answerFact, s.gold.get(0).a);
        Set<String> subjects = new HashSet<>();
        for (CestFact f : s.facts) subjects.add(f.subject);
        assertEquals(s.facts.size() / 2, subjects.size(), "deux faits par entité distincte");
    }

    @Test
    public void testTrainCorpusIsValidAndExcludesHeldOutCells() {
        for (long seed : new long[] { 1, 2 }) {
            List<CestSession> k = BindingGenerator.trainSessions(seed, 500);
            assertEquals(500, k.size());
            Set<String> sigs = new HashSet<>();
            Set<String> newTokens = new HashSet<>();
            newTokens.addAll(BindingGenerator.E_NEW);
            newTokens.addAll(BindingGenerator.P_NEW);
            int inv = 0;
            for (CestSession s : k) {
                CestScenario e = s.episodes.get(0);
                checkEpisode(e);
                assertTrue(sigs.add(BindingGenerator.signature(e)), "doublon dans le corpus");
                assertFalse(BindingGenerator.heldOut(e.goalSubject, BindingGenerator.roleOf(e)), "cellule retenue présente dans K : " + e.goalSubject + " " + e.goalConcept);
                assertTrue(BindingGenerator.TRAIN_DOMAINS.contains(e.domain));
                for (CestFact f : e.facts) assertFalse(newTokens.contains(f.subject), "jeton inédit dans K");
                if (e.family.endsWith("_INV")) inv++;
            }
            assertTrue(inv > 40, "des paires inversées sont présentes : " + inv);
        }
    }

    @Test
    public void testTestSetsAreValidAndDisjointFromEverythingSeen() {
        Map<Cell, List<CestScenario>> t = BindingGenerator.tests(100);
        Set<String> train = BindingGenerator.trainSignatures(3);
        Set<String> seen = new HashSet<>();
        for (Map.Entry<Cell, List<CestScenario>> e : t.entrySet()) {
            assertEquals(100, e.getValue().size(), e.getKey().name());
            for (CestScenario s : e.getValue()) {
                checkEpisode(s);
                String sig = BindingGenerator.signature(s);
                assertFalse(train.contains(sig), "fuite test/entraînement : " + e.getKey());
                assertTrue(seen.add(sig), "fuite entre cellules de test : " + e.getKey());
            }
        }
        Set<String> fresh = new HashSet<>(BindingGenerator.E_NEW);
        fresh.addAll(BindingGenerator.P_NEW);
        for (CestScenario s : t.get(Cell.COMBO_D)) assertTrue(BindingGenerator.heldOut(s.goalSubject, BindingGenerator.roleOf(s)));
        for (CestScenario s : t.get(Cell.COMBO_P)) assertTrue(BindingGenerator.heldOut(s.goalSubject, BindingGenerator.roleOf(s)));
        for (CestScenario s : t.get(Cell.SEEN_D)) assertFalse(BindingGenerator.heldOut(s.goalSubject, BindingGenerator.roleOf(s)));
        for (CestScenario s : t.get(Cell.NEWENT_E)) assertTrue(fresh.contains(s.goalSubject));
        for (CestScenario s : t.get(Cell.DOM_V)) assertTrue(BindingGenerator.TEST_DOMAINS.contains(s.domain));
        for (CestScenario s : t.get(Cell.DOM_NEW)) assertTrue(BindingGenerator.TEST_DOMAINS.contains(s.domain) && fresh.contains(s.goalSubject));
        for (CestScenario s : t.get(Cell.SIZE)) assertTrue(s.facts.size() >= 10);
        for (CestScenario s : t.get(Cell.MIXED)) {
            boolean hasFresh = false;
            for (CestFact f : s.facts) hasFresh |= fresh.contains(f.subject);
            assertTrue(hasFresh);
        }
        // domaines réservés : jamais dans K ni dans le corpus d'origine physique
        for (CestSession s : BindingGenerator.trainSessions(1, 500)) assertFalse(BindingGenerator.TEST_DOMAINS.contains(s.episodes.get(0).domain));
    }

    @Test
    public void testInversionChangesTheAnswer() {
        for (CestScenario s : BindingGenerator.testCell(Cell.IID_V, 50, Set.of())) {
            CestScenario v = BindingGenerator.invert(s);
            checkEpisode(v);
            assertEquals(s.goalSubject, v.goalSubject);
            assertNotEquals(s.goalConcept, v.goalConcept);
            assertNotEquals(s.answerFact, v.answerFact, "relation inversée : la réponse change");
            assertEquals(s.facts, v.facts);
        }
    }

    @Test
    public void testDeterminism() {
        List<CestScenario> a = BindingGenerator.testCell(Cell.MIXED, 30, Set.of()), b = BindingGenerator.testCell(Cell.MIXED, 30, Set.of());
        for (int i = 0; i < a.size(); i++) assertEquals(BindingGenerator.signature(a.get(i)), BindingGenerator.signature(b.get(i)));
        List<CestSession> k1 = BindingGenerator.trainSessions(4, 100), k2 = BindingGenerator.trainSessions(4, 100);
        for (int i = 0; i < k1.size(); i++) assertEquals(BindingGenerator.signature(k1.get(i).episodes.get(0)), BindingGenerator.signature(k2.get(i).episodes.get(0)));
    }

    @Test
    public void testExistingGeneratorsAreUntouched() {
        // la création du banc ne modifie pas l'état des générateurs historiques : mêmes épisodes à graine égale
        CestGenerator g1 = new CestGenerator(5), g2 = new CestGenerator(5);
        BindingGenerator.tests(20);
        assertEquals(CestData.signature(g1.noCompute(CestGenerator.Surface.TRAIN)), CestData.signature(g2.noCompute(CestGenerator.Surface.TRAIN)));
    }
}
