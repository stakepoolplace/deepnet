package fr.rcrn.unit;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.concept.Concept;
import fr.rcrn.context.ContextMemory;
import fr.rcrn.diagnostics.*;
import fr.rcrn.graph.RelationType;
import fr.rcrn.math.*;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;
import fr.rcrn.reasoning.CestReasoner;
import fr.rcrn.world.cest.*;

import java.util.*;

import org.junit.jupiter.api.Test;

/** Tests DÉTERMINISTES du protocole récursif (générateur, contrefactuels, interventions, réification, mémoire). Les capacités APPRISES sont mesurées par le benchmark, pas ici. */
public class RecursiveProtocolTest {

    private static CestModel tiny(boolean structure, boolean vector, boolean memory) {
        CestConfig c = new CestConfig();
        c.variant = CestConfig.Variant.A_INITIAL;
        c.d = 8; c.hidden = 16; c.heads = 2; c.seed = 91;
        c.zoom = true; c.recursive = true; c.activeSet = true;
        c.resultStructure = structure; c.resultVector = vector;
        c.zoomEmergence = memory; c.zoomMemory = memory;
        return new CestModel(c);
    }

    // ------------------------------------------------------------------------------------------------ générateur
    @Test
    public void chainsOfOneToFiveStepsHaveConsistentReferenceTraces() {
        for (CestGenerator.Dom d : CestGenerator.Dom.values()) {
            CestGenerator g = new CestGenerator(100 + d.ordinal());
            for (int L = 1; L <= 5; L++) for (int rep = 0; rep < 20; rep++) {
                CestScenario s = g.chainFamily(CestGenerator.ChainSpec.clean(d, L));
                assertEquals(L + 1, s.gold.size(), "L étapes de calcul + 1 lecture");
                assertEquals("LOOKUP", s.gold.get(L).skill);
                // rejouer la trace avec l'exécuteur typé : même réponse
                TypedValue acc = s.facts.get(s.gold.get(0).a).value;
                for (int i = 0; i < L; i++) acc = ArithmeticExecutor.execute(s.gold.get(i).op, acc, s.facts.get(s.gold.get(i).b).value);
                assertEquals(s.answer, acc);
                // la séquence est une chaîne : chaque modificateur suit le précédent
                int prev = s.gold.get(0).a;
                for (int i = 0; i < L; i++) { final int p = prev, cur = s.gold.get(i).b; assertTrue(s.follows.stream().anyMatch(f -> f[0] == cur && f[1] == p), "arête de séquence"); prev = cur; }
                assertEquals(s.goalSubject, s.facts.get(s.gold.get(0).a).subject, "l'objectif désigne la base de la chaîne");
            }
        }
    }

    @Test
    public void distractorsCompetingChainsCrossRelationsAndCyclesAreNotPartOfTheGoalChain() {
        CestGenerator g = new CestGenerator(7);
        for (CestGenerator.Dom d : List.of(CestGenerator.Dom.PHYS, CestGenerator.Dom.TEMP_NATIVE)) for (String fam : RecursiveTests.FAMILIES) for (int L : new int[] { 2, 3 }) {
            CestScenario s = g.chainFamily(RecursiveTests.familySpec(d, fam, L));
            Set<Integer> chain = new HashSet<>();
            chain.add(s.gold.get(0).a);
            for (int i = 0; i < L; i++) chain.add(s.gold.get(i).b);
            // aucun fait hors chaîne n'est référencé par la trace
            for (GoldStep st : s.gold) { if (st.a >= 0) assertTrue(chain.contains(st.a)); if (st.b >= 0) assertTrue(chain.contains(st.b)); }
            int mods = 0;
            for (CestFact f : s.facts) if (ScenarioSwap.isModifier(f)) mods++;
            if (fam.equals("S-2")) assertEquals(L + 1, mods, "un modificateur distracteur en plus");
            if (fam.equals("S-5")) assertEquals(L + 1, mods, "branche incorrecte plus courte : 1 modificateur");
            if (fam.equals("S-6")) assertEquals(L + L + 2, mods, "branche incorrecte plus longue : L+2 modificateurs");
            if (fam.equals("S-7")) assertTrue(s.cross.size() <= 3, "au plus 3 relations transversales");
            if (fam.equals("S-8")) { boolean cyc = false; for (int[] a : s.follows) for (int[] b : s.follows) cyc |= a[0] == b[1] && a[1] == b[0]; assertTrue(cyc, "cycle de séquence entre distracteurs"); }
            for (int[] c : s.cross) for (int[] f : s.follows) assertFalse((c[0] == f[0] && c[1] == f[1]) || (c[0] == f[1] && c[1] == f[0]), "transversal ≠ séquence");
        }
    }

    @Test
    public void reservedTestSetsAreDisjointFromEveryTrainingCorpusAndDeterministic() {
        Map<String, List<CestScenario>> a = RecursiveTests.build(), b = RecursiveTests.build();
        assertEquals(a.keySet(), b.keySet());
        Set<String> taken = new HashSet<>();
        for (long seed : new long[] { 1, 2, 3 }) for (CestSession s : new CestData(seed, 500, CestData.Regime.PHYSICAL_ONLY_DISTRACTORS).train) for (CestScenario e : s.episodes) taken.add(CestData.signature(e));
        for (Map.Entry<String, List<CestScenario>> e : a.entrySet()) {
            assertEquals(RecursiveTests.PER_CELL, e.getValue().size(), e.getKey());
            for (int i = 0; i < e.getValue().size(); i++) {
                assertFalse(taken.contains(CestData.signature(e.getValue().get(i))), "épisode de test présent dans l'entraînement : " + e.getKey());
                assertEquals(CestData.signature(e.getValue().get(i)), CestData.signature(b.get(e.getKey()).get(i)), "reproductible");
            }
        }
    }

    // ------------------------------------------------------------------------------------------------ contrefactuels
    @Test
    public void counterfactualTransformsKeepOrChangeExactlyWhatTheyShould() {
        CestGenerator g = new CestGenerator(11);
        CestScenario s = g.chainFamily(CestGenerator.ChainSpec.clean(CestGenerator.Dom.TEMP_NATIVE, 3));
        CestScenario r = Counterfactuals.renameSubjects(s);
        assertNotNull(r);
        assertEquals(s.follows.size(), r.follows.size());
        for (int i = 0; i < s.follows.size(); i++) assertArrayEquals(s.follows.get(i), r.follows.get(i), "relations inchangées");
        assertNotEquals(s.facts.get(0).subject, r.facts.get(0).subject, "identité changée");
        assertEquals(s.answer, r.answer);
        CestScenario p = Counterfactuals.permuteRelations(s);
        if (p != null) {
            List<Integer> before = Counterfactuals.chainMods(s), after = Counterfactuals.chainMods(p);
            assertNotEquals(before, after, "ordre de la chaîne changé");
            assertEquals(new HashSet<>(before), new HashSet<>(after), "mêmes concepts");
            TypedValue acc = p.facts.get(p.gold.get(0).a).value;
            for (int i = 0; i < 3; i++) acc = ArithmeticExecutor.execute(p.gold.get(i).op, acc, p.facts.get(p.gold.get(i).b).value);
            assertEquals(p.answer, acc, "trace recalculée par l'exécuteur");
        }
        CestScenario u = Counterfactuals.addUnrelated(s, 2, 5);
        assertEquals(s.facts.size() + 2, u.facts.size());
        assertEquals(s.gold.size(), u.gold.size());
        CestScenario c = Counterfactuals.removeRelation(s, 1);
        assertEquals(2, c.gold.size(), "chaîne coupée après 1 étape : 1 calcul + lecture");
        assertEquals(s.gold.get(0).result, c.answer);
        assertTrue(Counterfactuals.removeRelation(s, 0) == null && Counterfactuals.removeRelation(s, 3) == null);
    }

    // ------------------------------------------------------------------------------------------------ réification, interventions
    @Test
    public void reifiedResultsKeepProvenanceDependenciesAndNetworkComputedEmbeddings() {
        CestModel m = tiny(true, true, false);
        CestScenario sc = new CestGenerator(21).chainFamily(CestGenerator.ChainSpec.clean(CestGenerator.Dom.TEMP_NATIVE, 3));
        Tape.reset();
        CestReasoner.Episode ep = new CestReasoner(m).run(sc, null, CestReasoner.Mode.TF, false);
        assertEquals(3, ep.resultIds.size());
        for (String id : ep.resultIds) {
            Concept c = ep.graph.get(id);
            assertEquals("SKILL_RESULT", c.provenance.operation());
            assertFalse(c.provenance.sources().isEmpty());
            assertFalse(ep.graph.targets(id, RelationType.DERIVED_FROM).isEmpty());
            for (double x : c.embedding.v) assertTrue(Double.isFinite(x));
            assertTrue(m.composer.decodeSlots(c.embedding).length == 4);
        }
        // la 2e opération consomme le résultat de la 1re (dépendance du graphe), pas une copie de sa valeur
        assertTrue(ep.graph.targets(ep.resultIds.get(1), RelationType.DERIVED_FROM).contains(ep.resultIds.get(0)));
        assertNotEquals(ep.graph.get(ep.resultIds.get(0)).embedding.v[0], ep.graph.get(ep.resultIds.get(1)).embedding.v[0], 0.0);
    }

    @Test
    public void interventionsAreReversibleAndOnlyActOnTheChannelsTheModelHas() {
        CestScenario sc = new CestGenerator(22).chainFamily(CestGenerator.ChainSpec.clean(CestGenerator.Dom.TEMP_NATIVE, 3));
        // modèle SANS canal vecteur : les interventions vecteur ne peuvent rien changer
        CestModel noVec = tiny(true, false, false);
        CestReasoner r0 = new CestReasoner(noVec);
        List<String> control = ChainEval.decisions(r0, sc, null);
        assertEquals(control, ChainEval.decisions(r0, sc, new ZoomBinding.Intervention(ZoomBinding.Mode.VEC_ZERO, 1)));
        assertEquals(control, ChainEval.decisions(r0, sc, new ZoomBinding.Intervention(ZoomBinding.Mode.VEC_RANDOM, 1)));
        assertEquals(control, ChainEval.decisions(r0, sc, null), "restauration : décisions identiques au contrôle");
        // modèle AVEC canal vecteur : l'intervention agit sur les poids d'attention et se restaure
        CestModel vec = tiny(false, true, false);
        CestReasoner r1 = new CestReasoner(vec);
        Tape.reset();
        CestReasoner.Episode a = r1.run(sc, null, CestReasoner.Mode.TF, false);
        double[] wCtl = a.pointerAWeights.get(1).clone();
        r1.intervention = new ZoomBinding.Intervention(ZoomBinding.Mode.VEC_RANDOM, 1);
        Tape.reset();
        double[] wIv = r1.run(sc, null, CestReasoner.Mode.TF, false).pointerAWeights.get(1);
        assertFalse(Arrays.equals(wCtl, wIv), "le vecteur réifié influence l'attention du pas suivant");
        r1.intervention = null;
        Tape.reset();
        assertArrayEquals(wCtl, r1.run(sc, null, CestReasoner.Mode.TF, false).pointerAWeights.get(1), 0.0, "restauration exacte");
        // intervention de STRUCTURE : retire relations et jetons hérités : l'attention change
        CestModel st = tiny(true, false, false);
        CestReasoner r2 = new CestReasoner(st);
        Tape.reset();
        double[] s0 = r2.run(sc, null, CestReasoner.Mode.TF, false).pointerAWeights.get(1).clone();
        r2.intervention = new ZoomBinding.Intervention(ZoomBinding.Mode.STRUCT_REMOVE, 1);
        Tape.reset();
        assertFalse(Arrays.equals(s0, r2.run(sc, null, CestReasoner.Mode.TF, false).pointerAWeights.get(1)));
    }

    @Test
    public void resultVectorChannelHasExactGradientsAndAblatedChannelsCreateNoParameters() {
        CestModel plain = tiny(true, false, false), withVec = tiny(true, true, false);
        assertNull(plain.resultProj);
        assertNotNull(withVec.resultProj);
        assertTrue(withVec.ps.count() > plain.ps.count());
        CestScenario sc = new CestGenerator(23).chainFamily(CestGenerator.ChainSpec.clean(CestGenerator.Dom.PHYS, 2));
        CestReasoner rr = new CestReasoner(withVec);
        CestSession s = CestSession.single(sc);
        double e = GradCheck.maxRelError(() -> CestReasoner.sessionLoss(rr.runSession(s, CestReasoner.Mode.TRAIN, true, false)), withVec.ps, 6, 3);
        assertTrue(e < 1e-4, "gradients du canal vecteur : " + e);
        // la structure héritée peut être désactivée : le résultat n'a alors ni ABOUT ni arête de séquence rattachée
        CestModel noStruct = tiny(false, false, false);
        Tape.reset();
        CestReasoner.Episode ep = new CestReasoner(noStruct).run(sc, null, CestReasoner.Mode.TF, false);
        assertFalse(ep.graph.hasRelation("G", ep.resultIds.get(0), RelationType.ABOUT));
    }

    // ------------------------------------------------------------------------------------------------ mémoire
    @Test
    public void memoryConditionsNeverChangeTheWeightsAndEachConditionIsDistinguishable() {
        CestModel m = tiny(true, false, true);
        List<double[]> before = m.ps.snapshot();
        CestReasoner rr = new CestReasoner(m);
        CestGenerator g = new CestGenerator(31);
        CestSession sess = g.convention(CestGenerator.Surface.TRAIN, true, 1);
        ContextMemory mem = new ContextMemory(m.cfg.memoryCapacity, m.cfg.d);
        Tape.reset();
        rr.run(sess.episodes.get(0), mem, CestReasoner.Mode.FREE, false);
        Tape.reset();
        double[] linked = rr.run(sess.episodes.get(1), mem, CestReasoner.Mode.FREE, false).pointerAWeights.get(0).clone();
        rr.memoryLinks = false;
        Tape.reset();
        double[] unlinked = rr.run(sess.episodes.get(1), mem, CestReasoner.Mode.FREE, false).pointerAWeights.get(0);
        rr.memoryLinks = true;
        if (!mem.isEmpty()) assertFalse(Arrays.equals(linked, unlinked), "retirer les relations de la focale change la lecture");
        Operation opp = sess.episodes.get(0).conventionOp == Operation.ADD ? Operation.SUB : Operation.ADD;
        assertNotNull(g.conventionDemo(CestGenerator.Surface.TRAIN, true, opp));
        List<double[]> after = m.ps.snapshot();
        for (int i = 0; i < before.size(); i++) assertArrayEquals(before.get(i), after.get(i), 0.0, "poids strictement identiques pendant le rappel");
    }

    // ------------------------------------------------------------------------------------------------ évaluation
    @Test
    public void chainEvaluationIsDeterministicAndReportsAllRequestedMetrics() {
        CestModel m = tiny(true, false, false);
        List<CestScenario> eps = new ArrayList<>();
        CestGenerator g = new CestGenerator(41);
        for (int i = 0; i < 6; i++) eps.add(g.chainFamily(CestGenerator.ChainSpec.clean(CestGenerator.Dom.TEMP_REL, 1 + i % 3)));
        ChainEval.Agg a = ChainEval.run(m, eps, "t"), b = ChainEval.run(m, eps, "t");
        Map<String, Double> x = new TreeMap<>(), y = new TreeMap<>();
        a.into(x, "r");
        b.into(y, "r");
        assertEquals(x, y, "évaluation déterministe");
        for (String k : List.of("e2e", "stepExact", "A", "B", "op", "decision", "stepsExact", "execSteps", "premature", "unneeded", "ptrErr", "dec.k1")) assertTrue(x.containsKey("r." + k), "métrique manquante : " + k);
    }
}
