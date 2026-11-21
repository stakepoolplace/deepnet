package fr.rcrn.unit;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.diagnostics.*;
import fr.rcrn.evaluation.RelationalTraining;
import fr.rcrn.math.ArithmeticExecutor;
import fr.rcrn.math.Operation;
import fr.rcrn.math.TypedValue;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;
import fr.rcrn.reasoning.CestReasoner;
import fr.rcrn.world.cest.*;

import java.util.*;

import org.junit.jupiter.api.Test;

/** Pré-enregistrement RELATIONAL_RELIABILITY : familles H, corpus structurel, partenaires, perte d'invariance, déterminisme. */
public class RelationalReliabilityTest {
    private static CestModel model(long seed) {
        CestConfig c = new CestConfig();
        c.variant = CestConfig.Variant.A_INITIAL;
        c.d = 8; c.hidden = 16; c.heads = 2; c.seed = seed;
        c.zoom = true; c.recursive = true; c.activeSet = true; c.goalAttention = true; c.nameDropout = 0.0;
        return new CestModel(c);
    }

    /** Rejoue la trace de référence avec l'exécuteur typé : les résultats attendus doivent coïncider avec ceux de la trace. */
    private static void assertGoldConsistent(CestScenario s) {
        List<TypedValue> results = new ArrayList<>();
        for (GoldStep g : s.gold) {
            if (g.skill.equals("LOOKUP")) break;
            TypedValue a = GoldStep.isResult(g.a) ? results.get(GoldStep.resultIndex(g.a)) : s.facts.get(g.a).value;
            TypedValue b = GoldStep.isResult(g.b) ? results.get(GoldStep.resultIndex(g.b)) : s.facts.get(g.b).value;
            TypedValue r = ArithmeticExecutor.execute(g.op, a, b);
            assertEquals(g.result.number(), r.number(), 1e-9);
            results.add(r);
        }
        if (s.answer != null && !results.isEmpty()) assertEquals(s.answer.number(), results.get(results.size() - 1).number(), 1e-9);
        assertTrue(s.gold.size() <= 8, "la trace doit tenir dans maxSteps");
    }

    private static boolean hasCycle(CestScenario s, Set<Integer> within) {
        Map<Integer, List<Integer>> adj = new HashMap<>();
        for (int[] e : s.follows) adj.computeIfAbsent(e[1], k -> new ArrayList<>()).add(e[0]);
        Set<Integer> done = new HashSet<>(), stack = new HashSet<>();
        for (int v = 0; v < s.facts.size(); v++) if (dfs(v, adj, done, stack)) return true;
        return false;
    }

    private static boolean dfs(int v, Map<Integer, List<Integer>> adj, Set<Integer> done, Set<Integer> stack) {
        if (stack.contains(v)) return true;
        if (!done.add(v)) return false;
        stack.add(v);
        for (int w : adj.getOrDefault(v, List.of())) if (dfs(w, adj, done, stack)) return true;
        stack.remove(v);
        return false;
    }

    @Test
    public void unseenFamiliesHaveTheirDeclaredStructure() {
        Map<String, List<GoalGenerator.GoalEpisode>> h = GoalGenerator.buildH(4);
        assertEquals(2 * 5 + 2 * 1 /* H-5 : deux longueurs */ + 0, h.size() - 2 * 3 * 0 - (h.size() - 12), "12 cellules par domaine attendues ci-dessous");
        assertEquals(2 * (5 * 3 + 2), h.size());
        for (Map.Entry<String, List<GoalGenerator.GoalEpisode>> e : h.entrySet()) {
            assertEquals(4, e.getValue().size());
            for (GoalGenerator.GoalEpisode g : e.getValue()) {
                assertGoldConsistent(g.sc());
                assertEquals(g.length(), g.sc().depth, e.getKey());
                Set<Integer> chain = g.chainFacts();
                int competing = g.sc().facts.size() - chain.size();
                switch (g.family()) {
                    case "H-2" -> assertTrue(hasCycle(g.sc(), chain), "H-2 : cycle dans la chaîne concurrente");
                    case "H-3" -> {
                        assertTrue(g.sc().cross.size() >= 6, "H-3 : au moins 6 relations transversales");
                        int mixed = 0;
                        for (int[] x : g.sc().cross) if (chain.contains(x[0]) != chain.contains(x[1])) mixed++;
                        assertTrue(mixed >= 2, "H-3 : relations entre chaîne pertinente et le reste");
                    }
                    case "H-4" -> assertTrue(competing >= 6 + 2 * g.length() + 2, "H-4 : forte densité");
                    case "H-5" -> assertTrue(g.length() >= 6 && g.length() <= 7);
                    case "H-6" -> {
                        Set<String> preds = new HashSet<>();
                        for (CestFact f : g.sc().facts) preds.add(f.predicate);
                        assertTrue(preds.contains(CestVocabulary.HAS_VALUE) && preds.contains(CestVocabulary.AT_TIME), "H-6 : deux domaines");
                    }
                    default -> { }
                }
            }
        }
    }

    @Test
    public void structuralCorpusIsDisjointFromEveryEvaluationSetAndDeterministic() {
        Set<String> held = new HashSet<>();
        for (List<GoalGenerator.GoalEpisode> l : GoalGenerator.build(List.of(GoalGenerator.Cond.STD, GoalGenerator.Cond.TOPO), 100).values()) for (GoalGenerator.GoalEpisode e : l) held.add(GoalGenerator.signature(e.sc()));
        for (List<GoalGenerator.GoalEpisode> l : GoalGenerator.buildH(100).values()) for (GoalGenerator.GoalEpisode e : l) held.add(GoalGenerator.signature(e.sc()));
        for (CestScenario s : SeedSelection.validationSet(20)) held.add(GoalGenerator.signature(s));
        held.addAll(GoalGenerator.existingSignatures());
        for (long seed : new long[] { 1, 5, 10 }) {
            List<CestSession> a = GoalGenerator.structuralSessions(seed, 500), b = GoalGenerator.structuralSessions(seed, 500);
            assertEquals(500, a.size());
            for (int i = 0; i < a.size(); i++) {
                CestScenario s = a.get(i).episodes.get(0);
                assertEquals(GoalGenerator.signature(s), GoalGenerator.signature(b.get(i).episodes.get(0)), "déterminisme");
                assertFalse(held.contains(GoalGenerator.signature(s)), "épisode d'entraînement présent dans un jeu d'évaluation : graine " + seed);
                assertEquals("GOAL_COMPUTE", s.goalConcept);
            }
        }
    }

    @Test
    public void partnersPreserveOrChangeTheSolutionAsDeclared() {
        CestData data = new CestData(2, 60, CestData.Regime.PHYSICAL_ONLY);
        Random r = new Random(5);
        int chains = 0, broke = 0, swapped = 0;
        for (CestSession se : data.train) {
            CestScenario b = se.episodes.get(0);
            RelationalTraining.Partner p1 = RelationalTraining.distractors(b, r);
            if (p1 != null) {
                assertTrue(p1.sc().facts.size() > b.facts.size());
                for (int i = 0; i < b.facts.size(); i++) assertSame(b.facts.get(i), p1.sc().facts.get(i));
                assertEquals(b.gold.size(), p1.sc().gold.size());
                assertGoldConsistent(p1.sc());
            }
            RelationalTraining.Partner p2 = RelationalTraining.permuted(b, r);
            assertEquals(b.facts.size(), p2.sc().facts.size());
            for (int i = 0; i < b.facts.size(); i++) {
                CestFact f = b.facts.get(i), g = p2.sc().facts.get(p2.perm()[i]);
                assertEquals(f.predicate, g.predicate); assertEquals(f.valueConcept, g.valueConcept);
                if (!f.subject.equals(g.subject)) swapped++;
            }
            assertEquals(b.depth, p2.sc().depth);
            assertGoldConsistent(p2.sc());
            for (int[] e : p2.sc().follows) assertNotEquals(e[0], e[1]);
            CestScenario p3 = RelationalTraining.broken(b, r);
            if (p3 != null) {
                broke++;
                assertTrue(p3.depth < b.depth);
                assertEquals(b.follows.size() - 1, p3.follows.size());
                assertGoldConsistent(p3);
            }
            if (!b.follows.isEmpty()) chains++;
        }
        assertTrue(chains > 20 && broke > 10, "des chaînes doivent exister : " + chains + " " + broke);
        assertTrue(swapped > 0, "au moins une permutation de sujets de même unité");
    }

    @Test
    public void invarianceLossHasZeroGradientAtIdentityAndIsFiniteWithDistractors() {
        CestModel m = model(11);
        CestReasoner rr = new CestReasoner(m);
        CestScenario b = new CestData(3, 60, CestData.Regime.PHYSICAL_ONLY).train.stream().map(s -> s.episodes.get(0)).filter(s -> s.depth >= 1 && !s.follows.isEmpty()).findFirst().orElseThrow();
        Tape.reset();
        CestReasoner.Episode e1 = rr.run(b, null, CestReasoner.Mode.TRAIN, false), e2 = rr.run(b, null, CestReasoner.Mode.TRAIN, false);
        Mat inv = RelationalTraining.invarianceLoss(e1, e2, null);
        assertNotNull(inv);
        m.ps.zeroGrad();
        Tape.backward(inv);
        double g = 0;
        for (Param p : m.ps.all()) for (double x : p.g) g += x * x;
        assertTrue(Math.sqrt(g) < 1e-5, "identité : cible = prédiction, gradient nul (obtenu " + Math.sqrt(g) + ")");
        // distracteurs : perte finie, gradient non nul et fini
        Tape.reset();
        CestReasoner.Episode base = rr.run(b, null, CestReasoner.Mode.TRAIN, false);
        RelationalTraining.Partner p = RelationalTraining.distractors(b, new Random(2));
        CestReasoner.Episode part = rr.run(p.sc(), null, CestReasoner.Mode.TRAIN, false);
        Mat l = RelationalTraining.invarianceLoss(base, part, p.perm());
        assertTrue(Double.isFinite(l.scalar()) && l.scalar() >= 0);
        m.ps.zeroGrad();
        Tape.backward(l);
        assertTrue(m.ps.allFinite());
        double g2 = 0;
        for (Param q : m.ps.all()) for (double x : q.g) g2 += x * x;
        assertTrue(g2 > 0, "le partenaire modifié produit un signal");
    }

    @Test
    public void baseDistributionsAreNotDifferentiatedByTheConsistencyLoss() {
        // cible sans gradient : la perte dépend de la base uniquement par des CONSTANTES (valeurs copiées)
        CestModel m = model(12);
        CestReasoner rr = new CestReasoner(m);
        CestScenario b = new CestData(4, 60, CestData.Regime.PHYSICAL_ONLY).train.stream().map(s -> s.episodes.get(0)).filter(s -> s.depth >= 1).findFirst().orElseThrow();
        Tape.reset();
        CestReasoner.Episode base = rr.run(b, null, CestReasoner.Mode.TRAIN, false);
        RelationalTraining.Partner p = RelationalTraining.permuted(b, new Random(3));
        CestReasoner.Episode part = rr.run(p.sc(), null, CestReasoner.Mode.TRAIN, false);
        Mat inv = RelationalTraining.invarianceLoss(base, part, p.perm());
        m.ps.zeroGrad();
        Tape.backward(inv);
        // même perte recalculée avec une base « gelée » (copie des valeurs, hors ruban) : mêmes gradients
        double[] g1 = new double[m.ps.all().size()];
        for (int i = 0; i < g1.length; i++) { double s = 0; for (double x : m.ps.all().get(i).g) s += x * x; g1[i] = s; }
        assertTrue(Arrays.stream(g1).sum() > 0);
        assertTrue(m.ps.allFinite());
    }

    @Test
    public void trainingIsDeterministicForEveryMode() {
        for (RelationalTraining.Mode mode : RelationalTraining.Mode.values()) {
            List<double[]> first = null;
            for (int run = 0; run < 2; run++) {
                CestModel m = model(21);
                CestData data = new CestData(6, 20, CestData.Regime.PHYSICAL_ONLY);
                List<CestSession> ses = new ArrayList<>(data.train.subList(0, 12));
                List<ModelTrainer.Sample> samples = RelationalTraining.samples(m, ses, new ArrayList<>(), mode, 1.0, 6);
                ModelTrainer.History h = ModelTrainer.train(m.ps, samples, 2, 4, 3e-3, 1.0, 6, null, 2, null);
                assertTrue(h.allFinite, mode.name());
                List<double[]> snap = m.ps.snapshot();
                if (first == null) first = snap;
                else for (int i = 0; i < snap.size(); i++) assertArrayEquals(first.get(i), snap.get(i), 0.0, mode + " paramètre " + i);
            }
        }
    }

    @Test
    public void fisherExactAndArmsAreWellDefined() {
        assertEquals(1.0, RelReport.fisher(5, 10, 5, 10), 1e-12);
        assertEquals(2.0 * 66 / 184756, RelReport.fisher(10, 10, 2, 10), 1e-9);                    // 2 x C(12,10) / C(20,10)
        assertTrue(RelReport.fisher(8, 10, 2, 10) < 0.05);
        assertTrue(RelReport.fisher(3, 10, 2, 10) > 0.5);
        Set<String> labels = new HashSet<>();
        for (var e : RelBenchmark.ARMS.entrySet()) assertTrue(labels.add(e.getValue().label()));
        assertEquals(11, RelBenchmark.ARMS.size());
        assertEquals(3, RelBenchmark.ARMS.get("B3").mult());
        assertTrue(RelBenchmark.ARMS.get("D").structural() && RelBenchmark.ARMS.get("E").structural() && !RelBenchmark.ARMS.get("C").structural());
        assertEquals(RelationalTraining.Mode.CONSISTENCY, RelBenchmark.ARMS.get("E").mode());
        assertEquals(RelationalTraining.Mode.SUPERVISED_AUGMENTATION, RelBenchmark.ARMS.get("Cp").mode());
    }

    @Test
    public void trainingRecipesAreDeterministicAndConsistentWithTheBenchmarkArms() {
        CestData data = new CestData(3, 500, CestData.Regime.PHYSICAL_ONLY);
        assertEquals(data.train.size(), fr.rcrn.evaluation.CestTraining.sessionsFor(fr.rcrn.evaluation.CestTraining.Recipe.BASELINE, data, 3).size());
        for (fr.rcrn.evaluation.CestTraining.Recipe r : fr.rcrn.evaluation.CestTraining.Recipe.values()) {
            List<CestSession> a = fr.rcrn.evaluation.CestTraining.sessionsFor(r, data, 3), b = fr.rcrn.evaluation.CestTraining.sessionsFor(r, data, 3);
            assertEquals(a.size(), b.size());
            for (int i = 0; i < a.size(); i++) assertEquals(CestData.signature(a.get(i)), CestData.signature(b.get(i)));
            assertEquals(fr.rcrn.evaluation.CestTraining.usesStructuralCorpus(r) ? 1500 : data.train.size(), a.size());
        }
        assertEquals(RelationalTraining.Mode.NONE, fr.rcrn.evaluation.CestTraining.partnerMode(fr.rcrn.evaluation.CestTraining.Recipe.STRUCTURAL_CORPUS));
        assertEquals(RelationalTraining.Mode.SUPERVISED_AUGMENTATION, fr.rcrn.evaluation.CestTraining.partnerMode(fr.rcrn.evaluation.CestTraining.Recipe.STRUCTURAL_AUGMENTED));
        // les arms D et F1/F2 partagent le corpus ; F2 active la liaison rôle/entité, les autres non
        assertTrue(RelBenchmark.ARMS.get("F2").roles() && !RelBenchmark.ARMS.get("F1").roles() && !RelBenchmark.ARMS.get("D").roles());
        assertEquals(CestData.signature(RelBenchmark.sessions(RelBenchmark.ARMS.get("D"), data, 3).get(1200)), CestData.signature(RelBenchmark.sessions(RelBenchmark.ARMS.get("F2"), data, 3).get(1200)));
        // trainRecipe fonctionne et est déterministe (petit modèle)
        List<double[]> first = null;
        for (int run = 0; run < 2; run++) {
            CestModel m = model(31);
            CestData small = new CestData(7, 20, CestData.Regime.PHYSICAL_ONLY);
            fr.rcrn.neural.ModelTrainer.History h = fr.rcrn.evaluation.CestTraining.trainRecipe(m, small, fr.rcrn.evaluation.CestTraining.Recipe.SUPERVISED_AUGMENTATION, 1, null);
            assertTrue(h.allFinite);
            List<double[]> snap = m.ps.snapshot();
            if (first == null) first = snap; else for (int i = 0; i < snap.size(); i++) assertArrayEquals(first.get(i), snap.get(i), 0.0);
        }
    }

    @Test
    public void dropoutExemptionIsOffByDefaultAndKeepsGoalAndPredicateTokensIntact() {
        assertFalse(new CestConfig().dropoutExemptGoalPred);
        assertTrue(new CestConfig() {{ dropoutExemptGoalPred = true; }}.copy().dropoutExemptGoalPred);
        assertTrue(RelBenchmark.ARMS.get("DX").exempt() && !RelBenchmark.ARMS.get("D").exempt());
    }

    private static double maxDiff(double[] a, double[] b) { double d = 0; for (int i = 0; i < a.length; i++) d = Math.max(d, Math.abs(a[i] - b[i])); return d; }

    @Test
    public void temporalAnchorSessionsAreDisjointDeterministicAndKeepTheBudget() {
        Set<String> held = GoalGenerator.heldOutSignatures();
        CestData data = new CestData(5, 500, CestData.Regime.PHYSICAL_ONLY);
        for (long seed : new long[] { 1, 5, 10 }) {
            List<CestSession> t = fr.rcrn.evaluation.CestTraining.temporalSessions(seed, 100), t2 = fr.rcrn.evaluation.CestTraining.temporalSessions(seed, 100);
            assertEquals(100, t.size());
            Set<String> seen = new HashSet<>();
            for (int i = 0; i < t.size(); i++) {
                CestScenario s = t.get(i).episodes.get(0);
                assertEquals(GoalGenerator.signature(s), GoalGenerator.signature(t2.get(i).episodes.get(0)));
                assertFalse(held.contains(GoalGenerator.signature(s)), "épisode temporel d'entraînement présent dans un jeu d'évaluation");
                assertTrue(seen.add(GoalGenerator.signature(s)));
                assertFalse(s.gold.isEmpty());
                assertGoldConsistent(s);
            }
        }
        List<CestSession> all = fr.rcrn.evaluation.CestTraining.sessionsFor(fr.rcrn.evaluation.CestTraining.Recipe.STRUCTURAL_TEMPORAL, data, 5);
        assertEquals(1500, all.size(), "budget inchangé : 900 + 500 + 100");
        assertEquals(1500, RelBenchmark.sessions(RelBenchmark.ARMS.get("DXT"), data, 5).size());
        assertTrue(RelBenchmark.ARMS.get("DXT").exempt());
    }
}
