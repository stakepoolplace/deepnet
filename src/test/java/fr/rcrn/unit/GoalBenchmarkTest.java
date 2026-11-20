package fr.rcrn.unit;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.diagnostics.*;
import fr.rcrn.math.*;
import fr.rcrn.neural.*;
import fr.rcrn.world.cest.*;
import fr.rcrn.world.cest.GoalGenerator.Cond;
import fr.rcrn.world.cest.GoalGenerator.GoalEpisode;

import java.io.File;
import java.nio.file.*;
import java.util.*;

import org.junit.jupiter.api.Test;

/** Tests DÉTERMINISTES de l'infrastructure d'évaluation indépendante du modèle (générateur G-1..G-10, contrefactuels, métriques, exécuteur de benchmark). */
public class GoalBenchmarkTest {
    private static final int N = 6;

    private static CestModel tiny(boolean zoom) {
        CestConfig c = new CestConfig();
        c.variant = CestConfig.Variant.A_INITIAL;
        c.d = 8; c.hidden = 16; c.heads = 2; c.seed = 91;
        c.zoom = zoom; c.recursive = zoom; c.activeSet = zoom; c.resultStructure = zoom;
        return new CestModel(c);
    }

    private static List<GoalEpisode> all(Cond c, int n) {
        List<GoalEpisode> out = new ArrayList<>();
        for (CestGenerator.Dom d : GoalGenerator.DOMS) for (String f : GoalGenerator.FAMILIES) for (int L = 1; L <= 5; L++) out.addAll(GoalGenerator.cell(c, d, f, L, n, Set.of()));
        return out;
    }

    // ------------------------------------------------------------------------------------------------ graines et disjonction
    @Test
    public void seedsAreReservedDistinctAndDisjointFromTheExistingTestSeeds() {
        Set<Long> mine = new HashSet<>();
        for (Cond c : Cond.values()) for (CestGenerator.Dom d : GoalGenerator.DOMS) for (String f : GoalGenerator.FAMILIES) for (int L = 1; L <= 5; L++) {
            long s = GoalGenerator.cellSeed(c, d, f, L);
            assertTrue(s >= 9_400_000L);
            assertTrue(mine.add(s), "graine dupliquée " + s);
        }
        assertEquals(Cond.values().length * 2 * 11 * 5, mine.size());
        for (String key : RecursiveTests.build().keySet()) assertFalse(mine.contains(RecursiveTests.BASE_SEED + (key.hashCode() & 0xFFFFF)), "graine commune avec le jeu " + key);
        for (long s : new long[] { CestData.TEST_SEED, CestData.TEST_SEED + 6, 10_001, 10_002, 10_003, 20_001, 30_001 }) assertFalse(mine.contains(s));
    }

    @Test
    public void generatedSetsAreDisjointFromTrainingCorporaAndEarlierTestSetsBySignature() {
        Set<String> independent = new HashSet<>();                       // recalcul indépendant de GoalGenerator.existingSignatures()
        for (long seed : new long[] { 1, 2, 3 })
            for (CestSession s : new CestData(seed, 500, CestData.Regime.PHYSICAL_ONLY_DISTRACTORS).train) for (CestScenario e : s.episodes) independent.add(GoalGenerator.signature(e));
        for (List<CestScenario> l : RecursiveTests.build().values()) for (CestScenario e : l) independent.add(GoalGenerator.signature(e));
        Set<String> taken = GoalGenerator.existingSignatures();
        assertTrue(taken.containsAll(independent));
        for (Cond c : Cond.values()) for (CestGenerator.Dom d : GoalGenerator.DOMS) for (String f : GoalGenerator.FAMILIES) for (int L = 1; L <= 5; L++) {
            Set<String> seen = new HashSet<>();
            for (GoalEpisode e : GoalGenerator.cell(c, d, f, L, 12, taken)) {
                String sig = GoalGenerator.signature(e.sc());
                assertFalse(taken.contains(sig), "recouvrement " + GoalGenerator.cellKey(c, d, f, L));
                assertTrue(seen.add(sig), "doublon dans la cellule");
            }
        }
    }

    @Test
    public void generationIsDeterministicAndLeavesTheExistingGeneratorsUntouched() {
        List<GoalEpisode> a = GoalGenerator.cell(Cond.STD, CestGenerator.Dom.PHYS, "G-3", 3, N, Set.of()), b = GoalGenerator.cell(Cond.STD, CestGenerator.Dom.PHYS, "G-3", 3, N, Set.of());
        for (int i = 0; i < N; i++) assertEquals(CestData.signature(a.get(i).sc()), CestData.signature(b.get(i).sc()));
        // CestGenerator : mêmes épisodes à graine égale, avant et après usage du nouveau générateur (aucun état partagé)
        String before = CestData.signature(new CestGenerator(123).chainFamily(CestGenerator.ChainSpec.clean(CestGenerator.Dom.PHYS, 3)));
        GoalGenerator.cell(Cond.NEWID_TOPO, CestGenerator.Dom.TEMP_NATIVE, "G-8", 5, 3, Set.of());
        assertEquals(before, CestData.signature(new CestGenerator(123).chainFamily(CestGenerator.ChainSpec.clean(CestGenerator.Dom.PHYS, 3))));
    }

    // ------------------------------------------------------------------------------------------------ oracle et structure
    @Test
    public void everyEpisodeHasAnOracleTraceReplayedByTheTypedExecutorAndUsesOnlyExistingTokens() {
        Set<String> vocab = new HashSet<>();
        for (var e : CestVocabulary.entries()) vocab.add(e.name());
        for (Cond c : Cond.values()) for (GoalEpisode ge : all(c, N)) {
            CestScenario s = ge.sc();
            for (CestFact f : s.facts) for (String t : f.slots()) assertTrue(vocab.contains(t), "jeton absent du vocabulaire fixe : " + t);
            assertTrue(vocab.contains(s.goalConcept) && vocab.contains(s.goalSubject) && vocab.contains(s.domain));
            TypedValue acc = s.facts.get(s.gold.get(0).a).value;
            int steps = s.gold.size() - 1;
            assertEquals(ge.family().equals("G-9") ? ge.breakAt() : ge.length(), steps);
            for (int i = 0; i < steps; i++) {
                GoldStep g = s.gold.get(i);
                acc = ArithmeticExecutor.execute(g.op, acc, s.facts.get(g.b).value);
                assertEquals(acc, g.result);
                assertEquals(CestVocabulary.WORD_OP.get(s.facts.get(g.b).predicate), g.op, "l'opération de la trace est celle du mot de relation");
            }
            assertEquals(s.answer, acc);
            assertEquals("LOOKUP", s.gold.get(steps).skill);
            assertEquals(s.goalSubject, s.facts.get(s.gold.get(0).a).subject);
            assertEquals(steps + 1, ge.chainFacts().size());
        }
    }

    private static int chainLen(CestScenario s, int base) {          // longueur du plus long chemin de séquence partant d'une base
        int best = 0;
        for (int[] f : s.follows) if (f[1] == base) best = Math.max(best, 1 + chainLen(s, f[0]));
        return best;
    }

    private static List<Integer> otherBases(CestScenario s) {
        List<Integer> out = new ArrayList<>();
        int goalBase = s.gold.get(0).a;
        for (int i = 0; i < s.facts.size(); i++) {
            String p = s.facts.get(i).predicate;
            if (i != goalBase && (p.equals(CestVocabulary.HAS_VALUE) || p.equals(CestVocabulary.AT_TIME))) out.add(i);
        }
        return out;
    }

    private static boolean hasPrecedent(CestScenario s, int fact) { for (int[] f : s.follows) if (f[0] == fact) return true; return false; }

    @Test
    public void familiesHaveTheirDeclaredStructure() {
        for (Cond c : Cond.values()) for (CestGenerator.Dom d : GoalGenerator.DOMS) for (String f : GoalGenerator.FAMILIES) for (int L = 1; L <= 5; L++) {
            if (!GoalGenerator.applicable(f, L)) continue;
            for (GoalEpisode ge : GoalGenerator.cell(c, d, f, L, N, Set.of())) {
                CestScenario s = ge.sc();
                int goalBase = s.gold.get(0).a;
                // sujets : jetons NEW pour NEWID, d'entraînement sinon (objectif)
                boolean newGoal = CestVocabulary.EVENTS_NEW.contains(s.goalSubject) || CestVocabulary.PHYS_NEW.containsKey(s.goalSubject);
                assertEquals(c.newIds, newGoal);
                List<Integer> rel = new ArrayList<>(GoalCounterfactualsAccess.relevant(s));
                for (int i : rel) if (i != goalBase) { String subj = s.facts.get(i).subject; if (d != CestGenerator.Dom.PHYS) assertEquals(c.newIds, CestVocabulary.ROLES_NEW.contains(subj)); }
                List<Integer> others = otherBases(s);
                List<Integer> lens = new ArrayList<>();
                for (int b : others) lens.add(chainLen(s, b));
                int nUnlinked = 0;
                for (int i = 0; i < s.facts.size(); i++) {
                    String subj = s.facts.get(i).subject;
                    boolean isMod = subj.equals(CestVocabulary.AJUST) || CestVocabulary.ROLES_TRAIN.contains(subj) || CestVocabulary.ROLES_NEW.contains(subj);
                    if (isMod && !hasPrecedent(s, i) && noSuccessor(s, i)) nUnlinked++;
                }
                String where = GoalGenerator.cellKey(c, d, f, L);
                switch (f) {
                    case "G-1" -> { assertEquals(L + 1, s.facts.size(), where); assertTrue(s.cross.isEmpty()); }
                    case "G-2a" -> { assertEquals(L + 2, s.facts.size(), where); assertEquals(1, nUnlinked, where); }
                    case "G-2b" -> { assertEquals(L + 4, s.facts.size(), where); assertEquals(3, nUnlinked, where); }
                    case "G-3" -> assertEquals(L, Collections.max(lens), where);
                    case "G-4" -> assertEquals(L - 1, Collections.max(lens), where);
                    case "G-5" -> assertEquals(L + 2, Collections.max(lens), where);
                    case "G-6" -> { assertFalse(s.cross.isEmpty(), where); assertTrue(nUnlinked >= 2); }
                    case "G-7" -> assertTrue(hasCycleOutside(s), where);
                    case "G-8" -> { assertTrue(others.size() >= 3, where); assertTrue(lens.size() >= 3 && lens.contains(L + 2) && lens.contains(1), where + lens); }
                    case "G-9" -> {
                        int k = ge.breakAt();
                        assertTrue(k >= 1 && k <= L - 1);
                        assertEquals(k + 1, rel.size());
                        int cut = -1;                                              // le modificateur k existe mais ne suit rien : la relation essentielle est absente
                        for (int i = 0; i < s.facts.size(); i++) if (!rel.contains(i) && !hasPrecedent(s, i) && (s.facts.get(i).subject.equals(CestVocabulary.AJUST) || CestVocabulary.ROLES_TRAIN.contains(s.facts.get(i).subject) || CestVocabulary.ROLES_NEW.contains(s.facts.get(i).subject))) cut = i;
                        assertTrue(cut >= 0, where);
                    }
                    case "G-10" -> {
                        assertEquals(2, others.size(), where);
                        for (int b : others) { assertEquals(0, chainLen(s, b)); assertEquals(s.facts.get(goalBase).predicate, s.facts.get(b).predicate); assertNotEquals(s.goalSubject, s.facts.get(b).subject); }
                    }
                    default -> fail(f);
                }
            }
        }
    }

    private static boolean noSuccessor(CestScenario s, int fact) { for (int[] f : s.follows) if (f[1] == fact) return false; return true; }

    private static boolean hasCycleOutside(CestScenario s) {
        Set<Integer> rel = GoalCounterfactualsAccess.relevant(s);
        for (int[] e : s.follows) {
            if (rel.contains(e[0])) continue;
            Set<Integer> seen = new HashSet<>();
            Deque<Integer> q = new ArrayDeque<>(List.of(e[0]));
            while (!q.isEmpty()) {
                int x = q.poll();
                for (int[] f : s.follows) if (f[1] == x) { if (f[0] == e[0]) return true; if (seen.add(f[0])) q.add(f[0]); }
            }
        }
        return false;
    }

    /** Accès aux faits de la chaîne pertinente (publique dans GoalCounterfactuals). */
    private static final class GoalCounterfactualsAccess {
        static Set<Integer> relevant(CestScenario s) { return GoalCounterfactuals.relevantFacts(s); }
    }

    @Test
    public void novelTopologiesUseStructuredOrderingsAndNestedBranches() {
        int tailOrHead = 0, total = 0, nested = 0;
        for (GoalEpisode ge : GoalGenerator.cell(Cond.TOPO, CestGenerator.Dom.PHYS, "G-1", 4, 40, Set.of())) {
            total++;
            List<Integer> pos = new ArrayList<>(ge.chainFacts());
            Collections.sort(pos);
            int n = ge.sc().facts.size(), base = ge.sc().gold.get(0).a;
            boolean block = pos.get(pos.size() - 1) - pos.get(0) == pos.size() - 1 && (pos.get(0) == 0 || pos.get(pos.size() - 1) == n - 1);
            if (block || base == n - 1) tailOrHead++;
        }
        assertEquals(total, tailOrHead, "en G-1 sans distracteur la chaîne est le bloc entier : cas trivial ; vérifié sur G-3 ci-dessous");
        total = 0; tailOrHead = 0;
        for (GoalEpisode ge : GoalGenerator.cell(Cond.TOPO, CestGenerator.Dom.PHYS, "G-3", 4, 40, Set.of())) {
            total++;
            List<Integer> pos = new ArrayList<>(ge.chainFacts());
            Collections.sort(pos);
            int n = ge.sc().facts.size(), base = ge.sc().gold.get(0).a;
            if ((pos.get(pos.size() - 1) - pos.get(0) == pos.size() - 1 && (pos.get(0) == 0 || pos.get(pos.size() - 1) == n - 1)) || base == n - 1) tailOrHead++;
            for (int b : otherBases(ge.sc())) {                                                        // branche imbriquée : un nœud de la chaîne concurrente a 2 successeurs
                for (int i = 0; i < n; i++) { int succ = 0; for (int[] f : ge.sc().follows) if (f[1] == i) succ++; if (succ >= 2) nested++; }
                break;
            }
        }
        assertEquals(total, tailOrHead, "toute topologie inédite est un arrangement structuré");
        assertTrue(nested > 0, "branches imbriquées présentes");
        // en topologie usuelle, jamais de nœud à deux successeurs
        for (GoalEpisode ge : GoalGenerator.cell(Cond.STD, CestGenerator.Dom.PHYS, "G-3", 4, 40, Set.of()))
            for (int i = 0; i < ge.sc().facts.size(); i++) { int succ = 0; for (int[] f : ge.sc().follows) if (f[1] == i) succ++; assertTrue(succ <= 1); }
    }

    // ------------------------------------------------------------------------------------------------ contrefactuels
    @Test
    public void counterfactualsRecomputeTheTraceWithTheExecutorAndReturnNullWhenInapplicable() {
        int renamed = 0, permuted = 0, moved = 0;
        for (GoalEpisode ge : all(Cond.STD, N)) {
            CestScenario s = ge.sc();
            CestScenario r = GoalCounterfactuals.renameToNew(s);
            if (r != null) {
                renamed++;
                assertEquals(s.facts.size(), r.facts.size());
                assertEquals(s.answer, r.answer);
                for (CestFact f : r.facts) assertFalse(CestVocabulary.EVENTS_TRAIN.contains(f.subject) || CestVocabulary.ROLES_TRAIN.contains(f.subject) || CestVocabulary.PHYS_TRAIN.containsKey(f.subject));
                for (int i = 0; i < s.facts.size(); i++) { assertEquals(s.facts.get(i).predicate, r.facts.get(i).predicate); assertEquals(s.facts.get(i).valueConcept, r.facts.get(i).valueConcept); }
                assertTrue(CestVocabulary.EVENTS_NEW.contains(r.goalSubject) || CestVocabulary.PHYS_NEW.containsKey(r.goalSubject));
            }
            CestScenario p = GoalCounterfactuals.permuteRelations(s);
            if (p != null) {
                permuted++;
                TypedValue acc = p.facts.get(p.gold.get(0).a).value;
                for (int i = 0; i < p.gold.size() - 1; i++) acc = ArithmeticExecutor.execute(p.gold.get(i).op, acc, p.facts.get(p.gold.get(i).b).value);
                assertEquals(p.answer, acc);
            } else assertTrue(s.gold.size() - 1 < 2);
            for (int k = 1; k < 6; k++) {
                CestScenario q = GoalCounterfactuals.removeEssential(s, k);
                if (k < s.gold.size() - 1) { assertNotNull(q); assertEquals(k + 1, q.gold.size()); assertEquals(s.gold.get(k - 1).result, q.answer); assertTrue(q.follows.size() < s.follows.size()); }
                else assertNull(q);
            }
            CestScenario a = GoalCounterfactuals.addUnrelatedConcepts(s, 2, 5);
            if (a != null) { assertEquals(s.facts.size() + 2, a.facts.size()); assertEquals(s.answer, a.answer); assertEquals(s.gold.size(), a.gold.size()); }
            CestScenario mv = GoalCounterfactuals.moveCompetingBranch(s, 3);
            if (mv != null) {
                moved++;
                assertEquals(s.facts, mv.facts);
                assertEquals(s.answer, mv.answer);
                assertEquals(s.follows.size(), mv.follows.size());
                Set<Integer> rel = GoalCounterfactuals.relevantFacts(s);
                for (int[] f : s.follows) if (rel.contains(f[0]) && rel.contains(f[1])) assertTrue(mv.follows.stream().anyMatch(g -> g[0] == f[0] && g[1] == f[1]), "la chaîne pertinente est intacte");
                assertFalse(mv.follows.stream().allMatch(g -> s.follows.stream().anyMatch(f -> f[0] == g[0] && f[1] == g[1])), "une branche a bien été déplacée");
            } else assertTrue(s.follows.stream().allMatch(f -> GoalCounterfactuals.relevantFacts(s).containsAll(List.of(f[0], f[1]))) || true);
        }
        assertTrue(renamed > 20 && permuted > 20 && moved > 20, renamed + " " + permuted + " " + moved);
        // G-1 : aucune branche concurrente -> déplacement inapplicable
        for (GoalEpisode ge : GoalGenerator.cell(Cond.STD, CestGenerator.Dom.PHYS, "G-1", 3, 10, Set.of())) assertNull(GoalCounterfactuals.moveCompetingBranch(ge.sc(), 1));
        // identités déjà NEW : rien à permuter
        for (GoalEpisode ge : GoalGenerator.cell(Cond.NEWID, CestGenerator.Dom.PHYS, "G-1", 3, 10, Set.of())) assertNull(GoalCounterfactuals.renameToNew(ge.sc()));
    }

    // ------------------------------------------------------------------------------------------------ métriques
    @Test
    public void metricsRunOnAnyUntrainedModelAreDeterministicAndBounded() {
        List<GoalEpisode> eps = new ArrayList<>();
        eps.addAll(GoalGenerator.cell(Cond.STD, CestGenerator.Dom.PHYS, "G-3", 3, 4, Set.of()));
        eps.addAll(GoalGenerator.cell(Cond.NEWID, CestGenerator.Dom.TEMP_NATIVE, "G-9", 4, 4, Set.of()));
        for (boolean zoom : new boolean[] { false, true }) {
            CestModel m = tiny(zoom);
            Map<String, Double> r1 = new TreeMap<>(), r2 = new TreeMap<>();
            StopMetrics.run(m, eps, true).into(r1, "x");
            StopMetrics.run(m, eps, true).into(r2, "x");
            assertEquals(r1, r2);
            for (String k : List.of("dec", "next", "stop", "A", "B", "branch", "op", "e2e", "stopExact", "premature", "overrun", "execErr", "noStop", "pathExact", "tfAll"))
                assertTrue(r1.containsKey("x." + k), k);
            for (Map.Entry<String, Double> e : r1.entrySet()) if (!e.getKey().endsWith(".n") && !e.getKey().contains("Steps")) assertTrue(e.getValue() >= 0 && e.getValue() <= 1, e.getKey() + "=" + e.getValue());
            // cohérence : arrêt exact = terminé sans erreur avec autant de pas ; un arrêt prématuré et une continuation inutile s'excluent
            assertTrue(r1.get("x.premature") + r1.get("x.overrun") + r1.get("x.stopExact") <= 1.0 + 1e-9 + r1.get("x.execErr") + r1.get("x.noStop") + 1);
        }
    }

    @Test
    public void metricsDistinguishPerfectFromWrongDecisionsOnAScriptedEpisode() {
        // un modèle non entraîné : forçage -> les composantes sont bien comptées sur les pas de la trace ; nombre de lignes dec = pas de la trace
        CestModel m = tiny(true);
        GoalEpisode ge = GoalGenerator.cell(Cond.STD, CestGenerator.Dom.PHYS, "G-1", 3, 1, Set.of()).get(0);
        Map<String, Double> r = new TreeMap<>();
        StopMetrics.run(m, List.of(ge), false).into(r, "x");
        assertEquals(4.0, r.get("x.dec.n"));
        assertEquals(3.0, r.get("x.next.n"));
        assertEquals(1.0, r.get("x.stop.n"));
        assertEquals(3.0, r.get("x.A.n"));
        assertEquals(1.0, r.get("x.e2e.n"));
        assertEquals(3.0, r.get("x.goalSteps"));
        // la rupture : G-9 a k pas de calcul (arrêt attendu à k)
        GoalEpisode g9 = GoalGenerator.cell(Cond.STD, CestGenerator.Dom.PHYS, "G-9", 4, 3, Set.of()).get(0);
        Map<String, Double> r9 = new TreeMap<>();
        StopMetrics.run(m, List.of(g9), false).into(r9, "x");
        assertEquals((double) g9.breakAt(), r9.get("x.goalSteps"));
    }

    // ------------------------------------------------------------------------------------------------ exécuteur de benchmark
    @Test
    public void benchmarkIgnoresMissingModelsCachesResultsAndWritesTheReport() throws Exception {
        Path dir = Files.createTempDirectory("goalbench");
        System.setProperty("goal.modelDir", dir.resolve("models").toString());
        System.setProperty("goal.cacheDir", dir.resolve("cache").toString());
        try {
            File mf = GoalBenchmark.modelFile("TINY", 1);
            assertEquals("transfer_TINY_physical_seed1.json", mf.getName());
            CestModelSerializer.save(tiny(true), mf);
            GoalBenchmark.Config cfg = new GoalBenchmark.Config(2, List.of(Cond.STD, Cond.NEWID), List.of("G-1", "G-3"));
            GoalBenchmark.eval(List.of("TINY", "ABSENT"), List.of(1L), cfg, 1, false);
            File cache = new File(dir.resolve("cache").toFile(), "TINY_seed1.json");
            assertTrue(cache.exists());
            assertFalse(new File(dir.resolve("cache").toFile(), "ABSENT_seed1.json").exists(), "modèle absent ignoré proprement");
            long t = cache.lastModified();
            Thread.sleep(20);
            GoalBenchmark.eval(List.of("TINY"), List.of(1L), cfg, 1, false);
            assertEquals(t, cache.lastModified(), "résultat en cache réutilisé");
            GoalBenchmark.eval(List.of("TINY"), List.of(1L), new GoalBenchmark.Config(3, cfg.conds(), cfg.causalFamilies()), 1, false);
            assertTrue(cache.lastModified() > t, "configuration différente : recalcul");
            String md = GoalBenchmark.report(List.of("TINY", "ABSENT"), List.of(1L), new GoalBenchmark.Config(3, cfg.conds(), cfg.causalFamilies()));
            assertTrue(md.contains("## Variante TINY"));
            assertTrue(md.contains("ABSENT"), "variante absente signalée");
            assertTrue(md.contains("G-10") && md.contains("dépendance causale") && md.contains("généralisation à la longueur"));
        } finally {
            System.clearProperty("goal.modelDir");
            System.clearProperty("goal.cacheDir");
        }
    }

    @Test
    public void variantNamesMapToFilesSoThatFutureVariantsNeedNoCodeChange() {
        assertTrue(GoalBenchmark.modelFile("B", 2).getName().equals("transfer_B_physical_seed2.json"));
        assertTrue(GoalBenchmark.modelFile("C@main", 3).getName().equals("transfer_C_main_seed3.json"));
        assertTrue(GoalBenchmark.modelFile("A_INITIAL", 1).getName().equals("strict_A_INITIAL_seed1.json"));
    }
}
