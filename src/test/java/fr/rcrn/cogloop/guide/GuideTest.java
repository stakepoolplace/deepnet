package fr.rcrn.cogloop.guide;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.cogloop.ctrl.Arm;
import fr.rcrn.cogloop.ctrl.CtrlNet;
import fr.rcrn.cogloop.env.*;
import fr.rcrn.cogloop.env.agent.SearchAgent;
import java.util.*;
import org.junit.jupiter.api.Test;

public class GuideTest {
    static List<Instance> sample(int n, int lo, int hi, long seed) {
        Generator.Spec sp = new Generator.Spec(Split.VALIDATION).sizes(lo, hi).slack(0.3).families(Family.CHAIN_FORK, Family.DIAMOND, Family.LAYERED, Family.INTREE);
        List<Instance> l = new ArrayList<>(); Set<Long> seen = new HashSet<>();
        for (int i = 0; l.size() < n && i < 300; i++) { Instance in = Generator.generate(sp, seed, i, seen); seen.add(in.signature); l.add(in); }
        return l;
    }
    static CtrlNet small(long seed) { return new CtrlNet(Arm.FULL, seed, 8, 8, 3, 2); }
    static ExecState start(Instance in) { ExecState s = ExecState.initial(in.scenario); s.beginTick(); return s; }

    @Test void solveurGuideParDefautEgalSolveurOriginal() {
        for (Instance in : sample(6, 5, 10, 11)) {
            ExecState s = start(in);
            for (long b : new long[]{40, 84, 500, 20_000}) {
                ExactSolver.Result a = ExactSolver.solveOnline(s, b), g = GuidedSolver.solveOnline(s, b, null, false), g2 = GuidedSolver.solveOnline(s, b, GuidedSolver.DEFAULT, false);
                for (ExactSolver.Result x : List.of(g, g2)) {
                    assertEquals(a.found, x.found, in.id + " b" + b); assertEquals(a.finish, x.finish, in.id + " b" + b);
                    assertEquals(a.plan, x.plan, in.id + " b" + b); assertEquals(a.evaluations, x.evaluations, in.id + " b" + b); assertEquals(a.truncated, x.truncated);
                }
            }
        }
    }

    @Test void agentGuideParDefautEgalSearchAgent() {
        for (Instance in : sample(6, 8, 14, 12)) for (long b : new long[]{100, 300}) {
            EpisodeResult r1 = Episode.run(in.scenario, in.id, new SearchAgent(b), 1L, Renderer.Paraphrases.TRAIN, 7001L);
            EpisodeResult r2 = Episode.run(in.scenario, in.id, new GuidedSearchAgent(b, Rankers.defaultOrder(), false, false), 1L, Renderer.Paraphrases.TRAIN, 7001L);
            assertEquals(r1.log().size(), r2.log().size(), in.id); assertEquals(r1.evaluations(), r2.evaluations()); assertEquals(r1.success(), r2.success());
            for (int i = 0; i < r1.log().size(); i++) assertEquals(r1.log().get(i).action(), r2.log().get(i).action(), in.id + " pas " + i);
        }
    }

    static int[] perm(int n, long seed) { List<Integer> l = new ArrayList<>(); for (int i = 0; i < n; i++) l.add(i); Collections.shuffle(l, new Random(seed)); return l.stream().mapToInt(Integer::intValue).toArray(); }

    @Test void budgetRespecteEtPlansVerifies() {
        for (Instance in : sample(6, 8, 16, 13)) {
            ExecState s = start(in); int n = in.statement().tasks().size();
            for (long b : new long[]{40, 84, 200}) for (long sd = 1; sd <= 3; sd++) {
                GuidedSolver.Ranking rk = new GuidedSolver.Ranking(perm(n, sd), null, null);
                ExactSolver.Result r = GuidedSolver.solveOnline(s, b, rk, true);
                assertTrue(r.evaluations <= b, "evaluations " + r.evaluations + " > " + b);
                if (r.found) {      // le plan retourne ne contient que des actions ACCEPTEES par l'executeur et atteint le but a la date annoncee
                    ExecState c = s.planningCopy(null);
                    for (ExactSolver.Timed x : r.plan) {
                        while (c.t < x.time() && c.outcome() == ExecState.Outcome.ONGOING) assertTrue(c.waitTick().valid());
                        ExecState.StepResult sr = c.apply(x.action());
                        assertTrue(sr.valid(), "action illegale dans le plan : " + x.action() + " " + sr.reason());
                    }
                    while (c.outcome() == ExecState.Outcome.ONGOING) assertTrue(c.waitTick().valid());
                    assertEquals(ExecState.Outcome.SUCCESS, c.outcome()); assertEquals(r.finish, c.finishTime());
                }
            }
        }
    }

    @Test void agentPlafonneA84EtDeterministe() {
        CtrlNet net = small(3);
        for (Instance in : sample(5, 8, 16, 14)) {
            List<Ranker> rs = List.of(Rankers.defaultOrder(), Rankers.greedyPriority(), Rankers.random(), new Rankers.NetRanker(net, "NET", 0), new Rankers.NetRanker(net, "NETP", 3));
            for (Ranker r : rs) {
                EpisodeResult a = Episode.run(in.scenario, in.id, new GuidedSearchAgent(84, r, true, false), 1L, Renderer.Paraphrases.TRAIN, 7001L);
                EpisodeResult b = Episode.run(in.scenario, in.id, new GuidedSearchAgent(84, r, true, false), 1L, Renderer.Paraphrases.TRAIN, 7001L);
                assertTrue(a.evaluations() <= 84, r.name() + " " + a.evaluations());
                assertEquals(a.log().size(), b.log().size(), r.name());
                for (int i = 0; i < a.log().size(); i++) assertEquals(a.log().get(i).action(), b.log().get(i).action(), r.name());
                assertEquals(a.success(), b.success());
            }
        }
    }

    /** Non-fuite : le reseau ne recoit qu'une observation aveugle (state() nul, legalActions() interdit) ; verifie par une espionne qui delegue. */
    @Test void leReseauNeRecoitAucuneInformationDuSolveurNiDeLegalActions() {
        CtrlNet net = small(4);
        for (Instance in : sample(3, 8, 12, 15)) {
            final int[] calls = {0};
            Rankers.NetRanker inner = new Rankers.NetRanker(net, "NET", 0);
            Ranker spy = new Ranker() {
                @Override public String name() { return "SPY"; }
                @Override public boolean isNet() { return true; }
                @Override public void begin(Statement st, long seed) { inner.begin(st, seed); }
                @Override public void observe(Observation blind) {
                    calls[0]++;
                    assertNull(blind.state(), "le reseau ne doit pas recevoir l'etat exact");
                    assertThrows(IllegalStateException.class, blind::legalActions, "legalActions() interdit au reseau");
                    inner.observe(blind);
                }
                @Override public GuidedSolver.Ranking rank() { return inner.rank(); }
                @Override public void executed(Action a) { inner.executed(a); }
                @Override public double logit(Action a) { return inner.logit(a); }
            };
            Episode.run(in.scenario, in.id, new GuidedSearchAgent(84, spy, true, true), 1L, Renderer.Paraphrases.TRAIN, 7001L);
            assertTrue(calls[0] > 0);
        }
    }

    @Test void classementsDuReseauSontDesPermutationsValides() {
        CtrlNet net = small(5);
        for (Instance in : sample(3, 8, 12, 16)) {
            Rankers.NetRanker r = new Rankers.NetRanker(net, "NET", 3);
            final GuidedSolver.Ranking[] got = {null};
            Ranker grab = new Ranker() {
                @Override public String name() { return "G"; } @Override public boolean isNet() { return true; }
                @Override public void begin(Statement st, long seed) { r.begin(st, seed); }
                @Override public void observe(Observation b) { r.observe(b); }
                @Override public GuidedSolver.Ranking rank() { GuidedSolver.Ranking k = r.rank(); if (got[0] == null) got[0] = k; return k; }
                @Override public void executed(Action a) { r.executed(a); }
            };
            Episode.run(in.scenario, in.id, new GuidedSearchAgent(84, grab, true, false), 1L, Renderer.Paraphrases.TRAIN, 7001L);
            int n = in.statement().tasks().size();
            assertNotNull(got[0]);
            assertArrayEquals(java.util.stream.IntStream.range(0, n).toArray(), java.util.Arrays.stream(got[0].taskOrder()).sorted().toArray());
            int allowed = 0; for (boolean b : got[0].rootAllowed()) if (b) allowed++;
            assertEquals(Math.min(3, n), allowed);
        }
    }

    @Test void sansPlafondLeSolveurOriginalPeutDepasserLeBudgetAvecPlafondJamais() {
        // documente la difference : le plafond dur ne depasse jamais ; l'original peut depasser de quelques evaluations
        long maxOrig = 0, maxCap = 0;
        for (Instance in : sample(8, 12, 18, 17)) {
            ExecState s = start(in);
            maxOrig = Math.max(maxOrig, ExactSolver.solveOnline(s, 42).evaluations);
            maxCap = Math.max(maxCap, GuidedSolver.solveOnline(s, 42, null, true).evaluations);
        }
        assertTrue(maxCap <= 42); assertTrue(maxOrig >= maxCap);
    }
}
