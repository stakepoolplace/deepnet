package fr.rcrn.cogloop.memory;

import fr.rcrn.cogloop.env.*;
import fr.rcrn.cogloop.memory.bench.*;
import org.junit.jupiter.api.Test;

import java.util.*;

import static org.junit.jupiter.api.Assertions.*;

class EnvAdapterTest {
    private static List<Instance> instances(int n) {
        return Datasets.train(n, Data.SLACK, new HashSet<>());
    }

    @Test void featuresArePureFiniteAndIndependentOfTheScenarioFuture() {
        for (Instance in : instances(6)) {
            ExecState a = ExecState.initial(in.scenario), b = ExecState.initial(in.scenario.withoutFuture());
            a.beginTick(); b.beginTick();
            // meme etat initial ; l'adaptateur ne recoit jamais le scenario : seules (enonce, vue, action)
            for (Action act : a.legalActions()) {
                Features.Vec x = Features.of(in.statement(), a.view(), act, false), y = Features.of(in.statement(), a.view(), act, false), z = Features.of(in.statement(), b.view(), act, false);
                assertArrayEquals(x.sit(), y.sit(), 0); assertArrayEquals(x.dec(), z.dec(), 0); assertArrayEquals(x.goal(), z.goal(), 0);
                for (double v : concat(x)) { assertTrue(Double.isFinite(v)); assertTrue(v >= -1.0001 && v <= 1.0001, "trait hors [-1,1] : " + v); }
                assertEquals(Features.SIT, x.sit().length); assertEquals(Features.GOAL, x.goal().length); assertEquals(Features.decDim(false), x.dec().length);
            }
        }
    }

    private static double[] concat(Features.Vec f) { double[] v = new double[f.sit().length + f.goal().length + f.dec().length]; int o = 0; for (double d : f.sit()) v[o++] = d; for (double d : f.goal()) v[o++] = d; for (double d : f.dec()) v[o++] = d; return v; }

    @Test void poolIsDeterministicAndLabelsAreInRange() {
        List<Instance> inst = instances(4);
        for (String src : new String[] { Pool.SEARCH, Pool.GREEDY, Pool.RANDOM }) {
            List<Decision> a = Pool.build(inst, src, 3, false), b = Pool.build(inst, src, 3, false);
            assertFalse(a.isEmpty(), src);
            assertEquals(a.size(), b.size());
            for (int i = 0; i < a.size(); i++) {
                assertEquals(a.get(i).regret(), b.get(i).regret());
                assertArrayEquals(a.get(i).dec(), b.get(i).dec(), 0);
                assertTrue(a.get(i).regret() >= 0 && a.get(i).regret() <= Labeler.R);
                assertEquals(src, a.get(i).source());
            }
        }
    }

    @Test void searchAgentMakesFewerErrorsThanRandomValid() {
        List<Instance> inst = instances(12);
        double[] rate = new double[2]; String[] srcs = { Pool.SEARCH, Pool.RANDOM };
        for (int s = 0; s < 2; s++) { List<Decision> l = Pool.build(inst, srcs[s], 1, false); int e = 0; for (Decision d : l) if (d.regret() > 0) e++; rate[s] = e / (double) l.size(); }
        assertTrue(rate[0] < rate[1], "SEARCH " + rate[0] + " vs RANDOM " + rate[1]);
    }

    @Test void labelOfAnOptimalActionIsZeroRegret() {
        Instance in = instances(1).get(0);
        ExecState st = ExecState.initial(in.scenario); st.beginTick();
        ExactSolver.Result r = ExactSolver.solveOnline(st, Labeler.BUDGET);
        assertTrue(r.found && !r.truncated);
        Integer best = Labeler.bestBefore(st);
        ExactSolver.Timed first = r.plan.get(0);
        if (first.time() == st.t && first.action().type() == ActionType.START) assertEquals(0, Labeler.regret(st, best, first.action()));
        assertEquals(-1, Labeler.regret(st, best, Action.abort("inexistant")), "action rejetee : non etiquetable");
    }

    @Test void datasetsAreDisjointBySignature() throws Exception {
        Data d = Data.build(20, 10, 6, 2, false, 2);
        for (long s : d.valSigs) assertFalse(d.trainSigs.contains(s));
        for (long s : d.testSigs) { assertFalse(d.trainSigs.contains(s)); assertFalse(d.valSigs.contains(s)); }
        assertTrue(d.poolA.total() > 100);
        assertTrue(d.valA.size() > 0 && d.testSize.size() > 0);
    }
}
