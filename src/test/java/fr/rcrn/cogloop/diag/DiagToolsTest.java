package fr.rcrn.cogloop.diag;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.cogloop.ctrl.*;
import fr.rcrn.cogloop.env.*;
import fr.rcrn.cogloop.env.agent.GreedyAgent;
import fr.rcrn.cogloop.env.agent.Needs;
import java.util.*;
import org.junit.jupiter.api.Test;

public class DiagToolsTest {
    @Test void aucSurCasFabrique() {
        // 3 positifs (0.9, 0.8, 0.4), 3 negatifs (0.7, 0.3, 0.2) : 0.9 bat 3, 0.8 bat 3, 0.4 bat 2 => 8 paires sur 9
        double[] s = {0.9, 0.8, 0.4, 0.7, 0.3, 0.2}; boolean[] y = {true, true, true, false, false, false};
        assertEquals(8.0 / 9.0, DiagStats.auc(s, y), 1e-12);
        // ex aequo : un positif et un negatif de meme score comptent 1/2
        assertEquals(0.5, DiagStats.auc(new double[]{1, 1}, new boolean[]{true, false}), 1e-12);
        assertEquals(1.0, DiagStats.auc(new double[]{3, 2, 1, 0}, new boolean[]{true, true, false, false}), 1e-12);
        assertTrue(Double.isNaN(DiagStats.auc(new double[]{1, 2}, new boolean[]{true, true})));
    }

    @Test void calibrationBrierEceEtPrecisionRappel() {
        // probabilite 0.9 pour 10 cas dont 9 positifs : parfaitement calibre ; probabilite 0.1 pour 10 cas dont 5 positifs : ECE = 0.4 * 1/2
        double[] p = new double[20]; boolean[] y = new boolean[20];
        for (int i = 0; i < 10; i++) { p[i] = 0.9; y[i] = i < 9; }
        for (int i = 10; i < 20; i++) { p[i] = 0.1; y[i] = i < 15; }
        assertEquals(0.5 * 0.0 + 0.5 * 0.4, DiagStats.ece(p, y), 1e-12);
        double brier = (9 * 0.01 + 1 * 0.81 + 5 * 0.81 + 5 * 0.01) / 20.0;
        assertEquals(brier, DiagStats.brier(p, y), 1e-12);
        double[] pr = DiagStats.precisionRecall(p, y, 0.5);      // predits positifs : les 10 premiers (9 vrais) ; positifs reels : 14
        assertEquals(0.9, pr[0], 1e-12); assertEquals(9.0 / 14.0, pr[1], 1e-12);
    }

    static CtrlNet small(Arm arm, long seed, int rounds) { return new CtrlNet(arm, seed, 8, 8, rounds, 2); }

    @Test void diagNetFidelEtPolitiqueEgaleCtrlAgent() {
        for (Arm arm : new Arm[]{Arm.FULL, Arm.NO_GATE}) {
            CtrlNet c = small(arm, 5, 3);
            DiagNet d = DiagNet.fromCtrl(c);
            for (Instance in : DiagTestSupport.sample(4, 5, 8, 99, 30)) {
                EpisodeResult r1 = Episode.run(in.scenario, in.id, Blind.wrap(new CtrlAgent(c, "c")), 1L, Renderer.Paraphrases.TRAIN, 7001L);
                EpisodeResult r2 = Episode.run(in.scenario, in.id, new PolicyAgent(d, "p", null), 1L, Renderer.Paraphrases.TRAIN, 7001L);
                assertEquals(r1.log().size(), r2.log().size(), in.id);
                for (int i = 0; i < r1.log().size(); i++) assertEquals(r1.log().get(i).action(), r2.log().get(i).action(), in.id + " pas " + i);
            }
        }
    }

    @Test void logitsIdentiquesCtrlNetEtDiagNet() {
        CtrlNet c = small(Arm.FULL, 7, 4); DiagNet d = DiagNet.fromCtrl(c);
        Instance in = DiagTestSupport.sample(1, 6, 8, 5, 30).get(0);
        StepBuilder sb = new StepBuilder(in.statement(), true);
        ExecState s = ExecState.initial(in.scenario); List<Event> ev = s.beginTick();
        Step st = sb.build(Blind.of(new Observation(0, true, ev, s.view(), s::legalActions, Renderer.Paraphrases.TRAIN, 1L)));
        CtrlNet.Out o1 = c.forward(st, null); DiagNet.Out o2 = d.forward(st, null);
        assertArrayEquals(o1.logits.v, o2.logits.v, 1e-12);
        assertArrayEquals(o1.hypo.v, o2.hypo.v, 1e-12);
    }

    @Test void variantesSortiesBienFormees() {
        Instance in = DiagTestSupport.sample(1, 6, 8, 5, 30).get(0);
        StepBuilder sb = new StepBuilder(in.statement(), true);
        ExecState s = ExecState.initial(in.scenario); List<Event> ev = s.beginTick();
        Step st = sb.build(Blind.of(new Observation(0, true, ev, s.view(), s::legalActions, Renderer.Paraphrases.TRAIN, 1L)));
        for (DiagNet.Variant v : DiagNet.Variant.values()) {
            DiagNet d = new DiagNet(Arm.FULL, 3, 8, 8, 3, 2, v);
            DiagNet.Out o = d.forward(st, null);
            assertEquals(st.logits(), o.logits.v.length);
            for (double x : o.logits.v) assertFalse(Double.isNaN(x), v.name());
            if (v.hier) {   // sortie hierarchique : softmax = P(op) * P(.|op) -> somme 1 sur les actions valides
                double mx = Double.NEGATIVE_INFINITY; for (int j = 0; j < o.logits.v.length; j++) if (st.valid[j]) mx = Math.max(mx, o.logits.v[j]);
                double z = 0; for (int j = 0; j < o.logits.v.length; j++) if (st.valid[j]) z += Math.exp(o.logits.v[j] - mx);
                double sumRaw = 0; for (int j = 0; j < o.logits.v.length; j++) if (st.valid[j]) sumRaw += Math.exp(o.logits.v[j]);
                assertEquals(1.0, sumRaw, 1e-6, "les logits hierarchiques sont deja des log-probabilites normalisees");
            }
            // NO_MEM : pas de recurrence => meme sortie au 1er pas et au 2e pas pour un meme Step
            if (v.noMem) { DiagNet.Out o2 = d.forward(st, o.next); assertArrayEquals(o.logits.v, o2.logits.v, 1e-12); }
        }
        // reinjection : parametres supplementaires APRES ceux de CtrlNet
        assertTrue(new DiagNet(Arm.FULL, 3, 8, 8, 3, 2, DiagNet.Variant.REINJECT).ps.all().size() > new DiagNet(Arm.FULL, 3, 8, 8, 3, 2, DiagNet.Variant.FAITHFUL).ps.all().size());
    }

    @Test void distracteursLaissentLeProblemeUtileInchange() {
        for (Instance in : DiagTestSupport.sample(6, 4, 6, 77, 12)) {
            for (int k : new int[]{4, 16}) {
                Scenario sc = Distract.add(in.scenario, k);
                assertEquals(in.statement().tasks().size() + k, sc.statement.tasks().size());
                ExactSolver.Result r = ExactSolver.solveHindsight(sc, 3_000_000);
                assertTrue(r.found && r.proven);
                assertEquals(in.optimum, r.finish, in.id + " k=" + k + " : meme optimum");
                Set<String> n0 = Needs.needed(in.statement(), ExecState.initial(in.scenario).view());
                ExecState s = ExecState.initial(sc); s.beginTick();
                assertEquals(n0, Needs.needed(sc.statement, s.view()), "meme fermeture de l'objectif");
                // le glouton (qui ne regarde que la fermeture) reussit a l'identique
                boolean g0 = Episode.run(in.scenario, in.id, new GreedyAgent(), 1L, Renderer.Paraphrases.TRAIN, 7001L).success();
                boolean gk = Episode.run(sc, in.id, new GreedyAgent(), 1L, Renderer.Paraphrases.TRAIN, 7001L).success();
                assertEquals(g0, gk);
            }
        }
    }

    // ---- classification des causes de perte (D4) sur un cas fabriqué ----
    static Statement st4() {
        // a (2, r1) -> b (2, r1) -> goal ; u inutile (stock s, r1) ; q inutile sans stock (r1) ; mode lent/rapide pour c
        List<TaskSpec> t = List.of(
            new TaskSpec("a", List.of(), List.of(new Mode(2, new int[]{1})), new int[]{0}, new int[]{0}),
            new TaskSpec("b", List.of("a"), List.of(new Mode(2, new int[]{1})), new int[]{0}, new int[]{0}),
            new TaskSpec("u", List.of(), List.of(new Mode(1, new int[]{0})), new int[]{1}, new int[]{0}),
            new TaskSpec("q", List.of(), List.of(new Mode(1, new int[]{1})), new int[]{0}, new int[]{0}),
            new TaskSpec("c", List.of(), List.of(new Mode(3, new int[]{1}), new Mode(1, new int[]{1})), new int[]{0}, new int[]{0}));
        return new Statement(List.of(new ResourceSpec("r", 1)), List.of(new StockSpec("s", 1)), t, List.of("b", "c"), 20);
    }

    @Test void classificationDesCausesDePerte() {
        Statement st = st4(); Scenario sc = new Scenario(st, List.of());
        ExecState s = ExecState.initial(sc); s.beginTick();
        Set<String> need = Needs.needed(st, s.view());
        assertEquals(Set.of("a", "b", "c"), need);
        assertEquals(FirstLoss.Cause.STOCK_GASPILLE, FirstLoss.classify(st, s, Action.start("u", 0), need, true));
        assertEquals(FirstLoss.Cause.RESSOURCE_BLOQUEE, FirstLoss.classify(st, s, Action.start("q", 0), need, true));
        assertEquals(FirstLoss.Cause.MODE_LENT, FirstLoss.classify(st, s, Action.start("c", 0), need, true));
        assertEquals(FirstLoss.Cause.MAUVAISE_PRIORITE, FirstLoss.classify(st, s, Action.start("a", 0), need, true));
        assertEquals(FirstLoss.Cause.ATTENTE_INDUE, FirstLoss.classify(st, s, Action.WAIT, need, true));
        assertEquals(FirstLoss.Cause.ILLEGAL, FirstLoss.classify(st, s, Action.start("b", 0), need, false));
        ExecState r = s.copy(); r.apply(Action.start("a", 0));
        assertEquals(FirstLoss.Cause.ABORT_DESTRUCTEUR, FirstLoss.classify(st, r, Action.abort("a"), need, true));
    }
}
