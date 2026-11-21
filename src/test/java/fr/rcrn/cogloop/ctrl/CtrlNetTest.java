package fr.rcrn.cogloop.ctrl;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.cogloop.env.*;
import fr.rcrn.neural.ad.*;
import java.util.*;
import org.junit.jupiter.api.Test;

/** Gradients par differences finies (tous les parametres, 3 pas recurrents), masque, determinisme, bras. */
public class CtrlNetTest {
    private static List<Step> steps(Arm arm) {
        Instance in = CtrlTestSupport.sample(Split.TRAIN, 2, 4, 5, 99).get(1);
        List<Step> s = Collector.expert(in, arm.useGoal, 5000);
        assertTrue(s.size() >= 4);
        return s.subList(0, 4);
    }

    private static double loss(CtrlNet net, List<Step> st) {
        Tape.reset();
        Mat l = Trainer.episodeLoss(net, st, 0.3, 0.5, null);
        return l.scalar();
    }

    @Test void gradientsParDifferencesFinies() {
        for (Arm arm : Arm.values()) {
            CtrlNet net = new CtrlNet(arm, 5, 8, 10, 3, 3);
            // perturbe les poids pour sortir de l'etat quasi-lineaire d'initialisation (couvre LayerNorm, gate, memoire)
            Random r = new Random(1);
            for (Param p : net.ps.all()) for (int i = 0; i < p.v.length; i++) p.v[i] += 0.15 * r.nextGaussian();
            List<Step> st = steps(arm);
            net.ps.zeroGrad();
            Tape.reset();
            Mat l = Trainer.episodeLoss(net, st, 0.3, 0.5, null);
            Tape.backward(l);
            Random pick = new Random(7);
            int checked = 0, nonzero = 0; double worst = 0;
            for (Param p : net.ps.all()) {
                for (int t = 0; t < 4; t++) {
                    int i = pick.nextInt(p.v.length);
                    double orig = p.v[i], ana = p.g[i], eps = 1e-5;
                    p.v[i] = orig + eps; double lp = loss(net, st);
                    p.v[i] = orig - eps; double lm = loss(net, st);
                    p.v[i] = orig;
                    double num = (lp - lm) / (2 * eps);
                    double err = Math.abs(num - ana) / Math.max(1e-6, Math.abs(num) + Math.abs(ana));
                    if (Math.abs(num) + Math.abs(ana) > 1e-7) { nonzero++; worst = Math.max(worst, err); }
                    assertTrue(err < 2e-3 || Math.abs(num - ana) < 1e-7, arm + " " + p.name + "[" + i + "] analytique=" + ana + " numerique=" + num);
                    checked++;
                }
            }
            assertTrue(checked > 100 && nonzero > 50, arm + " : trop peu de gradients non nuls (" + nonzero + "/" + checked + ")");
        }
    }

    @Test void gateAppartientAuxParametresSaufEnAblation() {
        Set<String> full = new HashSet<>(), nog = new HashSet<>();
        for (Param p : new CtrlNet(Arm.FULL, 1, 8, 10, 2, 3).ps.all()) full.add(p.name);
        for (Param p : new CtrlNet(Arm.NO_GATE, 1, 8, 10, 2, 3).ps.all()) nog.add(p.name);
        assertTrue(full.contains("gate.W") && !nog.contains("gate.W"));
        assertEquals(full.size() - 2, nog.size());
    }

    @Test void gateNonSelectifEnAblationEtSelectifSinon() {
        List<Step> st = steps(Arm.NO_GATE);
        CtrlNet ng = new CtrlNet(Arm.NO_GATE, 2, 8, 10, 2, 3);
        CtrlNet.Out o = ng.forward(st.get(0), null);
        for (double g : o.gates.v) assertEquals(0.5, g, 0);
        CtrlNet f = new CtrlNet(Arm.FULL, 2, 8, 10, 2, 3);
        o = f.forward(steps(Arm.FULL).get(0), null);
        for (double g : o.gates.v) assertTrue(g > 0 && g < 1 && g != 0.5);
    }

    @Test void masqueNEmetJamaisUneActionMalFormee() {
        CtrlNet net = new CtrlNet(Arm.FULL, 3, 8, 10, 2, 3);
        for (Instance in : CtrlTestSupport.sample(Split.TRAIN, 4, 4, 7, 31)) {
            CtrlAgent ag = new CtrlAgent(net, "x");
            final Statement st = in.statement();
            Agent checker = new Agent() {
                public String name() { return "chk"; }
                public void begin(Statement s, long seed) { ag.begin(s, seed); }
                public Action act(Observation o) {
                    Action a = ag.act(Blind.of(o));
                    if (a.type() == ActionType.START) assertTrue(st.taskIndex(a.task()) >= 0 && a.mode() >= 0 && a.mode() < st.tasks().get(st.taskIndex(a.task())).modes().size());
                    if (a.type() == ActionType.ABORT) assertNotNull(o.state().runningOf(a.task()), "ABORT d'une tache non en cours");
                    return a;
                }
            };
            Episode.run(in.scenario, in.id, checker, 1, Renderer.Paraphrases.TRAIN, 5);
        }
    }

    @Test void determinismePoidsEtSortie() {
        CtrlNet a = new CtrlNet(Arm.FULL, 11, 8, 10, 2, 3), b = new CtrlNet(Arm.FULL, 11, 8, 10, 2, 3), c = new CtrlNet(Arm.FULL, 12, 8, 10, 2, 3);
        List<double[]> sa = a.ps.snapshot(), sb = b.ps.snapshot(), sc = c.ps.snapshot();
        for (int i = 0; i < sa.size(); i++) assertArrayEquals(sa.get(i), sb.get(i), 0);
        assertFalse(Arrays.equals(sa.get(0), sc.get(0)));
        List<Step> st = steps(Arm.FULL);
        assertArrayEquals(a.forward(st.get(1), null).logits.v, b.forward(st.get(1), null).logits.v, 0);
    }

    @Test void commeRcrnModelCtrlInitEtCtrlUpdateSontLesClassesRcrn() {
        CtrlNet n = new CtrlNet(Arm.FULL, 1, 8, 10, 2, 3);
        assertTrue(n.ctrlInit instanceof fr.rcrn.neural.Mlp);
        assertTrue(n.ctrlUpdate instanceof fr.rcrn.neural.Linear);
        assertEquals(CtrlNet.OPS.length, n.registry.size());
        assertTrue(n.registry.has("wait") && n.registry.has("start") && n.registry.has("abort"));
    }
}
