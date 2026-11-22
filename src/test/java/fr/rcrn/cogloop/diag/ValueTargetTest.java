package fr.rcrn.cogloop.diag;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.cogloop.ctrl.*;
import fr.rcrn.cogloop.env.*;
import java.util.*;
import org.junit.jupiter.api.Test;

public class ValueTargetTest {
    @Test void cibleValeurRepartitEntreActionsEgalementBonnesHorsReversibles() {
        Statement st = ActionAuditTest.deuxTaches(5);
        ExecState s0 = ExecState.initial(new Scenario(st, List.of())); s0.beginTick();
        StateView v = s0.view(); StepBuilder sb = new StepBuilder(st, true);
        Step step = sb.build(Blind.of(new Observation(0, true, List.of(), v, s0::legalActions, Renderer.Paraphrases.TRAIN, 1L)));
        Teacher.label(st, v, sb, step, 20_000);
        double[] teacher = step.target.clone();
        assertEquals(1.0, Arrays.stream(teacher).filter(x -> x > 0).count(), "Teacher : plan unique => une seule action etiquetee");
        DiagTrain.relabelValue(st, v, step, 100_000);
        assertEquals(0.5, step.target[Step.startIndex(0, 0)], 1e-12);
        assertEquals(0.5, step.target[Step.startIndex(1, 0)], 1e-12);
        assertEquals(0.0, step.target[Step.startIndex(2, 0)], "z inutile : reversible, exclu");
        assertEquals(0.0, step.target[0], "WAIT : tolere (T=5) mais pas optimal : exclu");
        assertEquals(1.0, Arrays.stream(step.target).sum(), 1e-12);
    }

    @Test void entrainementNoMemEtVariantesSansGradientNonFini() {
        Trainer.Config c = new Trainer.Config(); c.d = 8; c.hidden = 8; c.rounds = 2; c.slots = 2; c.batch = 2; c.mu = 0.5;
        List<Instance> inst = DiagTestSupport.sample(4, 4, 6, 3, 30);
        List<List<Step>> data = new ArrayList<>();
        for (Instance in : inst) data.add(DiagTrain.expert(in, 20_000, false));
        for (DiagNet.Variant var : new DiagNet.Variant[]{DiagNet.Variant.NO_MEM, DiagNet.Variant.HIER, DiagNet.Variant.REINJECT}) {
            DiagNet net = new DiagNet(Arm.FULL, 1, 8, 8, 2, 2, var);
            Random rnd = new Random(1);
            java.io.PrintStream nul = new java.io.PrintStream(java.io.OutputStream.nullOutputStream());
            double[] before = net.ps.snapshot().get(0).clone();
            DiagTrain.epoch(net, data, rnd, 2e-3, c, nul, "t", 0);
            assertFalse(Arrays.equals(before, net.ps.snapshot().get(0)), var + " : les poids bougent");
            assertTrue(net.ps.allFinite());
        }
    }
}
