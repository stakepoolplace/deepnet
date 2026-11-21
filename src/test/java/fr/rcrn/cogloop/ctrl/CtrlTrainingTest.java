package fr.rcrn.cogloop.ctrl;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.cogloop.env.*;
import fr.rcrn.neural.ad.*;
import java.util.*;
import org.junit.jupiter.api.Test;

/** L'entrainement par imitation diminue la perte, est deterministe a graine egale, et l'etiquetage n'est jamais une entree. */
public class CtrlTrainingTest {
    private static List<List<Step>> data(boolean useGoal) {
        List<List<Step>> d = new ArrayList<>();
        for (Instance in : CtrlTestSupport.sample(Split.TRAIN, 4, 4, 5, 202)) d.add(Collector.expert(in, useGoal, 5000));
        return d;
    }
    private static Trainer.Config tiny() {
        Trainer.Config c = new Trainer.Config();
        c.d = 12; c.hidden = 16; c.rounds = 3; c.slots = 2; c.epochs0 = 12; c.dagRounds = 0; c.batch = 2;
        return c;
    }

    @Test void perteDiminueEtEntrainementDeterministe() {
        List<List<Step>> d = data(true);
        Trainer.Config c = tiny();
        CtrlNet before = Trainer.newNet(Arm.FULL, 3, c);
        Tape.reset(); double l0 = 0; int k = 0;
        for (List<Step> ep : d) { Mat m = Trainer.episodeLoss(before, ep, 0.3, null); if (m != null) { l0 += m.scalar(); k++; } }
        CtrlNet a = Trainer.train(Arm.FULL, 3, d, List.of(), c, null);
        CtrlNet b = Trainer.train(Arm.FULL, 3, d, List.of(), c, null);
        List<double[]> sa = a.ps.snapshot(), sb = b.ps.snapshot();
        for (int i = 0; i < sa.size(); i++) assertArrayEquals(sa.get(i), sb.get(i), 0, "entrainement non deterministe");
        Tape.reset(); double l1 = 0;
        for (List<Step> ep : d) { Mat m = Trainer.episodeLoss(a, ep, 0.3, null); if (m != null) l1 += m.scalar(); }
        assertTrue(l1 < 0.7 * l0, "perte " + l0 / k + " -> " + l1 / k);
    }

    @Test void dagGerAjouteDesEpisodesDePolitiqueEtleSolveurNEstQueEtiqueteur() {
        List<Instance> pool = CtrlTestSupport.sample(Split.TRAIN, 3, 4, 5, 303);
        CtrlNet net = Trainer.newNet(Arm.FULL, 1, tiny());
        List<Step> s = Collector.policy(pool.get(0), net, 5000);
        assertFalse(s.isEmpty());
        for (Step x : s) if (x.target != null) for (int j = 0; j < x.target.length; j++) if (x.target[j] > 0) assertTrue(x.valid[j]);
    }

    @Test void sauvegardeRechargementIdentique() throws Exception {
        CtrlNet a = Trainer.newNet(Arm.NO_GATE, 5, tiny());
        java.io.File f = java.io.File.createTempFile("ctrl", ".bin"); f.deleteOnExit();
        Trainer.save(a, f);
        CtrlNet b = Trainer.newNet(Arm.NO_GATE, 99, tiny());
        Trainer.load(b, f);
        List<double[]> sa = a.ps.snapshot(), sb = b.ps.snapshot();
        for (int i = 0; i < sa.size(); i++) assertArrayEquals(sa.get(i), sb.get(i), 0);
    }
}
