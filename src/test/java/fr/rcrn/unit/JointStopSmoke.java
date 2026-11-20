package fr.rcrn.unit;

import fr.rcrn.evaluation.CestTraining;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.Tape;
import fr.rcrn.reasoning.CestReasoner;
import fr.rcrn.world.cest.*;

/** JS : test de FUMÉE (pas une étude) — vérifie que jointStop s'entraîne sans exception (2 époques, n=40, PHYSICAL_ONLY, graine 1) et décrit le comportement en forçage sur NESTED. */
public final class JointStopSmoke {
    public static void main(String[] a) {
        CestConfig cfg = new CestConfig();
        cfg.variant = CestConfig.Variant.A_INITIAL; cfg.seed = 1; cfg.zoom = true; cfg.nameDropout = 0.5; cfg.recursive = true; cfg.activeSet = true;   // = Z0RW
        cfg.jointStop = true;
        CestModel m = new CestModel(cfg);
        CestData data = new CestData(1, 40, CestData.Regime.PHYSICAL_ONLY);
        long t0 = System.nanoTime();
        ModelTrainer.History h = CestTraining.train(m, data, 2, true, s -> System.out.println("  " + s));
        System.out.printf("SMOKE perte par époque %s ; gradients finis %s ; temps %.1f s ; paramètres %d (dont js.* : %d)%n", h.epochLoss, h.allFinite, (System.nanoTime() - t0) / 1e9, m.parameterCount(),
                m.ps.all().stream().filter(p -> p.name.startsWith("js.")).mapToLong(p -> p.v.length).sum());
        CestGenerator g = new CestGenerator(31337);
        int steps = 0, skillOk = 0, aOk = 0, bOk = 0, opOk = 0, stopSteps = 0, stopOk = 0;
        for (int i = 0; i < 20; i++) {
            CestScenario sc = g.nested(CestGenerator.Surface.TRAIN);
            Tape.reset();
            CestReasoner.Episode ep = new CestReasoner(m).run(sc, null, CestReasoner.Mode.TF, false);
            for (int k = 0; k < ep.steps.size(); k++) {
                CestReasoner.StepTrace st = ep.steps.get(k);
                steps++; if (st.skillOk) skillOk++; if (st.aOk) aOk++; if (st.bOk) bOk++; if (st.opOk) opOk++;
                if (sc.gold.get(k).b == GoldStep.NULL_REF) { stopSteps++; if (st.bOk) stopOk++; }
            }
        }
        System.out.printf("SMOKE NESTED (forçage, 20 épisodes, modèle non étudié) : %d pas ; compétence %d ; A %d ; B %d ; op %d ; pas à un opérande %d dont B=N0 %d%n", steps, skillOk, aOk, bOk, opOk, stopSteps, stopOk);
    }
}
