package fr.rcrn.diagnostics;

import fr.rcrn.evaluation.CestMetrics;
import fr.rcrn.neural.*;
import fr.rcrn.world.cest.*;

import java.io.File;
import java.util.*;

/** Diagnostic (post hoc, non pré-enregistré) : la défaillance NO_COMPUTE (e2e ≈ 0,49) vient-elle d'un des deux objectifs (GOAL_LOCATE / GOAL_IDENTIFY) ? */
public final class NoComputeProbe {
    public static void main(String[] a) throws Exception {
        CestData data = new CestData(1, 500, CestData.Regime.PHYSICAL_ONLY);
        List<CestScenario> nc = TransferDiagnostics.only(TransferDiagnostics.scen(data.tests.get("IID")), "NO_COMPUTE");
        for (int i = 0; i + 1 < a.length; i += 2) {
            CestModel m = CestModelSerializer.load(new File("experiments/models/transfer_" + a[i] + "_physical_seed" + a[i + 1] + ".json"));
            StringBuilder sb = new StringBuilder(a[i] + " s" + a[i + 1] + " :");
            for (String goal : List.of("GOAL_LOCATE", "GOAL_IDENTIFY")) {
                List<CestSession> ss = new ArrayList<>();
                for (CestScenario s : nc) if (s.goalConcept.equals(goal)) ss.add(CestSession.single(s));
                sb.append(String.format(Locale.ROOT, " %s n=%d e2e=%.2f ;", goal, ss.size(), CestMetrics.evaluate(m, ss, true, false).endToEnd()));
            }
            System.out.println(sb);
        }
    }
}
