package fr.rcrn.diagnostics;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.Tape;
import fr.rcrn.reasoning.CestReasoner;
import fr.rcrn.world.cest.*;

import java.io.File;
import java.util.*;

/** Trace pas à pas d'un épisode de chaîne 2 (forçage par la trace de référence) : ce que le modèle choisit au 2e pas. */
public final class Chain2Trace {
    public static void main(String[] args) throws Exception {
        boolean mainRegime = args.length > 2 && args[2].equals("NESTED_MAIN");
        CestModel m = CestModelSerializer.load(new File("experiments/models/transfer_" + args[0] + (mainRegime ? "_main" : "_physical") + "_seed" + args[1] + ".json"));
        CestData data = new CestData(Long.parseLong(args[1]), 500, mainRegime ? CestData.Regime.MAIN : CestData.Regime.PHYSICAL_ONLY);
        List<CestScenario> s3 = new ArrayList<>();
        if (mainRegime) { for (CestSession ss : data.tests.get("IID")) if (ss.episodes.get(0).family.equals("NESTED")) s3.add(ss.episodes.get(0)); }
        else s3 = TransferBenchmark.subsets(data).get(args.length > 2 ? args[2] : "S3");
        int shown = 0;
        for (CestScenario sc : s3) {
            if (shown++ >= 2) break;
            Tape.reset();
            CestReasoner.Episode ep = new CestReasoner(m).run(sc, null, CestReasoner.Mode.TF, false);
            System.out.println("=== épisode : faits " + sc.facts + " ; follows " + sc.follows.stream().map(Arrays::toString).toList() + " ; gold " + sc.gold.stream().map(g -> g.skill + "/" + g.op + "(" + g.a + "," + g.b + ")").toList());
            for (int t = 0; t < ep.steps.size(); t++) {
                CestReasoner.StepTrace st = ep.steps.get(t);
                System.out.println("pas " + (t + 1) + " : compétence prédite " + st.skillPred + " (réf " + st.skillGold + ") ; A prédit " + st.aId + " ok=" + st.aOk + " ; B prédit " + st.bId + " ok=" + st.bOk + " ; op " + st.opPred + " (réf " + st.opGold + ")");
                List<String> ids = ep.pointerNodes.get(t);
                double[] wb = ep.pointerBWeights.get(t);
                StringBuilder sb = new StringBuilder("   poids B : ");
                for (int i = 0; i < ids.size(); i++) if (wb[i] > 0.01) sb.append(ids.get(i)).append('=').append(String.format(Locale.ROOT, "%.2f ", wb[i]));
                System.out.println(sb + " | nœuds actifs : " + ids);
            }
        }
    }
}
