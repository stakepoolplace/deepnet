package fr.rcrn.diagnostics;

import fr.rcrn.evaluation.CestTraining;
import fr.rcrn.neural.*;
import fr.rcrn.reasoning.CestReasoner;
import fr.rcrn.world.cest.*;

import java.io.File;
import java.util.*;

/** Diagnostic post hoc : (1) répartition des objectifs de recherche dans le corpus d'entraînement de D par graine ; (2) fait choisi par le pointeur A sur NO_COMPUTE (forçage). */
public final class TrainCountProbe {
    public static void main(String[] a) throws Exception {
        for (int seed = 1; seed <= 10; seed++) {
            CestData d = new CestData(seed, 500, CestData.Regime.PHYSICAL_ONLY);
            StringBuilder sb = new StringBuilder("graine " + seed);
            for (CestTraining.Recipe r : List.of(CestTraining.Recipe.BASELINE, CestTraining.Recipe.STRUCTURAL_CORPUS)) {
                int loc = 0, idn = 0;
                for (CestSession s : CestTraining.sessionsFor(r, d, seed)) { String g = s.episodes.get(0).goalConcept; if (g.equals("GOAL_LOCATE")) loc++; else if (g.equals("GOAL_IDENTIFY")) idn++; }
                sb.append(" | ").append(r == CestTraining.Recipe.BASELINE ? "complet" : "D").append(" LOCATE=").append(loc).append(" IDENTIFY=").append(idn);
            }
            System.out.println(sb);
        }
        CestData test = new CestData(1, 500, CestData.Regime.PHYSICAL_ONLY);
        List<CestScenario> nc = TransferDiagnostics.only(TransferDiagnostics.scen(test.tests.get("IID")), "NO_COMPUTE");
        for (int i = 0; i + 1 < a.length; i += 2) {
            CestModel m = CestModelSerializer.load(new File("experiments/models/transfer_" + a[i] + "_physical_seed" + a[i + 1] + ".json"));
            CestReasoner rr = new CestReasoner(m);
            Map<String, int[]> pick = new TreeMap<>();   // "objectif -> prédicat choisi" : {bon, mauvais}
            for (CestScenario s : nc) {
                CestReasoner.Episode ep = rr.run(s, null, CestReasoner.Mode.TF, false);
                if (ep.steps.isEmpty()) continue;
                CestReasoner.StepTrace t = ep.steps.get(0);
                String gold = "F" + s.gold.get(0).a;
                CestFact chosen = t.aId.startsWith("F") ? s.facts.get(Integer.parseInt(t.aId.substring(1))) : null;
                String key = s.goalConcept + " -> prédicat choisi " + (chosen == null ? "?" : chosen.predicate) + " (attendu " + s.facts.get(s.gold.get(0).a).predicate + ")";
                pick.computeIfAbsent(key, k -> new int[1])[0]++;
            }
            System.out.println(a[i] + " s" + a[i + 1] + " : " + pick);
        }
    }
}
