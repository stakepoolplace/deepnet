package fr.rcrn.diagnostics;

import fr.rcrn.neural.*;
import fr.rcrn.reasoning.CestReasoner;
import fr.rcrn.world.cest.*;

import java.io.File;
import java.util.*;

/** Diagnostic post hoc : où s'effondre un modèle en TEMP_NATIVE ? Précision par composante du pas (compétence, A, B, opération) selon l'opération attendue (forçage). */
public final class TemporalCollapseProbe {
    public static void main(String[] a) throws Exception {
        CestData data = new CestData(1, 500, CestData.Regime.PHYSICAL_ONLY);
        List<CestScenario> eps = new ArrayList<>(TransferDiagnostics.scen(data.extraTests.get("TEMPORAL_NATIVE")));
        for (int i = 0; i + 1 < a.length; i += 2) {
            CestModel m = CestModelSerializer.load(new File("experiments/models/transfer_" + a[i] + "_physical_seed" + a[i + 1] + ".json"));
            CestReasoner rr = new CestReasoner(m);
            Map<String, Integer> wrongA = new TreeMap<>();
            Map<String, double[]> st = new TreeMap<>();   // clé -> {n, skillOk, aOk, bOk, opOk}
            for (CestScenario s : eps) {
                fr.rcrn.neural.ad.Tape.reset();
                CestReasoner.Episode ep = rr.run(s, null, CestReasoner.Mode.TF, false);
                if (!ep.steps.isEmpty() && "ARITHMETIC".equals(ep.steps.get(0).skillGold) && !ep.steps.get(0).aOk) {
                    String id = ep.steps.get(0).aId;
                    String what = id.startsWith("F") ? s.facts.get(Integer.parseInt(id.substring(1))).predicate : id;
                    wrongA.merge("1er pas, A faux : choisi=" + what + " (attendu " + s.facts.get(s.gold.get(0).a).predicate + ")", 1, Integer::sum);
                }
                for (CestReasoner.StepTrace t : ep.steps) {
                    String key = "gold=" + t.skillGold + "/" + t.opGold;
                    double[] v = st.computeIfAbsent(key, k -> new double[5]);
                    v[0]++; v[1] += t.skillOk ? 1 : 0; v[2] += t.aOk ? 1 : 0; v[3] += t.bOk ? 1 : 0; v[4] += t.opOk ? 1 : 0;
                }
            }
            StringBuilder sb = new StringBuilder(a[i] + " s" + a[i + 1] + " :");
            for (Map.Entry<String, double[]> e : st.entrySet()) { double[] v = e.getValue(); sb.append(String.format(Locale.ROOT, "\n   %-22s n=%3.0f compétence=%.2f A=%.2f B=%.2f op=%.2f", e.getKey(), v[0], v[1] / v[0], v[2] / v[0], v[3] / v[0], v[4] / v[0])); }
            for (Map.Entry<String, Integer> e : wrongA.entrySet()) sb.append("\n   ").append(e.getKey()).append(" x").append(e.getValue());
            System.out.println(sb);
        }
    }
}
