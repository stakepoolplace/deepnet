package fr.rcrn.diagnostics;

import fr.rcrn.neural.*;
import fr.rcrn.world.cest.*;

import java.io.File;
import java.util.*;

/** Diagnostic post hoc : l'effondrement TEMP dépend-il de l'identité de jetons temporels jamais vus dans un raisonnement ? Anonymisation, AU TEST, de groupes de jetons (jetons « non familiers »). */
public final class TemporalTokenProbe {
    public static void main(String[] a) throws Exception {
        CestData data = new CestData(1, 500, CestData.Regime.PHYSICAL_ONLY);
        List<CestScenario> eps = TransferDiagnostics.scen(data.extraTests.get("TEMPORAL_NATIVE"));
        Map<String, Set<String>> groups = new LinkedHashMap<>();
        groups.put("aucun", Set.of());
        groups.put("objectif", Set.of("GOAL_ARRIVAL_TIME"));
        groups.put("prédicats temporels", Set.of("AT_TIME", "BEFORE_BY", "AFTER_BY"));
        groups.put("objectif+prédicats", Set.of("GOAL_ARRIVAL_TIME", "AT_TIME", "BEFORE_BY", "AFTER_BY"));
        Set<String> names = new HashSet<>(CestVocabulary.EVENTS_TRAIN); names.addAll(CestVocabulary.ROLES_TRAIN);
        groups.put("événements+rôles", names);
        Set<String> all = new HashSet<>(names); all.addAll(Set.of("GOAL_ARRIVAL_TIME", "AT_TIME", "BEFORE_BY", "AFTER_BY"));
        groups.put("tous les jetons temporels", all);
        for (int i = 0; i + 1 < a.length; i += 2) {
            CestModel m = CestModelSerializer.load(new File("experiments/models/transfer_" + a[i] + "_physical_seed" + a[i + 1] + ".json"));
            StringBuilder sb = new StringBuilder(a[i] + " s" + a[i + 1] + " (e2e libre | compétence | A) :");
            for (Map.Entry<String, Set<String>> g : groups.entrySet()) {
                Stages s = Stages.run(m, eps, Set.of(), null, g.getValue());
                sb.append(String.format(Locale.ROOT, "\n   anonymisés au test = %-26s %.2f | %.2f | %.2f", g.getKey(), s.free(), s.skill(), s.ptrA()));
            }
            System.out.println(sb);
        }
    }
}
