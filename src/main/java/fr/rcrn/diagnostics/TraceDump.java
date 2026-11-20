package fr.rcrn.diagnostics;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.Tape;
import fr.rcrn.reasoning.CestReasoner;
import fr.rcrn.world.cest.*;

import java.io.File;
import java.nio.file.Files;
import java.util.*;

/** Traces RÉELLES de raisonnement (aucune n'est écrite à la main) : épisodes des jeux de test réservés, modèles entraînés de la graine 1. */
public final class TraceDump {
    static String trace(CestModel m, CestScenario sc, CestReasoner.Mode mode, ZoomBinding.Intervention iv) {
        CestReasoner rr = new CestReasoner(m);
        rr.intervention = iv;
        Tape.reset();
        CestReasoner.Episode ep = rr.run(sc, null, mode, false);
        StringBuilder sb = new StringBuilder();
        for (int t = 0; t < ep.steps.size(); t++) {
            CestReasoner.StepTrace st = ep.steps.get(t);
            String res = "";
            if (st.executed && !"LOOKUP".equals(st.skillPred) && t < ep.resultIds.size()) res = " → " + ep.resultIds.get(t) + " = " + ep.values.get(ep.resultIds.get(t));
            sb.append(String.format("  pas %d : %s ; A=%s ; B=%s ; %s%s%s%n", t + 1, st.skillPred, st.aId, st.bId, st.opPred, res, st.error != null ? " ; ERREUR " + st.error : ""));
        }
        sb.append("  réponse du modèle : ").append(ep.answer).append(" ; attendue : ").append(sc.answer).append(" → ").append(ep.correct ? "CORRECT" : "INCORRECT").append("\n");
        return sb.toString();
    }

    static String episodeHeader(CestScenario sc) {
        StringBuilder sb = new StringBuilder("  faits : ");
        for (int i = 0; i < sc.facts.size(); i++) sb.append("F").append(i).append("=[").append(sc.facts.get(i)).append("] ");
        sb.append("\n  séquence (suivant ← précédent) : ").append(sc.follows.stream().map(f -> "F" + f[0] + "←F" + f[1]).toList());
        if (!sc.cross.isEmpty()) sb.append(" ; transversales : ").append(sc.cross.stream().map(f -> "F" + f[0] + "~F" + f[1]).toList());
        sb.append("\n  trace de référence : ").append(sc.gold.stream().map(g -> g.skill + "/" + g.op + "(" + (g.a >= 0 ? "F" + g.a : "R" + (-2 - g.a)) + "," + (g.b >= 0 ? "F" + g.b : g.b == -1 ? "∅" : "R" + (-2 - g.b)) + ")").toList()).append("\n");
        return sb.toString();
    }

    public static void main(String[] args) throws Exception {
        Map<String, List<CestScenario>> tests = RecursiveTests.build();
        StringBuilder md = new StringBuilder("# Traces réelles de raisonnement (graine 1, jeux de test réservés)\n\nAucune trace n'est écrite à la main : elles sont produites par `TraceDump` à partir des modèles entraînés. R_k = k-ième résultat réifié (identifiant C…).\n\n");
        record Case(String title, String variant, String key, int idx, CestReasoner.Mode mode, ZoomBinding.Intervention iv) { }
        List<Case> cases = List.of(
                new Case("1. Chaîne de 5 étapes jamais vue (entraînement : 1 étape) — Z0RW, TEMP_NATIVE", "Z0RW", "L|TEMP_NATIVE|5", 0, CestReasoner.Mode.FREE, null),
                new Case("2. Même type de chaîne, sans réécriture de graphe — Z0 (arrêt après la 1re étape)", "Z0", "L|TEMP_NATIVE|3", 0, CestReasoner.Mode.FREE, null),
                new Case("3. Chaîne + 1 modificateur distracteur — Z0RW (corpus sans distracteurs) : continue à tort", "Z0RW", "S|PHYS|S-2", 0, CestReasoner.Mode.FREE, null),
                new Case("4. Même épisode — Z0RW-D (corpus avec distracteurs) : s'arrête correctement", "Z0RW-D", "S|PHYS|S-2", 0, CestReasoner.Mode.FREE, null),
                new Case("5. Deux chaînes concurrentes — Z0RW-D : bons arguments mais CONTINUE dans la chaîne concurrente", "Z0RW-D", "S|PHYS|S-4", 0, CestReasoner.Mode.FREE, null),
                new Case("6. Intervention de STRUCTURE sur la pensée réifiée (structure d'un autre fait) — Z0RW, forçage", "Z0RW", "IV|TEMP_NATIVE", 0, CestReasoner.Mode.TF, new ZoomBinding.Intervention(ZoomBinding.Mode.STRUCT_SWAP, 1)),
                new Case("6b. Même épisode, sans intervention (contrôle) — Z0RW, forçage", "Z0RW", "IV|TEMP_NATIVE", 0, CestReasoner.Mode.TF, null),
                new Case("7. Intervention de VECTEUR (embedding incompatible) — Z0RW-SV, forçage", "Z0RW-SV", "IV|TEMP_NATIVE", 0, CestReasoner.Mode.TF, new ZoomBinding.Intervention(ZoomBinding.Mode.VEC_RANDOM, 1)),
                new Case("7b. Même épisode, sans intervention (contrôle) — Z0RW-SV, forçage", "Z0RW-SV", "IV|TEMP_NATIVE", 0, CestReasoner.Mode.TF, null));
        for (Case c : cases) {
            File f = RecursiveBenchmark.modelFile(c.variant(), 1);
            CestModel m = CestModelSerializer.load(f);
            CestScenario sc = tests.get(c.key()).get(c.idx());
            md.append("## ").append(c.title()).append("\n\n```\n").append(episodeHeader(sc)).append(trace(m, sc, c.mode(), c.iv())).append("```\n\n");
        }
        Files.writeString(new File("experiments/focus/recursive_traces.md").toPath(), md.toString());
        System.out.println(md);
    }
}
