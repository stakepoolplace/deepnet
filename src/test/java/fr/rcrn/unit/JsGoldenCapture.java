package fr.rcrn.unit;

import fr.rcrn.diagnostics.ChainEval;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.Tape;
import fr.rcrn.reasoning.CestReasoner;
import fr.rcrn.world.cest.*;

import java.io.File;
import java.util.*;

/** JS : capture des décisions (forçage : compétence|A|B|opération ; libre : réponse et signature) d'un modèle sur ~10 épisodes fixes. Sert au golden de non-régression. */
public final class JsGoldenCapture {
    private JsGoldenCapture() { }

    public static final String MODEL = "transfer_Z0RW_physical_seed1.json";

    /** Cherche le modèle (lien experiments/models, sous-lien models/, ou dépôt principal) ; null si absent. */
    public static File findModel() {
        for (String p : new String[] { "experiments/models/" + MODEL, "experiments/models/models/" + MODEL, "/home/eric/git/deepnet/experiments/models/" + MODEL }) {
            File f = new File(p);
            if (f.isFile()) return f;
        }
        return null;
    }

    public static List<CestScenario> episodes() {
        List<CestScenario> out = new ArrayList<>();
        Set<String> none = Set.of();
        for (String f : List.of("G-1", "G-3", "G-8", "G-9")) for (int L : new int[] { 2, 4 }) out.addAll(GoalGenerator.cell(GoalGenerator.Cond.STD, CestGenerator.Dom.PHYS, f, L, 1, none).stream().map(GoalGenerator.GoalEpisode::sc).toList());
        out.addAll(GoalGenerator.cell(GoalGenerator.Cond.STD, CestGenerator.Dom.TEMP_NATIVE, "G-2b", 3, 1, none).stream().map(GoalGenerator.GoalEpisode::sc).toList());
        out.addAll(GoalGenerator.cell(GoalGenerator.Cond.NEWID_TOPO, CestGenerator.Dom.TEMP_NATIVE, "G-6", 3, 1, none).stream().map(GoalGenerator.GoalEpisode::sc).toList());
        return out;
    }

    public static List<String> capture(CestModel m) {
        CestReasoner rr = new CestReasoner(m);
        List<String> lines = new ArrayList<>();
        for (CestScenario sc : episodes()) {
            lines.add("TF " + String.join(";", ChainEval.decisions(rr, sc, null)));
            Tape.reset();
            CestReasoner.Episode ep = rr.run(sc, null, CestReasoner.Mode.FREE, false);
            StringBuilder sb = new StringBuilder("FREE ");
            for (CestReasoner.StepTrace st : ep.steps) sb.append(st.skillPred).append('|').append(st.aId).append('|').append(st.bId).append('|').append(st.opPred).append(';');
            sb.append(ep.finished).append('|').append(ep.executionError).append('|').append(ep.answerNode).append('|').append(ep.answer);
            lines.add(sb.toString());
        }
        return lines;
    }

    /** Usage : écrit le golden (exécuté UNE fois, avant toute modification du code). */
    public static void main(String[] a) throws Exception {
        File f = findModel();
        List<String> lines = capture(CestModelSerializer.load(f));
        java.nio.file.Files.createDirectories(java.nio.file.Path.of("src/test/resources"));
        java.nio.file.Files.write(java.nio.file.Path.of("src/test/resources/golden_js_z0rw_seed1.json"), new com.fasterxml.jackson.databind.ObjectMapper().writerWithDefaultPrettyPrinter().writeValueAsBytes(lines));
        System.out.println(lines.size() + " lignes");
    }
}
