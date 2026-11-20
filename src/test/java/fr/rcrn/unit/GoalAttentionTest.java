package fr.rcrn.unit;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.diagnostics.ChainEval;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.Tape;
import fr.rcrn.reasoning.CestReasoner;
import fr.rcrn.world.cest.*;

import java.io.File;
import java.nio.file.*;
import java.util.*;

import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

/** GA : variante B (attention relationnelle conditionnée par l'objectif, cfg.goalAttention). */
public class GoalAttentionTest {

    // ------------------------------------------------------------------------------------------ non-régression (drapeau faux)
    static final Path GOLDEN = Paths.get("src/test/resources/ga_golden_Z0RW_seed1.txt");

    static File modelFile() {
        for (String p : new String[] { "experiments/models/models/transfer_Z0RW_physical_seed1.json", "experiments/models/transfer_Z0RW_physical_seed1.json" }) {
            File f = new File(p);
            if (f.exists()) return f;
        }
        return null;
    }

    static List<GoalGenerator.GoalEpisode> fixedEpisodes() {
        List<GoalGenerator.GoalEpisode> out = new ArrayList<>();
        Set<String> none = Set.of();
        out.addAll(GoalGenerator.cell(GoalGenerator.Cond.STD, CestGenerator.Dom.PHYS, "G-1", 2, 2, none));
        out.addAll(GoalGenerator.cell(GoalGenerator.Cond.STD, CestGenerator.Dom.PHYS, "G-1", 4, 1, none));
        out.addAll(GoalGenerator.cell(GoalGenerator.Cond.STD, CestGenerator.Dom.PHYS, "G-2b", 3, 2, none));
        out.addAll(GoalGenerator.cell(GoalGenerator.Cond.STD, CestGenerator.Dom.PHYS, "G-3", 3, 2, none));
        out.addAll(GoalGenerator.cell(GoalGenerator.Cond.STD, CestGenerator.Dom.PHYS, "G-8", 3, 1, none));
        out.addAll(GoalGenerator.cell(GoalGenerator.Cond.STD, CestGenerator.Dom.TEMP_NATIVE, "G-1", 3, 2, none));
        return out;
    }

    /** Décisions : forçage (compétence|A|B|opération par pas) puis libre (réponse) pour chaque épisode. */
    static List<String> signature(CestReasoner rr) {
        List<String> out = new ArrayList<>();
        for (GoalGenerator.GoalEpisode ge : fixedEpisodes()) {
            CestScenario sc = ge.sc();
            out.add("TF " + String.join(";", ChainEval.decisions(rr, sc, null)));
            out.add("FREE " + String.join(";", freeDecisions(rr, sc)) + " => " + ChainEval.freeAnswer(rr, sc));
        }
        return out;
    }

    static List<String> freeDecisions(CestReasoner rr, CestScenario sc) {
        Tape.reset();
        CestReasoner.Episode ep = rr.run(sc, null, CestReasoner.Mode.FREE, false);
        List<String> o = new ArrayList<>();
        for (CestReasoner.StepTrace st : ep.steps) o.add(st.skillPred + "|" + st.aId + "|" + st.bId + "|" + st.opPred);
        return o;
    }

    @Test
    public void flagOffIsStrictlyIdenticalToGoldenDecisions() throws Exception {
        File f = modelFile();
        Assumptions.assumeTrue(f != null, "modèle Z0RW absent");
        CestModel m = CestModelSerializer.load(f);
        List<String> sig = signature(new CestReasoner(m));
        if (Boolean.getBoolean("ga.capture")) { Files.write(GOLDEN, sig); return; }
        Assumptions.assumeTrue(Files.exists(GOLDEN), "golden absent");
        assertEquals(Files.readAllLines(GOLDEN), sig);
    }
}
