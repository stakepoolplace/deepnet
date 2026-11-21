package fr.rcrn.cogloop.env;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.cogloop.env.agent.*;
import fr.rcrn.cogloop.env.llm.*;
import java.util.*;
import java.util.regex.Pattern;
import org.junit.jupiter.api.Test;

/** Non-fuite : aucune sortie destinee a l'agent ne contient la solution, un indicateur de pertinence/ordre, ou la distance au but. */
public class NonLeakTest {
    private static final Pattern FORBIDDEN = Pattern.compile("(?i)required|chainindex|chain_index|optimum|optimal|solution|critical|slack|distance|relevant|pertinent|necessaire|needed|\\bplan\\b|\\bstep\\b|\\bnext\\b|rank|order");

    @Test void enonceEtEvenementsSansIndicateur() {
        for (Instance in : EnvTestSupport.sample(Split.VALIDATION, 10, 8, 12, 2025)) {
            List<String> agentFacing = new ArrayList<>();
            agentFacing.addAll(Renderer.statementStructured(in.statement()));
            agentFacing.addAll(Renderer.statementText(in.statement()));
            for (Event e : in.scenario.script) { agentFacing.add(Renderer.structured(e)); for (int v = 0; v < 5; v++) agentFacing.add(Renderer.text(e, v)); }
            EpisodeResult r = Episode.run(in.scenario, in.id, new GreedyAgent(), 1, Renderer.Paraphrases.ALL, 3);
            assertTrue(r.status().length() > 0);
            // flux complet d'un episode (observations) via un agent espion
            List<String> seen = new ArrayList<>();
            Episode.run(in.scenario, in.id, new Agent() {
                final GreedyAgent g = new GreedyAgent();
                public String name() { return "spy"; }
                public void begin(Statement s, long seed) { g.begin(s, seed); }
                public Action act(Observation o) { seen.addAll(o.structuredLines()); seen.addAll(o.textLines()); seen.add(o.state().toString()); return g.act(o); }
            }, 1, Renderer.Paraphrases.ALL, 3);
            agentFacing.addAll(seen);
            Prompt d = PromptSerializer.action(in.statement(), 3, false, List.of("Au temps 1, la tache x est terminee."), List.of(), "", null);
            Prompt p = PromptSerializer.plan(in.statement());
            for (String s : agentFacing) assertFalse(FORBIDDEN.matcher(s).find(), "mot interdit dans : " + s);
            // le prompt contient des regles generales ; on verifie qu'il ne contient ni le T* ni la liste ordonnee de l'oracle
            ExactSolver.Result sol = ExactSolver.solveHindsight(in.scenario, 3_000_000);
            List<String> order = new ArrayList<>();
            for (ExactSolver.Timed t : sol.plan) if (t.action().type() == ActionType.START) order.add(t.action().task());
            String ordered = String.join(" ", order);
            for (String text : List.of(d.text(), p.text(), String.join("\n", agentFacing))) {
                assertFalse(text.contains(ordered) && order.size() >= 3, "l'ordre de la solution ne doit apparaitre nulle part");
            }
            assertFalse(d.text().toLowerCase().contains("optimum"));
        }
    }
    @Test void ordreEtIdentifiantsNeRevelentPasLaTopologie() {
        int topological = 0, total = 0, sameAsSolution = 0;
        for (Instance in : EnvTestSupport.sample(Split.TRAIN, 30, 6, 7, 9)) {
            Statement st = in.statement();
            boolean ok = true;
            for (int i = 0; i < st.tasks().size(); i++) for (String p : st.tasks().get(i).prerequisites()) if (st.taskIndex(p) > i) ok = false;
            if (ok) topological++;
            total++;
            ExactSolver.Result sol = ExactSolver.solveHindsight(in.scenario, 3_000_000);
            List<String> order = new ArrayList<>();
            for (ExactSolver.Timed t : sol.plan) if (t.action().type() == ActionType.START) order.add(t.action().task());
            List<String> tableOrder = new ArrayList<>(); st.tasks().forEach(t -> tableOrder.add(t.id())); tableOrder.retainAll(order);
            if (tableOrder.equals(order)) sameAsSolution++;
        }
        assertTrue(topological < total * 0.5, "l'ordre de la table ne doit pas etre (le plus souvent) topologique : " + topological + "/" + total);
        assertTrue(sameAsSolution < total * 0.3, "l'ordre de la table ne doit pas coincider avec l'ordre de la solution : " + sameAsSolution + "/" + total);
    }
    @Test void lEcheanceNEstPasLOptimumPourUneMargePositive() {
        for (Instance in : EnvTestSupport.sample(Split.TRAIN, 10, 5, 7, 17)) {
            int finalDeadline = in.statement().deadline();
            for (Event e : in.scenario.script) if (e.type == EventType.GOAL_CHANGE && e.newDeadline >= 0) finalDeadline = e.newDeadline;
            assertTrue(finalDeadline > in.optimum);
        }
    }
}
