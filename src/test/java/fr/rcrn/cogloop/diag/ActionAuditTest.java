package fr.rcrn.cogloop.diag;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.cogloop.ctrl.Step;
import fr.rcrn.cogloop.ctrl.StepBuilder;
import fr.rcrn.cogloop.ctrl.Blind;
import fr.rcrn.cogloop.env.*;
import java.util.*;
import org.junit.jupiter.api.Test;

public class ActionAuditTest {
    static int toInt(ExactSolver.Result r) { return r.found ? r.finish : -1; }

    static int defects;
    @Test void solveurEnLigneEgalForceBruteDepuisEtatsIntermediaires() {
        int checked = 0;
        for (Instance in : DiagTestSupport.sample(10, 4, 5, 123, 8)) {
            for (int steps = 0; steps < 6; steps += 2) {
                ExecState s = DiagTestSupport.walk(in, 7 + steps, steps);
                if (s.outcome() != ExecState.Outcome.ONGOING) continue;
                ExactSolver.Result r = ExactSolverFix.solveOnline(s, 5_000_000, true);
                assertTrue(r.proven, in.id);
                assertEquals(DiagTestSupport.bruteForce(s), toInt(r), in.id + " t=" + s.t);
                // drapeau eteint : identique a l'ExactSolver d'origine
                ExactSolver.Result o = ExactSolver.solveOnline(s, 5_000_000), f0 = ExactSolverFix.solveOnline(s, 5_000_000, false);
                assertEquals(toInt(o), toInt(f0), "drapeau eteint = solveur d'origine");
                assertEquals(o.plan.toString(), f0.plan.toString());
                if (toInt(o) != toInt(r)) defects++;
                checked++;
            }
        }
        assertTrue(checked >= 15, "etats verifies : " + checked);
        assertTrue(defects >= 1, "le defaut « producteur en cours abandonne de force » de l'ExactSolver d'origine est reproduit au moins une fois : " + defects);
    }

    @Test void valeurActionForceeEgaleForceBrute() {
        int checked = 0;
        for (Instance in : DiagTestSupport.sample(6, 4, 5, 321, 8)) {
            ExecState s = DiagTestSupport.walk(in, 11, 2);
            if (s.outcome() != ExecState.Outcome.ONGOING) continue;
            for (Action a : s.legalActions()) {
                int[] v = ActionAudit.value(s, a, 5_000_000);
                assertNotNull(v); assertEquals(1, v[1], "prouve");
                ExecState c = s.copy(); c.apply(a);
                int bf = c.outcome() == ExecState.Outcome.SUCCESS ? c.finishTime() : c.outcome() == ExecState.Outcome.FAILED ? -1 : DiagTestSupport.bruteForce(c);
                assertEquals(bf, v[0] == ActionAudit.INF ? -1 : v[0], in.id + " " + a);
                checked++;
            }
        }
        assertTrue(checked >= 15, "actions verifiees : " + checked);
    }

    static Statement deuxTaches(int deadline) {
        List<TaskSpec> t = List.of(
            new TaskSpec("a", List.of(), List.of(new Mode(2, new int[]{1})), new int[]{0}, new int[]{0}),
            new TaskSpec("b", List.of(), List.of(new Mode(2, new int[]{1})), new int[]{0}, new int[]{0}),
            new TaskSpec("z", List.of(), List.of(new Mode(1, new int[]{1})), new int[]{0}, new int[]{0}));   // inutile, occupe la ressource
        return new Statement(List.of(new ResourceSpec("r", 1)), List.of(new StockSpec("s", 0)), t, List.of("a", "b"), deadline);
    }

    @Test void classificationEqTolDestrIllegal() {
        for (int deadline : new int[]{5, 4}) {
            Statement st = deuxTaches(deadline);
            Scenario sc = new Scenario(st, List.of());
            ExecState s0 = ExecState.initial(sc); s0.beginTick();
            StateView v = s0.view();
            StepBuilder sb = new StepBuilder(st, true);
            Observation obs = new Observation(0, true, List.of(), v, s0::legalActions, Renderer.Paraphrases.TRAIN, 1L);
            Step step = sb.build(Blind.of(obs));
            ActionAudit.State a = ActionAudit.audit(st, v, step, sb, 1_000_000, 20_000);
            assertTrue(a.feasible && a.proven);
            assertEquals(4, a.vStar);
            int n = 3;
            assertEquals(ActionAudit.Cls.EQ, a.cls[Step.startIndex(0, 0)]);
            assertEquals(ActionAudit.Cls.EQ, a.cls[Step.startIndex(1, 0)]);        // b aussi bon que a
            // exactement UNE des deux est etiquetee (plan unique) : l'autre est un « egalement bon » penalise
            int lab = (a.labeled[Step.startIndex(0, 0)] ? 1 : 0) + (a.labeled[Step.startIndex(1, 0)] ? 1 : 0);
            assertEquals(1, lab, "cible = plan unique : une seule des deux actions egalement bonnes est etiquetee");
                        // (z demarre puis abandonne dans le meme tick : sans cout ; la suite optimale est inchangee => EQ, « reversible »)
            assertEquals(ActionAudit.Cls.EQ, a.cls[Step.startIndex(2, 0)]);
            // WAIT : un tick de ressource perdu : T=5 (tolere si l'echeance est 5, destructeur si 4)
            assertEquals(deadline == 5 ? ActionAudit.Cls.TOL : ActionAudit.Cls.DESTR, a.cls[0]);
            assertEquals(ActionAudit.Cls.NONE, a.cls[1 + 2 * n + 0], "ABORT d'une tache non en cours : non bien forme");
        }
    }

    @Test void startRejeteEstIllegal() {
        Statement st = deuxTaches(6);
        ExecState s = ExecState.initial(new Scenario(st, List.of())); s.beginTick();
        s.apply(Action.start("a", 0));            // la ressource est prise
        StateView v = s.view();
        StepBuilder sb = new StepBuilder(st, true);
        Observation obs = new Observation(0, true, List.of(), v, s::legalActions, Renderer.Paraphrases.TRAIN, 1L);
        Step step = sb.build(Blind.of(obs));
        ActionAudit.State a = ActionAudit.audit(st, v, step, sb, 1_000_000, 20_000);
        assertEquals(ActionAudit.Cls.ILLEGAL, a.cls[Step.startIndex(1, 0)]);
        // abandon a t=0 : aucun progres perdu, a et b doivent encore s'enchainer => meme optimum (4) : EQ (action « inutile » mais pas destructrice)
        assertEquals(ActionAudit.Cls.EQ, a.cls[1 + 2 * 3 + 0]);
    }
}
