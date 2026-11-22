package fr.rcrn.cogloop.diag;

import fr.rcrn.cogloop.ctrl.Step;
import fr.rcrn.cogloop.ctrl.StepBuilder;
import fr.rcrn.cogloop.ctrl.Teacher;
import fr.rcrn.cogloop.env.*;

import java.util.*;

/**
 * D1 : audit des cibles. Pour un etat, chaque action candidate bien formee est FORCEE comme premiere action, la suite est resolue exactement
 * (futur inconnu, comme l'etiqueteur) et l'action est classee EQ / TOL / DESTR / ILLEGAL / UNPROVEN ; on la croise avec la cible de Teacher.
 */
public final class ActionAudit {
    private ActionAudit() {}
    public static final int INF = Integer.MAX_VALUE;
    public enum Cls { EQ, TOL, DESTR, ILLEGAL, UNPROVEN, NONE }

    /** Resultat d'audit d'un etat (tableaux de longueur 1+3n, indices de logits de Step). */
    public static final class State {
        public Cls[] cls; public boolean[] labeled; public int[] value;
        public boolean candidates[];
        public int vStar = INF;          // min des valeurs prouvees des actions legales
        public int vSolver = INF;        // valeur de reference (solveur CORRIGE, drapeau keepRunningProducers) ; INF si infaisable
        public int vOrig = INF;          // valeur du solveur d'origine (celui de l'etiqueteur)
        public boolean feasible, proven, planFound, planTruncated, solverFound;
        public int deadline, time;
        public boolean[] neededTask, freshRunning;   // par tache : dans la fermeture de l'objectif ; en cours sans progres (abandon sans perte)
    }

    /** Valeur d'une action : {T ou INF, 1 si prouvee} ; null si illegale. */
    public static int[] value(ExecState cur, Action a, long budget) {
        ExecState c = cur.copy();
        ExecState.StepResult r = c.apply(a);
        if (!r.valid()) return null;
        if (c.outcome() == ExecState.Outcome.SUCCESS) return new int[] { c.finishTime(), 1 };
        if (c.outcome() == ExecState.Outcome.FAILED) return new int[] { INF, 1 };
        ExactSolver.Result res = ExactSolverFix.solveOnline(c, budget, true);
        if (res.truncated) return new int[] { res.found ? res.finish : INF, 0 };
        return new int[] { res.found ? res.finish : INF, 1 };
    }

    /**
     * Audit complet. Muter `step` est voulu : {@link Teacher#label} y ecrit cible/pret/plan (identique a l'entrainement).
     * @param labelBudget budget d'etiquetage de l'entrainement (20 000) ; @param proofBudget budget de preuve des diagnostics
     */
    public static State audit(Statement st, StateView v, Step step, StepBuilder sb, long proofBudget, long labelBudget) {
        int n = st.tasks().size(), L = 1 + 3 * n;
        ExecState cur = ExecState.fromView(st, v);
        State s = new State();
        s.deadline = v.deadline(); s.time = v.time();
        Set<String> need = fr.rcrn.cogloop.env.agent.Needs.needed(st, v);
        s.neededTask = new boolean[n]; s.freshRunning = new boolean[n];
        for (int x = 0; x < n; x++) {
            String id = st.tasks().get(x).id();
            s.neededTask[x] = need.contains(id);
            StateView.Running rr = v.runningOf(id);
            if (rr != null) s.freshRunning[x] = rr.remaining() == st.tasks().get(x).modes().get(rr.mode()).duration() + v.delays().getOrDefault(id, 0);
        }
        Teacher.label(st, v, sb, step, labelBudget);
        ExactSolver.Result lab = ExactSolver.solveOnline(cur, labelBudget);
        s.planFound = lab.found; s.planTruncated = lab.truncated;
        ExactSolver.Result ref = ExactSolverFix.solveOnline(cur, proofBudget, true);
        ExactSolver.Result orig = ExactSolver.solveOnline(cur, proofBudget);
        s.vOrig = orig.found ? orig.finish : INF;
        s.solverFound = ref.found; s.vSolver = ref.found ? ref.finish : INF;
        s.cls = new Cls[L]; s.labeled = new boolean[L]; s.value = new int[L]; s.candidates = new boolean[L];
        Arrays.fill(s.cls, Cls.NONE);
        boolean allProven = !ref.truncated;
        for (int j = 0; j < L; j++) {
            Action a;
            if (j == 0) a = Action.WAIT;
            else if (j < 1 + 2 * n) { int x = (j - 1) / 2, m = (j - 1) % 2; if (m >= st.tasks().get(x).modes().size()) continue; a = Action.start(st.tasks().get(x).id(), m); }
            else a = Action.abort(st.tasks().get(j - 1 - 2 * n).id());
            if (a.type() == ActionType.ABORT && !cur.isRunning(j - 1 - 2 * n)) continue;      // non bien formee
            s.candidates[j] = true;
            s.labeled[j] = step.target != null && step.target[j] > 0;
            int[] val = value(cur, a, proofBudget);
            if (val == null) { s.cls[j] = Cls.ILLEGAL; continue; }
            s.value[j] = val[0];
            if (val[1] == 0) { s.cls[j] = Cls.UNPROVEN; allProven = false; continue; }
            s.vStar = Math.min(s.vStar, val[0]);
        }
        s.proven = allProven; s.feasible = s.vStar != INF;
        for (int j = 0; j < L; j++) {
            if (s.cls[j] != Cls.NONE) continue;
            if (!s.candidates[j]) continue;
            s.cls[j] = s.value[j] == INF ? Cls.DESTR : s.value[j] == s.vStar ? Cls.EQ : Cls.TOL;
        }
        return s;
    }
}
