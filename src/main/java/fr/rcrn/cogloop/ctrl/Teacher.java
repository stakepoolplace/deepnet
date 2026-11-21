package fr.rcrn.cogloop.ctrl;

import fr.rcrn.cogloop.env.*;

import java.util.*;

/**
 * Etiqueteur d'ENTRAINEMENT (jamais utilise a l'inference) : solveur exact EN LIGNE depuis l'etat courant (futur inconnu), budget borne.
 * Cible = distribution uniforme sur les actions du plan exact a l'instant courant (toute action simultanee est un « suivant » acceptable) ;
 * WAIT si le plan n'a aucune action maintenant. Hypotheses = acceptation par l'executeur exact (ExecState.startRejection).
 */
public final class Teacher {
    private Teacher() {}

    /** Etiquette : distribution cible et premiere action EXECUTABLE dans l'ordre du plan (ordre qui compte : abandon avant demarrage). */
    public record Label(double[] target, int first) {}

    private static Label make(ExecState cur, ExactSolver.Result r, Statement st, int time, StepBuilder enc, boolean[] valid) {
        if (!r.found) return null;
        List<Integer> idx = new ArrayList<>();
        for (ExactSolver.Timed t : r.plan) {
            if (t.time() != time) continue;
            Action a = t.action();
            // executable maintenant : un abandon l'est toujours ; un demarrage doit etre accepte par l'executeur (ordre du plan : les abandons precedent)
            if (a.type() == ActionType.START && cur.startRejection(st.taskIndex(a.task()), a.mode()) != null) continue;
            int j = enc.encode(a);
            if (valid != null && !valid[j]) continue;
            idx.add(j);
        }
        double[] tg = new double[1 + 3 * st.tasks().size()];
        if (idx.isEmpty()) { tg[0] = 1; if (valid != null && !valid[0]) return null; return new Label(tg, 0); }
        for (int j : idx) tg[j] += 1.0 / idx.size();
        return new Label(tg, idx.get(0));
    }

    public static void label(Statement st, StateView v, StepBuilder sb, Step step, long budget) {
        ExecState cur = ExecState.fromView(st, v);
        int n = st.tasks().size();
        double[] ready = new double[2 * n];
        for (int i = 0; i < n; i++) for (int m = 0; m < st.tasks().get(i).modes().size(); m++) ready[2 * i + m] = cur.startRejection(i, m) == null ? 1 : 0;
        step.ready = ready;
        ExactSolver.Result r = ExactSolver.solveOnline(cur, budget);
        Label l = make(cur, r, st, v.time(), sb, step.valid);
        step.teacherFound = l != null;
        step.target = l == null ? null : l.target();
        step.expert = l == null ? -1 : l.first();
    }

    /** Distribution cible depuis une vue (eventuellement contrefactuelle) ; null si le solveur ne trouve aucun plan. */
    public static Label labelOf(Statement st, StateView v, StepBuilder enc, long budget) {
        ExecState cur = ExecState.fromView(st, v);
        return make(cur, ExactSolver.solveOnline(cur, budget), st, v.time(), enc, null);
    }

    /** Premiere action de l'etiquette (deterministe) : sert de politique experte pour la collecte. */
    public static int firstAction(Step step) {
        for (int j = 0; j < step.target.length; j++) if (step.target[j] > 0) return j;
        return 0;
    }
}
