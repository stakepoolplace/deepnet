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

    public static void label(Statement st, StateView v, StepBuilder sb, Step step, long budget) {
        ExecState cur = ExecState.fromView(st, v);
        int n = st.tasks().size();
        double[] ready = new double[2 * n];
        for (int i = 0; i < n; i++) for (int m = 0; m < st.tasks().get(i).modes().size(); m++) ready[2 * i + m] = cur.startRejection(i, m) == null ? 1 : 0;
        step.ready = ready;
        ExactSolver.Result r = ExactSolver.solveOnline(cur, budget);
        step.teacherFound = r.found;
        if (!r.found) { step.target = null; return; }
        List<Integer> idx = new ArrayList<>();
        for (ExactSolver.Timed t : r.plan) if (t.time() == v.time()) idx.add(sb.encode(t.action()));
        double[] tg = new double[step.logits()];
        if (idx.isEmpty()) tg[0] = 1;
        else for (int j : idx) tg[j] += 1.0 / idx.size();
        step.target = tg;
    }

    /** Distribution cible depuis une vue (eventuellement contrefactuelle) ; null si le solveur ne trouve aucun plan. */
    public static double[] targets(Statement st, StateView v, StepBuilder enc, long budget) {
        ExactSolver.Result r = ExactSolver.solveOnline(ExecState.fromView(st, v), budget);
        if (!r.found) return null;
        double[] tg = new double[1 + 3 * st.tasks().size()];
        List<Integer> idx = new ArrayList<>();
        for (ExactSolver.Timed t : r.plan) if (t.time() == v.time()) idx.add(enc.encode(t.action()));
        if (idx.isEmpty()) tg[0] = 1; else for (int j : idx) tg[j] += 1.0 / idx.size();
        return tg;
    }

    /** Premiere action de l'etiquette (deterministe) : sert de politique experte pour la collecte. */
    public static int firstAction(Step step) {
        for (int j = 0; j < step.target.length; j++) if (step.target[j] > 0) return j;
        return 0;
    }
}
