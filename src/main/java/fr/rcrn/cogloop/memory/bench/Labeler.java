package fr.rcrn.cogloop.memory.bench;

import fr.rcrn.cogloop.env.*;

/**
 * Consequence observee d'une decision = REGRET : temps de fin optimal EN LIGNE apres l'action - temps de fin optimal en ligne avant l'action
 * (ExactSolver.solveOnline : futur non annonce inconnu ; le WAIT applique les evenements reels du tick). Clippe a R ; infaisable -> R.
 * Renvoie -1 si une resolution est tronquee (episode a ecarter).
 */
public final class Labeler {
    private Labeler() {}
    public static final int R = 8;
    public static final long BUDGET = 30_000;

    /** null si tronque ; sinon temps de fin optimal en ligne (-1 si aucun plan n'atteint l'echeance). */
    public static Integer finishOf(ExecState s) {
        if (s.outcome() == ExecState.Outcome.SUCCESS) return s.finishTime();
        if (s.outcome() == ExecState.Outcome.FAILED) return -1;
        ExactSolver.Result r = ExactSolver.solveOnline(s, BUDGET);
        if (r.truncated) return null;
        return r.found ? r.finish : -1;
    }

    public static Integer bestBefore(ExecState s) { return finishOf(s); }

    /** Regret brut dans 0..R, ou -1 si non etiquetable (tronque / action rejetee / etat de reference infaisable). */
    public static int regret(ExecState before, Integer bestBefore, Action a) {
        if (bestBefore == null || bestBefore < 0) return -1;
        ExecState after = before.copy();
        if (!after.apply(a).valid()) return -1;
        Integer f = finishOf(after);
        if (f == null) return -1;
        if (f < 0) return R;
        return Math.max(0, Math.min(R, f - bestBefore));
    }
}
