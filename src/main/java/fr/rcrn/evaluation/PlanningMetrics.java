package fr.rcrn.evaluation;

import fr.rcrn.world.*;

import java.util.List;
import java.util.function.BiFunction;

/**
 * Évaluation d'un planificateur par déroulement : à chaque pas le modèle propose UNE action (parmi toutes les actions
 * instanciées) ; le VALIDATEUR (simulateur) vérifie ses préconditions. Un plan est valide si toutes les actions
 * proposées sont exécutables ; il réussit si le but est atteint.
 */
public final class PlanningMetrics {
    private PlanningMetrics() { }

    public static final class Result {
        public int n, valid, success, stepsTotal, validSteps;
        public double avgOptimalRatio;
        public boolean[] successFlags;
        public double validityRate() { return n == 0 ? 0 : (double) valid / n; }
        public double successRate() { return n == 0 ? 0 : (double) success / n; }
        public double stepValidity() { return stepsTotal == 0 ? 0 : (double) validSteps / stepsTotal; }
        @Override public String toString() {
            double[] ci = EvaluationMetrics.wilson(success, n);
            return String.format("n=%d plan valide=%.1f%% but atteint=%.1f%% (IC95 %.1f–%.1f) pas valides=%.1f%%", n, 100 * validityRate(),
                    100 * successRate(), 100 * ci[0], 100 * ci[1], 100 * stepValidity());
        }
    }

    /** `policy` reçoit (scénario, état) et retourne l'action choisie (ou null si le modèle ne produit pas d'action instanciée). */
    public static Result rollout(List<PlanningScenario> scenarios, BiFunction<PlanningScenario, WorldState, GroundAction> policy) {
        Result r = new Result();
        r.n = scenarios.size();
        r.successFlags = new boolean[r.n];
        double ratio = 0;
        for (int i = 0; i < r.n; i++) {
            PlanningScenario sc = scenarios.get(i);
            WorldState st = sc.initial;
            boolean allValid = true;
            int steps = 0, limit = Math.min(12, sc.optimalLength * 2 + 2);
            while (!WorldSimulator.goalReached(st, sc.goal) && steps < limit) {
                fr.rcrn.neural.ad.Tape.reset();
                GroundAction a = policy.apply(sc, st);
                steps++;
                r.stepsTotal++;
                if (a == null || !WorldSimulator.applicable(st, a)) { allValid = false; break; }
                r.validSteps++;
                st = WorldSimulator.apply(st, a);
            }
            boolean ok = WorldSimulator.goalReached(st, sc.goal);
            if (allValid) r.valid++;
            if (ok && allValid) { r.success++; r.successFlags[i] = true; ratio += (double) sc.optimalLength / Math.max(1, steps); }
        }
        r.avgOptimalRatio = r.success == 0 ? 0 : ratio / r.success;
        fr.rcrn.neural.ad.Tape.reset();
        return r;
    }
}
