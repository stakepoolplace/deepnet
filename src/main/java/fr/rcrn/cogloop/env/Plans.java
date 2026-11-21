package fr.rcrn.cogloop.env;

import java.util.*;

/** Rejoue un plan (liste d'actions datees) sur l'executeur exact ; sert a verifier qu'un plan annonce par le solveur est reellement executable. */
public final class Plans {
    private Plans() {}
    public record Replay(ExecState.Outcome outcome, int finish, int rejected) {}

    public static Replay replay(Scenario sc, List<ExactSolver.Timed> plan) {
        ExecState s = ExecState.initial(sc);
        s.beginTick();
        int idx = 0, rejected = 0, guard = 0;
        while (s.outcome() == ExecState.Outcome.ONGOING && guard++ < 100000) {
            while (idx < plan.size() && plan.get(idx).time() == s.t) {
                if (!s.apply(plan.get(idx).action()).valid()) rejected++;
                idx++;
            }
            if (!s.waitTick().valid()) { rejected++; break; }
        }
        return new Replay(s.outcome(), s.finishTime(), rejected);
    }
}
