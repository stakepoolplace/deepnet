package fr.rcrn.cogloop.env;

import static org.junit.jupiter.api.Assertions.*;

import java.util.*;
import org.junit.jupiter.api.Test;

public class OracleTest {
    /** Force brute : espace d'actions COMPLET (START/ABORT quelconques, WAIT), BFS par couches de temps, sans heuristique ni borne. */
    static int bruteForce(Scenario sc, int maxT) {
        ExecState init = ExecState.initial(sc); init.beginTick();
        List<ExecState> layer = new ArrayList<>(List.of(init));
        for (int t = 0; t <= maxT; t++) {
            Map<String, ExecState> seen = new LinkedHashMap<>();
            Deque<ExecState> q = new ArrayDeque<>(layer);
            for (ExecState s : layer) seen.put(s.key(), s);
            List<ExecState> next = new ArrayList<>();
            while (!q.isEmpty()) {
                ExecState s = q.poll();
                if (s.outcome() == ExecState.Outcome.SUCCESS) return s.finishTime();
                if (s.outcome() == ExecState.Outcome.FAILED) continue;
                for (Action a : s.legalActions()) {
                    ExecState c = s.copy();
                    if (a.type() == ActionType.WAIT) { c.waitTick(); next.add(c); }
                    else { c.apply(a); if (seen.putIfAbsent(c.key(), c) == null) q.add(c); }
                }
            }
            Map<String, ExecState> dedup = new LinkedHashMap<>();
            for (ExecState s : next) dedup.putIfAbsent(s.key(), s);
            layer = new ArrayList<>(dedup.values());
            if (layer.isEmpty()) return -1;
        }
        return -1;
    }

    @Test void optimumEgalForceBruteSurPetitesInstances() {
        int n = 0;
        for (Instance in : EnvTestSupport.sample(Split.VALIDATION, 14, 4, 4, 77, Family.CHAIN_FORK, Family.DIAMOND, Family.LAYERED)) {
            if (in.scenario.statement.tasks().size() > 8) continue;
            int bf = bruteForce(in.scenario, in.optimum + 2);
            assertEquals(in.optimum, bf, in.id + " : solveur vs force brute (espace d'actions complet)");
            n++;
        }
        assertTrue(n >= 4, "au moins 4 petites instances verifiees : " + n);
    }

    @Test void planOracleRejouableEtOptimal() {
        for (Instance in : EnvTestSupport.sample(Split.TRAIN, 10, 5, 9, 31)) {
            ExactSolver.Result r = ExactSolver.solveHindsight(in.scenario, 3_000_000);
            assertTrue(r.found && r.proven);
            Plans.Replay rep = Plans.replay(in.scenario, r.plan);
            assertEquals(ExecState.Outcome.SUCCESS, rep.outcome());
            assertEquals(r.finish, rep.finish());
            assertEquals(0, rep.rejected());
            assertEquals(in.optimum, r.finish);
        }
    }

    @Test void budgetRespecteEtEvaluationsComptees() {
        Instance in = EnvTestSupport.sample(Split.VALIDATION, 1, 10, 11, 5).get(0);
        ExecState s = ExecState.initial(in.scenario); s.beginTick();
        ExactSolver.Result r = ExactSolver.solveOnline(s, 60);
        assertTrue(r.evaluations <= 60 + 40, "budget (depassement borne a une expansion) : " + r.evaluations);
        ExactSolver.Result full = ExactSolver.solveOnline(s, 5_000_000);
        assertTrue(full.proven);
        if (r.found) assertTrue(r.finish >= full.finish, "un budget reduit ne bat jamais l'optimum");
    }
}
