package fr.rcrn.cogloop.env.agent;

import fr.rcrn.cogloop.env.*;
import java.util.*;

/**
 * Controle (c) : recherche explicite exacte avec l'executeur exact a BUDGET BORNE (evaluations de l'executeur, comptees). Replanifie a l'etat
 * courant a chaque evenement exogene ou rejet (futur inconnu : le plan suppose qu'aucun nouvel evenement ne survient). Chaque planification
 * recoit la moitie du budget restant ; budget epuise ou aucun plan trouve : repli sur le glouton local. Le budget total est une borne dure
 * sur les evaluations du solveur.
 */
public final class SearchAgent implements Agent {
    private final long budget;
    private Statement st;
    private long used;
    private ArrayDeque<ExactSolver.Timed> plan = new ArrayDeque<>();
    private boolean needReplan, planFailed;
    private int replans, fallbacks, planEnd;

    public SearchAgent(long budget) { this.budget = budget; }
    @Override public String name() { return "SEARCH_B" + budget; }
    @Override public void begin(Statement s, long seed) { st = s; used = 0; plan.clear(); needReplan = true; planFailed = false; replans = 0; fallbacks = 0; }
    @Override public long evaluations() { return used; }
    @Override public Map<String, Object> diagnostics() { return Map.of("replans", replans, "fallbackSteps", fallbacks); }

    @Override public Action act(Observation obs) {
        for (Event e : obs.events) if (e.type.exogenous || e.type == EventType.ACTION_REJECTED) { needReplan = true; planFailed = false; }
        long remaining = budget - used;
        if (needReplan && !planFailed && remaining >= 40) {
            needReplan = false;
            ExecState cur = ExecState.fromView(st, obs.state());
            ExactSolver.Result r = ExactSolver.solveOnline(cur, Math.max(40, remaining / 2));
            used += r.evaluations; replans++;
            plan.clear();
            if (r.found) { plan.addAll(r.plan); planEnd = r.finish; } else planFailed = true;
        }
        boolean cannotReplan = budget - used < 40;
        boolean rejectedNow = false;
        for (Event e : obs.events) if (e.type == EventType.ACTION_REJECTED) rejectedNow = true;
        if (cannotReplan && (rejectedNow || obs.state().overcommitted())) { plan.clear(); planFailed = true; }
        if (!planFailed) {
            while (!plan.isEmpty() && plan.peek().time() < obs.time) plan.poll();
            if (!plan.isEmpty() && plan.peek().time() == obs.time) return plan.poll().action();
            if (plan.isEmpty() && obs.time >= planEnd && obs.state().goal().stream().anyMatch(g -> !obs.state().isDone(g)) && budget - used >= 40) { needReplan = true; }
            if (!plan.isEmpty() || obs.time < planEnd) return Action.WAIT;
        }
        fallbacks++;
        return GreedyAgent.decide(st, obs.state());
    }
}
