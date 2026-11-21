package fr.rcrn.cogloop.env;

import java.util.*;

/** Boucle agent/executeur. L'agent ne voit jamais le Scenario (futur cache). */
public final class Episode {
    private Episode() {}

    public static EpisodeResult run(Scenario sc, String instanceId, Agent agent, long agentSeed, Renderer.Paraphrases para, long renderSeed) {
        ExecState state = ExecState.initial(sc);
        List<Event> pending = state.beginTick();
        agent.begin(sc.statement, agentSeed);
        int n = sc.statement.tasks().size();
        int maxPerTick = 4 * n + 8, maxSteps = 200 * (sc.maxDeadline() + 2) + 1000;
        int steps = 0, starts = 0, aborts = 0, waits = 0, rejected = 0, inTick = 0, consecRej = 0;
        boolean newTick = true, stuck = false;
        List<EpisodeResult.LogEntry> log = new ArrayList<>();
        while (state.outcome() == ExecState.Outcome.ONGOING) {
            if (++steps > maxSteps || consecRej > 20) { stuck = true; break; }
            Observation obs = new Observation(state.t, newTick, pending, state.view(), state::legalActions, para, renderSeed);
            Action a = agent.act(obs);
            if (a == null) a = Action.WAIT;
            if (inTick >= maxPerTick && a.type() != ActionType.WAIT) a = Action.WAIT;
            int tBefore = state.t;
            ExecState.StepResult r = state.apply(a);
            log.add(new EpisodeResult.LogEntry(tBefore, a, r.valid(), r.reason()));
            pending = r.events();
            newTick = false;
            if (r.valid()) {
                consecRej = 0;
                switch (a.type()) {
                    case START -> { starts++; inTick++; }
                    case ABORT -> { aborts++; inTick++; }
                    case WAIT -> { waits++; inTick = 0; newTick = true; }
                }
            } else { rejected++; consecRej++; inTick++; }
        }
        boolean success = state.outcome() == ExecState.Outcome.SUCCESS;
        String status = stuck ? "STUCK" : state.outcome().name();
        return new EpisodeResult(instanceId, agent.name(), agentSeed, status, success, state.finishTime(), state.deadline(), steps, starts, aborts, waits,
                rejected, agent.evaluations(), sc.hasInterruption(), sc.hasGoalChange(), log);
    }
}
