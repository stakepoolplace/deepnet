package fr.rcrn.cogloop.memory.bench;

import fr.rcrn.cogloop.env.*;
import fr.rcrn.cogloop.env.agent.*;

import java.util.*;

/** Construit le pool de decisions etiquetees a partir de trajectoires d'agents sur des instances. */
public final class Pool {
    private Pool() {}
    public static final int MAX_DECISIONS = 40;
    public static final String SEARCH = "SEARCH_B300", GREEDY = "GREEDY_LOCAL", RANDOM = "RANDOM_VALID";

    public static Agent agent(String source) {
        return switch (source) { case SEARCH -> new SearchAgent(300); case GREEDY -> new GreedyAgent(); case RANDOM -> new RandomValidAgent(); default -> throw new IllegalArgumentException(source); };
    }

    public static List<Decision> build(List<Instance> instances, String source, long seed, boolean setB) {
        List<Decision> out = new ArrayList<>();
        for (int i = 0; i < instances.size(); i++) trajectory(instances.get(i), source, seed * 1_000_003L + i, setB, out);
        return out;
    }

    static void trajectory(Instance in, String source, long agentSeed, boolean setB, List<Decision> out) {
        Scenario sc = in.scenario;
        ExecState st = ExecState.initial(sc);
        List<Event> pending = st.beginTick();
        Agent ag = agent(source);
        ag.begin(sc.statement, agentSeed);
        boolean newTick = true;
        for (int step = 0; step < MAX_DECISIONS && st.outcome() == ExecState.Outcome.ONGOING; step++) {
            Observation obs = new Observation(st.t, newTick, pending, st.view(), st::legalActions, Renderer.Paraphrases.ALL, 0);
            Action a = ag.act(obs);
            if (a == null) a = Action.WAIT;
            Integer best = Labeler.bestBefore(st);
            int regret = Labeler.regret(st, best, a);
            if (regret >= 0) {
                Features.Vec f = Features.of(sc.statement, obs.state(), a, setB);
                out.add(new Decision(source, in.id, step, f.sit(), f.goal(), f.dec(), f.utility(), regret));
            }
            ExecState.StepResult r = st.apply(a);
            pending = r.events();
            newTick = r.valid() && a.type() == ActionType.WAIT;
        }
    }
}
