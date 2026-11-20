package fr.rcrn.world;

import java.util.*;

public final class PlanningScenario {
    public final String domain, tag;
    public final WorldState initial;
    public final List<Fact> goal;
    public final List<String> entities;
    public final List<GroundAction> actions;
    public final int optimalLength;

    public PlanningScenario(String domain, String tag, WorldState initial, List<Fact> goal) {
        this.domain = domain; this.tag = tag; this.initial = initial; this.goal = goal;
        Set<String> ents = new LinkedHashSet<>();
        for (Fact f : initial.facts()) ents.addAll(f.args());
        for (Fact f : goal) ents.addAll(f.args());
        this.entities = new ArrayList<>(ents);
        this.actions = WorldSimulator.groundActions(entities);
        List<GroundAction> plan = WorldSimulator.shortestPlan(initial, goal, actions, 12);
        this.optimalLength = plan == null ? -1 : plan.size();
    }

    public boolean solvable() { return optimalLength >= 0; }

    public List<GroundAction> optimalPlan() { return WorldSimulator.shortestPlan(initial, goal, actions, 12); }
}
