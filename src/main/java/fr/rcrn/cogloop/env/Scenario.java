package fr.rcrn.cogloop.env;

import java.util.*;

/** Enonce + evenements exogenes planifies (FUTUR CACHE : jamais montre a un agent). */
public final class Scenario {
    public final Statement statement;
    public final List<Event> script;
    public final int lastScriptTime;
    private final Map<Integer, List<Event>> byTime = new HashMap<>();

    public Scenario(Statement statement, List<Event> script) {
        this.statement = statement;
        List<Event> s = new ArrayList<>(script);
        s.sort(Comparator.comparingInt((Event e) -> e.time).thenComparingInt(e -> e.type.order));
        this.script = List.copyOf(s);
        int last = 0;
        for (Event e : this.script) {
            if (!e.type.exogenous) throw new IllegalArgumentException("evenement non exogene dans le scenario");
            last = Math.max(last, e.time);
            byTime.computeIfAbsent(e.time, k -> new ArrayList<>()).add(e);
        }
        this.lastScriptTime = last;
    }
    public List<Event> at(int t) { return byTime.getOrDefault(t, List.of()); }
    public Scenario withoutFuture() { return new Scenario(statement, List.of()); }
    public int maxDeadline() {
        int d = statement.deadline();
        for (Event e : script) if (e.type == EventType.GOAL_CHANGE && e.newDeadline >= 0) d = Math.max(d, e.newDeadline);
        return d;
    }
    public boolean hasInterruption() { return script.stream().anyMatch(e -> e.type.interruption()); }
    public boolean hasGoalChange() { return script.stream().anyMatch(e -> e.type == EventType.GOAL_CHANGE); }
    /** Objectif final (apres tous les changements). */
    public Set<String> finalGoal() {
        Set<String> g = new LinkedHashSet<>(statement.goal());
        for (Event e : script) if (e.type == EventType.GOAL_CHANGE) { g.addAll(e.add); g.removeAll(e.drop); }
        return g;
    }
}
