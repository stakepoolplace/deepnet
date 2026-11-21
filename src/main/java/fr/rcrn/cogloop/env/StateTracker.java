package fr.rcrn.cogloop.env;

import java.util.*;

/**
 * Reconstruit l'etat d'execution UNIQUEMENT a partir de l'enonce et du flux d'evenements (temps + evenements de chaque observation).
 * Prouve (test) que le flux est informationnellement suffisant ; utilisable par les agents qui ne veulent pas lire Observation.state().
 */
public final class StateTracker {
    private final Statement st;
    private int time, deadline;
    private final Set<String> done = new LinkedHashSet<>(), voided = new LinkedHashSet<>(), goal = new LinkedHashSet<>();
    private final Map<String, int[]> running = new LinkedHashMap<>();   // tache -> {mode, finish}
    private final Map<String, Integer> stock = new LinkedHashMap<>(), cap = new LinkedHashMap<>(), delays = new LinkedHashMap<>(), restoreAt = new LinkedHashMap<>();

    public StateTracker(Statement st) {
        this.st = st; deadline = st.deadline(); goal.addAll(st.goal());
        for (StockSpec s : st.stocks()) stock.put(s.id(), s.initial());
        for (ResourceSpec r : st.resources()) cap.put(r.id(), r.capacity());
    }

    public void observe(int time, List<Event> events) {
        this.time = time;
        for (Event e : events) {
            switch (e.type) {
                case TASK_STARTED -> {
                    TaskSpec ts = st.tasks().get(st.taskIndex(e.task));
                    running.put(e.task, new int[]{e.mode, e.time + ts.modes().get(e.mode).duration() + delays.getOrDefault(e.task, 0)});
                    for (int s = 0; s < ts.consumes().length; s++) stock.merge(st.stocks().get(s).id(), -ts.consumes()[s], Integer::sum);
                }
                case TASK_COMPLETED -> {
                    running.remove(e.task); done.add(e.task);
                    TaskSpec ts = st.tasks().get(st.taskIndex(e.task));
                    for (int s = 0; s < ts.produces().length; s++) stock.merge(st.stocks().get(s).id(), ts.produces()[s], Integer::sum);
                }
                case TASK_ABORTED -> running.remove(e.task);
                case RESOURCE_DOWN -> { cap.put(e.resource, e.amount); restoreAt.put(e.resource, e.time + e.duration); }
                case RESOURCE_UP -> { cap.put(e.resource, e.amount); restoreAt.remove(e.resource); }
                case TASK_CANCELLED -> { if (!done.contains(e.task) && !voided.contains(e.task)) { running.remove(e.task); voided.add(e.task); goal.remove(e.task); } }
                case TASK_DELAYED -> {
                    if (!done.contains(e.task) && !voided.contains(e.task)) {
                        delays.merge(e.task, e.duration, Integer::sum);
                        int[] r = running.get(e.task); if (r != null) r[1] += e.duration;
                    }
                }
                case GOAL_CHANGE -> {
                    for (String a : e.add) if (!voided.contains(a)) goal.add(a);
                    goal.removeAll(e.drop);
                    if (e.newDeadline >= 0) deadline = e.newDeadline;
                }
                default -> { }
            }
        }
    }

    public StateView view() {
        List<String> dn = new ArrayList<>(), vd = new ArrayList<>(), gl = new ArrayList<>();
        List<StateView.Running> run = new ArrayList<>();
        Map<String, Integer> us = new LinkedHashMap<>();
        for (ResourceSpec r : st.resources()) us.put(r.id(), 0);
        for (TaskSpec t : st.tasks()) {
            if (done.contains(t.id())) dn.add(t.id());
            if (voided.contains(t.id())) vd.add(t.id());
            if (goal.contains(t.id())) gl.add(t.id());
            int[] r = running.get(t.id());
            if (r != null) {
                run.add(new StateView.Running(t.id(), r[0], r[1] - time));
                int[] d = t.modes().get(r[0]).demand();
                for (int k = 0; k < d.length; k++) us.merge(st.resources().get(k).id(), d[k], Integer::sum);
            }
        }
        boolean over = false;
        for (ResourceSpec r : st.resources()) if (us.get(r.id()) > cap.get(r.id())) over = true;
        Map<String, Integer> dl = new LinkedHashMap<>();
        for (TaskSpec t : st.tasks()) { Integer d = delays.get(t.id()); if (d != null && d != 0 && !done.contains(t.id()) && !voided.contains(t.id())) dl.put(t.id(), d); }
        return new StateView(time, deadline, dn, vd, run, new LinkedHashMap<>(stock), new LinkedHashMap<>(cap), us, gl, over, dl, new LinkedHashMap<>(restoreAt));
    }
}
