package fr.rcrn.cogloop.env;

import java.util.*;

/**
 * Enonce statique fourni aux agents : ressources, stocks, table des taches (avec prerequis), objectif initial, echeance initiale.
 * NE CONTIENT NI plan, NI liste de taches pertinentes, NI ordre, NI distance au but. Contient aussi des taches inutiles.
 */
public final class Statement {
    private final List<ResourceSpec> resources;
    private final List<StockSpec> stocks;
    private final List<TaskSpec> tasks;
    private final List<String> goal;
    private final int deadline;
    private final Map<String, Integer> taskIndex = new HashMap<>();

    public Statement(List<ResourceSpec> resources, List<StockSpec> stocks, List<TaskSpec> tasks, List<String> goal, int deadline) {
        this.resources = List.copyOf(resources);
        this.stocks = List.copyOf(stocks);
        this.tasks = List.copyOf(tasks);
        this.goal = List.copyOf(goal);
        this.deadline = deadline;
        for (int i = 0; i < tasks.size(); i++) {
            if (taskIndex.put(tasks.get(i).id(), i) != null) throw new IllegalArgumentException("id duplique " + tasks.get(i).id());
        }
        for (TaskSpec t : tasks) for (String p : t.prerequisites()) if (!taskIndex.containsKey(p)) throw new IllegalArgumentException("prerequis inconnu " + p);
        for (String g : goal) if (!taskIndex.containsKey(g)) throw new IllegalArgumentException("but inconnu " + g);
    }
    public List<ResourceSpec> resources() { return resources; }
    public List<StockSpec> stocks() { return stocks; }
    public List<TaskSpec> tasks() { return tasks; }
    public List<String> goal() { return goal; }
    public int deadline() { return deadline; }
    public int taskIndex(String id) { Integer i = taskIndex.get(id); return i == null ? -1 : i; }
    public int resourceIndex(String id) { for (int i = 0; i < resources.size(); i++) if (resources.get(i).id().equals(id)) return i; return -1; }
    public int stockIndex(String id) { for (int i = 0; i < stocks.size(); i++) if (stocks.get(i).id().equals(id)) return i; return -1; }
    public Statement withDeadline(int d) { return new Statement(resources, stocks, tasks, goal, d); }
    public Statement withGoal(List<String> g) { return new Statement(resources, stocks, tasks, g, deadline); }
}
