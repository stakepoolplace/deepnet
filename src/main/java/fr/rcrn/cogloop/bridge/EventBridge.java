package fr.rcrn.cogloop.bridge;

import fr.rcrn.cogloop.env.Event;
import fr.rcrn.cogloop.env.Statement;
import fr.rcrn.cogloop.state.*;

import java.util.*;

/**
 * Pont cogloop.env -> cogloop.state. Transforme le flux d'evenements d'un episode en contenu de {@link CognitiveState} :
 * <ul>
 *   <li>chaque evenement observe devient un FAIT horodate (source OBSERVATION « env ») ; une action rejetee est aussi un fait observe ;</li>
 *   <li>l'objectif courant est le but actif ({@code setGoal}, verbe « complete », cible = taches de l'objectif triees) ; un
 *       {@code GOAL_CHANGE} REMPLACE le but actif et ne retire AUCUN fait (la connaissance valide survit) ;</li>
 *   <li>une baisse de capacite ({@code RESOURCE_DOWN}) est une CONTRAINTE active, retiree a {@code RESOURCE_UP} ;</li>
 *   <li>l'echeance courante est tenue a jour dans le pont (fait « goal changed ... dl=»).</li>
 * </ul>
 * Le pont n'a aucune strategie : il n'utilise ni {@code Observation.state()} ni {@code legalActions()} (seulement {@code time}, {@code newTick}
 * et {@code events}). L'enonce ne sert qu'a l'objectif initial et a l'echeance initiale.
 */
public final class EventBridge {
    public static final String SOURCE = "env";
    private final Statement statement;
    private final CognitiveState state;
    private final Set<String> goal = new TreeSet<>();
    private final Set<String> voided = new HashSet<>();
    private int seq = 0, time = 0, deadline, goalChanges = 0, interruptions = 0;

    public EventBridge(Statement st, CognitiveState.Limits limits) {
        this.statement = st;
        this.state = new CognitiveState(Set.of(), limits, null);
        goal.addAll(st.goal());
        deadline = st.deadline();
        publishGoal();
    }
    public EventBridge(Statement st) { this(st, CognitiveState.Limits.defaults()); }

    private void publishGoal() { state.setGoal(GoalSpec.of("complete", String.join(",", goal))); }

    /** Integre UNE observation (a appeler exactement une fois par observation). */
    public void feed(fr.rcrn.cogloop.env.Observation obs) { feed(obs.time, obs.events); }

    public void feed(int time, List<Event> events) {
        this.time = time;
        for (Event e : events) {
            state.observe(new fr.rcrn.cogloop.state.Observation(EventCodec.encode(e, seq++), SOURCE, null));
            switch (e.type) {
                case RESOURCE_DOWN -> { state.addConstraint(new ConstraintSpec("resource_down", e.resource)); interruptions++; }
                case RESOURCE_UP -> state.removeConstraint(new ConstraintSpec("resource_down", e.resource));
                case TASK_CANCELLED -> { voided.add(e.task); goal.remove(e.task); interruptions++; publishGoalIfChanged(); }
                case TASK_DELAYED -> interruptions++;
                case GOAL_CHANGE -> {
                    goalChanges++;
                    for (String a : e.add) if (!voided.contains(a)) goal.add(a);
                    goal.removeAll(e.drop);
                    if (e.newDeadline >= 0) deadline = e.newDeadline;
                    publishGoal();
                }
                default -> { }
            }
        }
    }
    private void publishGoalIfChanged() {
        GoalSpec g = state.activeGoal();
        String want = String.join(",", goal);
        if (g == null || !g.target().equals(want)) publishGoal();
    }

    public CognitiveState state() { return state; }
    public Statement statement() { return statement; }
    public int time() { return time; }
    public int deadline() { return deadline; }
    public int goalChanges() { return goalChanges; }
    public int interruptions() { return interruptions; }
    /** Taches de l'objectif courant lues dans le BUT ACTIF de l'etat cognitif (et non dans une copie du pont). */
    public static List<String> goalTasks(CognitiveState s) {
        GoalSpec g = s.activeGoal();
        if (g == null || g.target().isEmpty()) return List.of();
        return Arrays.asList(g.target().split(","));
    }
}
