package fr.rcrn.cogloop.ctrl;

import fr.rcrn.cogloop.bridge.EventBridge;
import fr.rcrn.cogloop.bridge.StateReader;
import fr.rcrn.cogloop.env.*;
import fr.rcrn.cogloop.state.CognitiveState;

import java.util.*;

/**
 * Observation (aveugle : temps, nouveau tick, evenements) -> {@link Step}. Pont d'evenements -> CognitiveState -> StateReader : le
 * controleur ne lit JAMAIS {@code Observation.state()} ni {@code legalActions()}.
 * Masque : START(i,m) si le mode m existe ; ABORT(i) si i est en cours (fait observe) ; WAIT. Plus une memoire de rejets observes :
 * une action rejetee est masquee jusqu'au prochain changement d'etat observe (autre evenement ou nouveau tick) — infrastructure
 * anti-boucle, sans information sur la cause du rejet.
 */
public final class StepBuilder {
    private final Statement st;
    private final boolean useGoal;
    private final EventBridge bridge;
    private final StateReader reader;
    private final int n;
    private final double[][] staticF;
    private final int[][] preds, succs;
    private final Set<Integer> rejected = new HashSet<>();   // indices de logits rejetes depuis le dernier changement d'etat
    private Action last = null;
    private boolean lastRejectedFlag = false;
    private boolean first = true;

    public StepBuilder(Statement st, boolean useGoal) {
        this.st = st; this.useGoal = useGoal; this.n = st.tasks().size();
        this.bridge = new EventBridge(st);
        this.reader = new StateReader(st);
        staticF = new double[n][13];
        preds = new int[n][]; succs = new int[n][];
        List<List<Integer>> sl = new ArrayList<>(); for (int i = 0; i < n; i++) sl.add(new ArrayList<>());
        for (int i = 0; i < n; i++) {
            TaskSpec t = st.tasks().get(i);
            preds[i] = new int[t.prerequisites().size()];
            for (int j = 0; j < preds[i].length; j++) { preds[i][j] = st.taskIndex(t.prerequisites().get(j)); sl.get(preds[i][j]).add(i); }
            Mode m0 = t.modes().get(0);
            staticF[i][0] = m0.duration() / 4.0;
            for (int r = 0; r < Math.min(3, m0.demand().length); r++) staticF[i][1 + r] = m0.demand()[r] / 2.0;
            if (t.modes().size() > 1) {
                Mode m1 = t.modes().get(1);
                staticF[i][4] = m1.duration() / 4.0;
                for (int r = 0; r < Math.min(3, m1.demand().length); r++) staticF[i][5 + r] = m1.demand()[r] / 2.0;
                staticF[i][8] = 1;
            }
            for (int s = 0; s < Math.min(2, t.consumes().length); s++) { staticF[i][9 + s] = t.consumes()[s] / 2.0; staticF[i][11 + s] = t.produces()[s] / 2.0; }
        }
        for (int i = 0; i < n; i++) succs[i] = sl.get(i).stream().mapToInt(Integer::intValue).toArray();
    }

    public EventBridge bridge() { return bridge; }
    public int tasks() { return n; }

    /** Enregistre l'action effectivement executee (pour le pas suivant). */
    public void record(Action a) { last = a; }

    public Step build(fr.rcrn.cogloop.env.Observation obs) {
        // memoire des rejets : un evenement autre qu'un rejet, ou un nouveau tick, change l'etat observable
        boolean other = obs.newTick;
        for (Event e : obs.events) if (e.type != EventType.ACTION_REJECTED) other = true;
        if (other) rejected.clear();
        lastRejectedFlag = false;
        double[] evc = new double[EventType.values().length];
        for (Event e : obs.events) {
            evc[e.type.ordinal()]++;
            if (e.type == EventType.ACTION_REJECTED) {
                lastRejectedFlag = true;
                int ti = e.task == null ? -1 : st.taskIndex(e.task);
                if (e.action != null && e.action.startsWith("START") && ti >= 0) rejected.add(Step.startIndex(ti, e.mode));
                else if (e.action != null && e.action.startsWith("ABORT") && ti >= 0) rejected.add(1 + 2 * n + ti);
                else if (e.action != null && e.action.startsWith("WAIT")) rejected.add(0);
            }
        }
        bridge.feed(obs);
        StateView v = reader.view(bridge.state(), obs.time);
        List<String> goal = EventBridge.goalTasks(bridge.state());
        Set<String> gs = new HashSet<>(goal);
        double[][] nodes = new double[n][Step.NODE_F];
        boolean[] valid = new boolean[1 + 3 * n];
        valid[0] = !rejected.contains(0);
        for (int i = 0; i < n; i++) {
            TaskSpec t = st.tasks().get(i);
            String id = t.id();
            double[] x = nodes[i];
            x[0] = v.isDone(id) ? 1 : 0;
            x[1] = v.isVoid(id) ? 1 : 0;
            StateView.Running r = v.runningOf(id);
            x[2] = r != null ? 1 : 0;
            x[3] = r != null ? r.remaining() / 4.0 : 0;
            x[4] = useGoal && gs.contains(id) ? 1 : 0;
            Integer d = v.delays().get(id);
            x[5] = d == null ? 0 : d / 3.0;
            x[6] = r != null && r.mode() == 0 ? 1 : 0;
            x[7] = r != null && r.mode() == 1 ? 1 : 0;
            System.arraycopy(staticF[i], 0, x, 8, 13);
            for (int m = 0; m < t.modes().size(); m++) valid[Step.startIndex(i, m)] = !rejected.contains(Step.startIndex(i, m));
            valid[1 + 2 * n + i] = r != null && !rejected.contains(1 + 2 * n + i);
        }
        double[] g = new double[Step.GLOBAL_F];
        int k = 0;
        g[k++] = v.time() / 40.0; g[k++] = v.deadline() / 40.0; g[k++] = Math.max(-2, Math.min(2, (v.deadline() - v.time()) / 40.0));
        for (int r = 0; r < 3; r++) g[k++] = r < st.resources().size() ? v.capacity().get(st.resources().get(r).id()) / 3.0 : 0;
        for (int r = 0; r < 3; r++) g[k++] = r < st.resources().size() ? v.usage().get(st.resources().get(r).id()) / 3.0 : 0;
        for (int r = 0; r < 3; r++) { Integer ra = r < st.resources().size() ? v.restoreAt().get(st.resources().get(r).id()) : null; g[k++] = ra == null ? 0 : (ra - v.time()) / 5.0; }
        for (int s = 0; s < 2; s++) g[k++] = s < st.stocks().size() ? v.stock().get(st.stocks().get(s).id()) / 4.0 : 0;
        g[k++] = v.overcommitted() ? 1 : 0;
        g[k++] = obs.newTick ? 1 : 0;
        for (double c : evc) g[k++] = Math.min(3, c) / 3.0;
        ActionType lt = last == null ? null : last.type();
        g[k++] = lt == ActionType.START ? 1 : 0; g[k++] = lt == ActionType.ABORT ? 1 : 0; g[k++] = lt == ActionType.WAIT ? 1 : 0;
        g[k++] = lastRejectedFlag ? 1 : 0;
        g[k++] = useGoal ? goal.size() / 4.0 : 0;
        if (k != Step.GLOBAL_F) throw new IllegalStateException("GLOBAL_F " + k);
        Step s = new Step(n, nodes, g, preds, succs, valid, first, v.time());
        first = false;
        return s;
    }

    /** Decode l'indice de logit en action (aucune verification de legalite). */
    public Action decode(int idx) {
        if (idx == 0) return Action.WAIT;
        if (idx < 1 + 2 * n) { int j = idx - 1; return Action.start(st.tasks().get(j / 2).id(), j % 2); }
        return Action.abort(st.tasks().get(idx - 1 - 2 * n).id());
    }
    public int encode(Action a) {
        return switch (a.type()) { case WAIT -> 0; case START -> Step.startIndex(st.taskIndex(a.task()), a.mode()); case ABORT -> 1 + 2 * n + st.taskIndex(a.task()); };
    }
}
