package fr.rcrn.cogloop.env.agent;

import fr.rcrn.cogloop.env.*;
import java.util.*;

/**
 * Controle (b) : glouton local sans anticipation. A chaque decision : (1) abandonne une tache inutile ou, en cas de surcharge, la tache en
 * cours de plus longue duree restante ; (2) demarre la tache necessaire demarrable de plus longue duree (mode faisable le plus court) ;
 * en cas de manque de stock, demarre un producteur faisable ; (3) sinon attend. Il calcule la fermeture de l'objectif (comme tout controle
 * non apprenant) mais ne planifie pas.
 */
public final class GreedyAgent implements Agent {
    private Statement st;
    @Override public String name() { return "GREEDY_LOCAL"; }
    @Override public void begin(Statement s, long seed) { st = s; }

    @Override public Action act(Observation obs) { return decide(st, obs.state()); }

    public static Action decide(Statement st, StateView v) {
        Set<String> need = Needs.needed(st, v);
        for (StateView.Running r : v.running()) {
            TaskSpec rt = st.tasks().get(st.taskIndex(r.task()));
            boolean producer = Arrays.stream(rt.produces()).anyMatch(q -> q > 0);
            if (!need.contains(r.task()) && !producer) return Action.abort(r.task());
        }
        if (v.overcommitted()) {
            StateView.Running worst = null;
            for (StateView.Running r : v.running()) if (worst == null || r.remaining() > worst.remaining()) worst = r;
            return Action.abort(worst.task());
        }
        List<String> cand = new ArrayList<>(need);
        cand.sort(Comparator.comparingInt((String x) -> -st.tasks().get(st.taskIndex(x)).modes().stream().mapToInt(Mode::duration).min().getAsInt()).thenComparing(x -> x));
        for (String x : cand) {
            Action a = bestStart(st, v, x);
            if (a != null) return a;
        }
        // manque de stock : producteur faisable
        for (String x : cand) {
            if (v.runningOf(x) != null) continue;
            TaskSpec ts = st.tasks().get(st.taskIndex(x));
            boolean prereqOk = true; for (String p : ts.prerequisites()) if (!v.isDone(p) && !v.isVoid(p)) prereqOk = false;
            if (!prereqOk) continue;
            for (int s = 0; s < st.stocks().size(); s++) {
                if (ts.consumes()[s] > v.stock().get(st.stocks().get(s).id())) {
                    for (TaskSpec pr : st.tasks()) {
                        if (pr.produces()[s] <= 0 || v.isDone(pr.id()) || v.isVoid(pr.id())) continue;
                        Action a = bestStart(st, v, pr.id());
                        if (a != null) return a;
                    }
                }
            }
        }
        return Action.WAIT;
    }

    static Action bestStart(Statement st, StateView v, String x) {
        TaskSpec ts = st.tasks().get(st.taskIndex(x));
        int best = -1;
        for (int m = 0; m < ts.modes().size(); m++) {
            if (Needs.startRejection(st, v, x, m) != null) continue;
            if (best < 0 || ts.modes().get(m).duration() < ts.modes().get(best).duration()) best = m;
        }
        return best < 0 ? null : Action.start(x, best);
    }
}
