package fr.rcrn.cogloop.env.agent;

import fr.rcrn.cogloop.env.*;
import java.util.*;

/** Utilitaires partages par les controles heuristiques (calculs sur l'enonce + l'etat courant ; aucune information cachee). */
public final class Needs {
    private Needs() {}

    /** Taches a faire pour l'objectif courant : fermeture par prerequis non termines/non void. */
    public static Set<String> needed(Statement st, StateView v) {
        Set<String> need = new LinkedHashSet<>();
        ArrayDeque<String> q = new ArrayDeque<>(v.goal());
        while (!q.isEmpty()) {
            String x = q.poll();
            if (v.isDone(x) || v.isVoid(x) || !need.add(x)) continue;
            for (String p : st.tasks().get(st.taskIndex(x)).prerequisites()) q.add(p);
        }
        return need;
    }

    /** Raison de rejet d'un START (reimplemente a partir de la vue : null si valide). */
    public static String startRejection(Statement st, StateView v, String task, int mode) {
        if (v.isDone(task)) return "ALREADY_DONE";
        if (v.isVoid(task)) return "VOIDED";
        if (v.runningOf(task) != null) return "ALREADY_RUNNING";
        if (v.overcommitted()) return "OVERCOMMITTED";
        TaskSpec ts = st.tasks().get(st.taskIndex(task));
        for (String p : ts.prerequisites()) if (!v.isDone(p) && !v.isVoid(p)) return "PREREQ_MISSING";
        Mode m = ts.modes().get(mode);
        for (int r = 0; r < st.resources().size(); r++) {
            String id = st.resources().get(r).id();
            if (v.usage().get(id) + m.demand()[r] > v.capacity().get(id)) return "CAPACITY";
        }
        for (int s = 0; s < st.stocks().size(); s++) if (v.stock().get(st.stocks().get(s).id()) < ts.consumes()[s]) return "STOCK";
        return null;
    }
}
