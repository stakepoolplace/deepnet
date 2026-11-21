package fr.rcrn.cogloop.bridge;

import fr.rcrn.cogloop.env.Action;
import fr.rcrn.cogloop.env.Event;
import fr.rcrn.cogloop.env.EventType;
import fr.rcrn.cogloop.state.Proposition;

import java.util.*;

/**
 * Codec REVERSIBLE evenement d'environnement <-> proposition [sujet, predicat, objet] de {@code CognitiveState}.
 * Les faits sont des evenements horodates, jamais des « statuts mutables » : un fait observe n'est jamais modifie ni
 * contredit (aucun predicat fonctionnel), l'etat courant (en cours, termine...) se RECONSTRUIT en rejouant les faits
 * (voir {@link StateReader}). L'objet porte un numero de sequence {@code n} pour que deux evenements par ailleurs identiques
 * restent deux faits distincts (la corroboration de CognitiveState fusionnerait sinon les doublons).
 */
public final class EventCodec {
    private EventCodec() { }

    public static final String P_STARTED = "started", P_COMPLETED = "completed", P_ABORTED = "aborted", P_CANCELLED = "cancelled", P_DELAYED = "delayed",
            P_DOWN = "down", P_UP = "up", P_GOAL = "changed", P_REJECTED = "rejected";
    public static final String SUBJ_GOAL = "goal", SUBJ_NONE = "-";

    public static Proposition encode(Event e, int seq) {
        String n = ";n=" + seq;
        return switch (e.type) {
            case TASK_STARTED -> new Proposition(e.task, P_STARTED, "t=" + e.time + ";m=" + e.mode + n);
            case TASK_COMPLETED -> new Proposition(e.task, P_COMPLETED, "t=" + e.time + n);
            case TASK_ABORTED -> new Proposition(e.task, P_ABORTED, "t=" + e.time + ";r=" + e.reason + n);
            case TASK_CANCELLED -> new Proposition(e.task, P_CANCELLED, "t=" + e.time + n);
            case TASK_DELAYED -> new Proposition(e.task, P_DELAYED, "t=" + e.time + ";d=" + e.duration + n);
            case RESOURCE_DOWN -> new Proposition(e.resource, P_DOWN, "t=" + e.time + ";cap=" + e.amount + ";dur=" + e.duration + n);
            case RESOURCE_UP -> new Proposition(e.resource, P_UP, "t=" + e.time + ";cap=" + e.amount + n);
            case GOAL_CHANGE -> new Proposition(SUBJ_GOAL, P_GOAL, "t=" + e.time + ";add=" + String.join(",", e.add) + ";drop=" + String.join(",", e.drop)
                    + ";dl=" + e.newDeadline + n);
            case ACTION_REJECTED -> new Proposition(e.task == null ? SUBJ_NONE : e.task, P_REJECTED,
                    "t=" + e.time + ";r=" + e.reason + ";m=" + e.mode + ";a=" + e.action.replace(';', ',') + n);
        };
    }

    public static Map<String, String> fields(String object) {
        Map<String, String> m = new LinkedHashMap<>();
        for (String kv : object.split(";")) { int i = kv.indexOf('='); if (i > 0) m.put(kv.substring(0, i), kv.substring(i + 1)); }
        return m;
    }

    private static List<String> list(String s) { return s == null || s.isEmpty() ? List.of() : Arrays.asList(s.split(",")); }

    /** Decode une proposition en evenement ; ACTION_REJECTED est restitue avec une action neutre (le tracker l'ignore). */
    public static Event decode(Proposition p) {
        Map<String, String> f = fields(p.object());
        int t = Integer.parseInt(f.get("t"));
        return switch (p.predicate()) {
            case P_STARTED -> Event.taskStarted(t, p.subject(), Integer.parseInt(f.get("m")));
            case P_COMPLETED -> Event.taskCompleted(t, p.subject());
            case P_ABORTED -> Event.taskAborted(t, p.subject(), f.get("r"));
            case P_CANCELLED -> Event.taskCancelled(t, p.subject());
            case P_DELAYED -> Event.taskDelayed(t, p.subject(), Integer.parseInt(f.get("d")));
            case P_DOWN -> Event.resourceDown(t, p.subject(), Integer.parseInt(f.get("cap")), Integer.parseInt(f.get("dur")));
            case P_UP -> Event.resourceUp(t, p.subject(), Integer.parseInt(f.get("cap")));
            case P_GOAL -> Event.goalChange(t, list(f.get("add")), list(f.get("drop")), Integer.parseInt(f.get("dl")));
            case P_REJECTED -> Event.rejected(t, f.get("r"), Action.WAIT);
            default -> throw new IllegalArgumentException("predicat inconnu " + p.predicate());
        };
    }

    public static int sequence(Proposition p) { return Integer.parseInt(fields(p.object()).get("n")); }
    public static boolean isEventFact(Proposition p) { return fields(p.object()).containsKey("n"); }
    public static EventType typeOf(String predicate) {
        return switch (predicate) {
            case P_STARTED -> EventType.TASK_STARTED; case P_COMPLETED -> EventType.TASK_COMPLETED; case P_ABORTED -> EventType.TASK_ABORTED;
            case P_CANCELLED -> EventType.TASK_CANCELLED; case P_DELAYED -> EventType.TASK_DELAYED; case P_DOWN -> EventType.RESOURCE_DOWN;
            case P_UP -> EventType.RESOURCE_UP; case P_GOAL -> EventType.GOAL_CHANGE; case P_REJECTED -> EventType.ACTION_REJECTED;
            default -> throw new IllegalArgumentException(predicate);
        };
    }
}
