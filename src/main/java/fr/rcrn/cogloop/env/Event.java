package fr.rcrn.cogloop.env;

import java.util.List;
import java.util.Objects;

/**
 * Evenement immuable. Champs utilises selon le type :
 * RESOURCE_DOWN(resource, amount=nouvelle capacite, duration) ; RESOURCE_UP(resource, amount=capacite restauree) ;
 * TASK_CANCELLED(task) ; TASK_DELAYED(task, duration=retard) ; GOAL_CHANGE(add, drop, newDeadline (-1 = inchange)) ;
 * TASK_STARTED(task, mode) ; TASK_COMPLETED(task) ; TASK_ABORTED(task, reason) ; ACTION_REJECTED(reason, task, mode, action).
 */
public final class Event {
    public final int time;
    public final EventType type;
    public final String task, resource, reason, action;
    public final int amount, duration, mode, newDeadline;
    public final List<String> add, drop;

    private Event(int time, EventType type, String task, String resource, int amount, int duration, int mode, List<String> add, List<String> drop,
                  int newDeadline, String reason, String action) {
        this.time = time; this.type = type; this.task = task; this.resource = resource; this.amount = amount; this.duration = duration;
        this.mode = mode; this.add = add == null ? List.of() : List.copyOf(add); this.drop = drop == null ? List.of() : List.copyOf(drop);
        this.newDeadline = newDeadline; this.reason = reason; this.action = action;
    }
    public static Event resourceDown(int t, String r, int cap, int duration) { return new Event(t, EventType.RESOURCE_DOWN, null, r, cap, duration, -1, null, null, -1, null, null); }
    public static Event resourceUp(int t, String r, int cap) { return new Event(t, EventType.RESOURCE_UP, null, r, cap, 0, -1, null, null, -1, null, null); }
    public static Event taskCancelled(int t, String x) { return new Event(t, EventType.TASK_CANCELLED, x, null, 0, 0, -1, null, null, -1, null, null); }
    public static Event taskDelayed(int t, String x, int extra) { return new Event(t, EventType.TASK_DELAYED, x, null, 0, extra, -1, null, null, -1, null, null); }
    public static Event goalChange(int t, List<String> add, List<String> drop, int newDeadline) { return new Event(t, EventType.GOAL_CHANGE, null, null, 0, 0, -1, add, drop, newDeadline, null, null); }
    public static Event taskStarted(int t, String x, int mode) { return new Event(t, EventType.TASK_STARTED, x, null, 0, 0, mode, null, null, -1, null, null); }
    public static Event taskCompleted(int t, String x) { return new Event(t, EventType.TASK_COMPLETED, x, null, 0, 0, -1, null, null, -1, null, null); }
    public static Event taskAborted(int t, String x, String reason) { return new Event(t, EventType.TASK_ABORTED, x, null, 0, 0, -1, null, null, -1, reason, null); }
    public static Event rejected(int t, String reason, Action a) { return new Event(t, EventType.ACTION_REJECTED, a.task(), null, 0, 0, a.mode(), null, null, -1, reason, a.toString()); }

    @Override public boolean equals(Object o) {
        if (!(o instanceof Event e)) return false;
        return time == e.time && type == e.type && Objects.equals(task, e.task) && Objects.equals(resource, e.resource) && amount == e.amount
                && duration == e.duration && mode == e.mode && add.equals(e.add) && drop.equals(e.drop) && newDeadline == e.newDeadline
                && Objects.equals(reason, e.reason) && Objects.equals(action, e.action);
    }
    @Override public int hashCode() { return Objects.hash(time, type, task, resource, amount, duration, mode, add, drop, newDeadline, reason, action); }
    @Override public String toString() { return Renderer.structured(this); }
}
