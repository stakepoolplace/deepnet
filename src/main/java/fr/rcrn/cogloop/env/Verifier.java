package fr.rcrn.cogloop.env;

import java.util.*;

/**
 * Verificateur INDEPENDANT de l'executeur : rejoue un journal d'actions en recalculant tout a partir du scenario (intervalles d'execution,
 * capacite par fenetres, grand livre des stocks, retards par point fixe) sans reutiliser ExecState. Sert a prouver "aucune erreur d'executeur" :
 * chaque acceptation/rejet du journal et l'issue de l'episode doivent coincider avec ce recalcul.
 */
public final class Verifier {
    public record Verdict(List<String> discrepancies, boolean success, int endTime) { public boolean consistent() { return discrepancies.isEmpty(); } }

    private static final class Attempt {
        final String task; final int mode, start; int abort = Integer.MAX_VALUE;
        Attempt(String t, int m, int s) { task = t; mode = m; start = s; }
    }

    private final Scenario sc; private final Statement st;
    private final Map<String, TaskSpec> tasks = new HashMap<>();
    private final List<Attempt> attempts = new ArrayList<>();

    private Verifier(Scenario sc) { this.sc = sc; this.st = sc.statement; for (TaskSpec t : st.tasks()) tasks.put(t.id(), t); }

    public static Verdict verify(Scenario sc, List<EpisodeResult.LogEntry> log, boolean expectedSuccess, int expectedFinish, boolean ended) {
        return new Verifier(sc).run(log, expectedSuccess, expectedFinish, ended);
    }

    // ---- quantites recalculees ----
    private int finishOf(Attempt a) {
        int dur = tasks.get(a.task).modes().get(a.mode).duration();
        int f = a.start + dur;
        while (true) {
            int d = 0;
            for (Event e : sc.script) if (e.type == EventType.TASK_DELAYED && e.task.equals(a.task) && e.time < f) d += e.duration;
            int nf = a.start + dur + d;
            if (nf == f) return f;
            f = nf;
        }
    }
    /** Fin effective : completion, abandon volontaire ou annulation. */
    private int endOf(Attempt a) {
        int f = finishOf(a);
        int end = Math.min(f, a.abort);
        for (Event e : sc.script) if (e.type == EventType.TASK_CANCELLED && e.task.equals(a.task) && e.time >= a.start && e.time < end) end = e.time;
        return end;
    }
    private boolean completed(Attempt a, int t) { return endOf(a) == finishOf(a) && finishOf(a) <= t; }
    private boolean completedTask(String x, int t) { for (Attempt a : attempts) if (a.task.equals(x) && completed(a, t)) return true; return false; }
    private boolean voidTask(String x, int t) {
        for (Event e : sc.script) if (e.type == EventType.TASK_CANCELLED && e.task.equals(x) && e.time <= t && !completedTask(x, e.time)) return true;
        return false;
    }
    private boolean active(Attempt a, int t) { return a.start <= t && t < endOf(a); }
    private int capAt(int r, int t) {
        String id = st.resources().get(r).id(); int c = st.resources().get(r).capacity();
        for (Event e : sc.script) if (e.type == EventType.RESOURCE_DOWN && e.resource.equals(id) && e.time <= t && t < e.time + e.duration) c = e.amount;
        return c;
    }
    private int usageAt(int r, int t) {
        int u = 0;
        for (Attempt a : attempts) if (active(a, t)) u += tasks.get(a.task).modes().get(a.mode).demand()[r];
        return u;
    }
    private boolean overcommitted(int t) { for (int r = 0; r < st.resources().size(); r++) if (usageAt(r, t) > capAt(r, t)) return true; return false; }
    private int stockAt(int s, int t) {
        int v = st.stocks().get(s).initial();
        for (Attempt a : attempts) {
            TaskSpec ts = tasks.get(a.task);
            if (a.start <= t) v -= ts.consumes()[s];
            if (completed(a, t)) v += ts.produces()[s];
        }
        return v;
    }
    private Set<String> goalAt(int t) {
        Set<String> g = new LinkedHashSet<>(st.goal());
        for (Event e : sc.script) if (e.type == EventType.GOAL_CHANGE && e.time <= t) { g.addAll(e.add); g.removeAll(e.drop); }
        g.removeIf(x -> voidTask(x, t));
        return g;
    }
    private int deadlineAt(int t) {
        int d = st.deadline();
        for (Event e : sc.script) if (e.type == EventType.GOAL_CHANGE && e.time <= t && e.newDeadline >= 0) d = e.newDeadline;
        return d;
    }
    /** 0 en cours, 1 succes, 2 echec (issue du tick t). */
    private int terminal(int t) {
        boolean ok = true;
        for (String x : goalAt(t)) if (!completedTask(x, t)) { ok = false; break; }
        int lastScript = 0;
        for (Event e : sc.script) lastScript = Math.max(lastScript, e.time);
        if (ok && t >= lastScript) return t <= deadlineAt(t) ? 1 : 2;
        return t > deadlineAt(t) ? 2 : 0;
    }
    private Attempt activeAttempt(String x, int t) { for (Attempt a : attempts) if (a.task.equals(x) && active(a, t)) return a; return null; }

    private String predictStart(String x, int mode, int t) {
        TaskSpec ts = tasks.get(x);
        if (ts == null) return "UNKNOWN_TASK";
        if (completedTask(x, t)) return "ALREADY_DONE";
        if (voidTask(x, t)) return "VOIDED";
        if (activeAttempt(x, t) != null) return "ALREADY_RUNNING";
        if (overcommitted(t)) return "OVERCOMMITTED";
        for (String p : ts.prerequisites()) if (!completedTask(p, t) && !voidTask(p, t)) return "PREREQ_MISSING";
        if (mode < 0 || mode >= ts.modes().size()) return "BAD_MODE";
        int[] d = ts.modes().get(mode).demand();
        for (int r = 0; r < d.length; r++) if (usageAt(r, t) + d[r] > capAt(r, t)) return "CAPACITY";
        for (int s = 0; s < st.stocks().size(); s++) if (stockAt(s, t) < ts.consumes()[s]) return "STOCK";
        return null;
    }

    private Verdict run(List<EpisodeResult.LogEntry> log, boolean expectedSuccess, int expectedFinish, boolean ended) {
        List<String> bad = new ArrayList<>();
        int t = 0, lastT = 0;
        for (int i = 0; i < log.size(); i++) {
            EpisodeResult.LogEntry e = log.get(i);
            if (e.time() != t) bad.add("entree " + i + " : temps " + e.time() + " != " + t);
            Action a = e.action();
            String pred;
            switch (a.type()) {
                case START -> { pred = predictStart(a.task(), a.mode(), t); if (pred == null && e.accepted()) attempts.add(new Attempt(a.task(), a.mode(), t)); }
                case ABORT -> {
                    Attempt at = tasks.containsKey(a.task()) ? activeAttempt(a.task(), t) : null;
                    pred = at == null ? (tasks.containsKey(a.task()) ? "NOT_RUNNING" : "UNKNOWN_TASK") : null;
                    if (pred == null && e.accepted()) at.abort = t;
                }
                default -> { pred = overcommitted(t) ? "OVERCOMMITTED" : null; if (pred == null && e.accepted()) t++; }
            }
            if ((pred == null) != e.accepted()) bad.add("entree " + i + " (" + a + " @" + e.time() + ") : executeur " + (e.accepted() ? "accepte" : "rejette " + e.reason()) + ", recalcul " + (pred == null ? "valide" : pred));
            else if (pred != null && !pred.equals(e.reason())) bad.add("entree " + i + " : motif " + e.reason() + " != " + pred);
            lastT = t;
        }
        if (ended) {
            for (int tt = 0; tt < lastT; tt++) if (terminal(tt) != 0) bad.add("fin anticipee non detectee au tick " + tt);
            int term = terminal(lastT);
            if (term == 0) bad.add("episode termine alors que le recalcul le dit en cours");
            else {
                boolean succ = term == 1;
                if (succ != expectedSuccess) bad.add("issue : executeur " + expectedSuccess + ", recalcul " + succ);
                if (lastT != expectedFinish) bad.add("temps final : executeur " + expectedFinish + ", recalcul " + lastT);
            }
            return new Verdict(bad, term == 1, lastT);
        }
        return new Verdict(bad, false, lastT);
    }
}
