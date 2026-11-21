package fr.rcrn.cogloop.env;

import java.util.*;

/**
 * Executeur exact (machine a etats deterministe). Il n'a AUCUNE strategie : il applique les regles, accepte ou rejette.
 *
 * Regles (tick t ; ordre : completions, restaurations, evenements scenario [DOWN, CANCEL, DELAY, GOAL], test d'issue, actions) :
 *  - completion : tache en cours dont runFinish == t -> done, ressources liberees, stocks produits ajoutes.
 *  - RESOURCE_UP automatique a t == downUntil. DOWN(r, c, d) : capacite c pendant d ticks (restauree a t+d).
 *  - CANCEL(x) : si non terminee : abandon si en cours, x devient "void" (retiree de l'objectif, prerequis leves).
 *  - DELAY(x, d) : retard cumulatif sur x (si non terminee) ; applique aussi a sa fin si en cours.
 *  - GOAL_CHANGE : objectif = (objectif U add) \ drop ; echeance remplacee si newDeadline >= 0.
 *  - issue : si l'objectif est atteint et t >= dernier evenement scenario : SUCCESS si t <= echeance sinon FAILED ; sinon FAILED si t > echeance.
 *  - START(x,m) valide ssi : non en surcharge, x existe/non terminee/non void/non en cours, prerequis termines ou void, mode valide,
 *    usage+demande <= capacite courante, stocks >= consommation. Effet : consomme, runFinish = t + duree + retard(x).
 *  - ABORT(x) valide ssi en cours ; ni progres ni stock rembourses. WAIT valide ssi pas de surcharge (usage <= capacite).
 */
public final class ExecState {
    public enum Outcome { ONGOING, SUCCESS, FAILED }
    public record StepResult(boolean valid, String reason, List<Event> events) {}

    public final Scenario scenario;
    public final Statement st;
    private final int nT, nR, nS;
    public int t;
    final boolean[] done, voided, inGoal;
    final int[] runMode, runFinish, delay, stock, cap, usage, downUntil;
    int deadline;
    Outcome outcome = Outcome.ONGOING;
    int finishTime = -1;
    EvalCounter counter;
    private final int[][] prereq;

    public static ExecState initial(Scenario sc) { return new ExecState(sc); }

    private ExecState(Scenario sc) {
        this.scenario = sc; this.st = sc.statement;
        nT = st.tasks().size(); nR = st.resources().size(); nS = st.stocks().size();
        done = new boolean[nT]; voided = new boolean[nT]; inGoal = new boolean[nT];
        runMode = new int[nT]; runFinish = new int[nT]; delay = new int[nT];
        Arrays.fill(runMode, -1);
        stock = new int[nS]; cap = new int[nR]; usage = new int[nR]; downUntil = new int[nR];
        for (int i = 0; i < nS; i++) stock[i] = st.stocks().get(i).initial();
        for (int i = 0; i < nR; i++) { cap[i] = st.resources().get(i).capacity(); downUntil[i] = -1; }
        for (String g : st.goal()) inGoal[st.taskIndex(g)] = true;
        deadline = st.deadline();
        prereq = new int[nT][];
        for (int i = 0; i < nT; i++) {
            List<String> p = st.tasks().get(i).prerequisites();
            prereq[i] = new int[p.size()];
            for (int j = 0; j < p.size(); j++) prereq[i][j] = st.taskIndex(p.get(j));
        }
        t = 0;
    }

    private ExecState(ExecState o, Scenario sc) {
        this.scenario = sc; this.st = o.st; nT = o.nT; nR = o.nR; nS = o.nS; prereq = o.prereq;
        t = o.t; done = o.done.clone(); voided = o.voided.clone(); inGoal = o.inGoal.clone();
        runMode = o.runMode.clone(); runFinish = o.runFinish.clone(); delay = o.delay.clone();
        stock = o.stock.clone(); cap = o.cap.clone(); usage = o.usage.clone(); downUntil = o.downUntil.clone();
        deadline = o.deadline; outcome = o.outcome; finishTime = o.finishTime; counter = o.counter;
    }

    /** Reconstruit un etat d'execution a partir d'une vue (planification en ligne : aucun evenement futur). */
    public static ExecState fromView(Statement st, StateView v) {
        ExecState s = new ExecState(new Scenario(st, List.of()));
        s.t = v.time(); s.deadline = v.deadline();
        Arrays.fill(s.inGoal, false);
        for (String g : v.goal()) s.inGoal[st.taskIndex(g)] = true;
        for (String d : v.done()) s.done[st.taskIndex(d)] = true;
        for (String d : v.voided()) s.voided[st.taskIndex(d)] = true;
        for (Map.Entry<String, Integer> e : v.delays().entrySet()) s.delay[st.taskIndex(e.getKey())] = e.getValue();
        for (StateView.Running r : v.running()) {
            int x = st.taskIndex(r.task());
            s.runMode[x] = r.mode(); s.runFinish[x] = v.time() + r.remaining();
            int[] d = st.tasks().get(x).modes().get(r.mode()).demand();
            for (int k = 0; k < s.nR; k++) s.usage[k] += d[k];
        }
        for (int k = 0; k < s.nS; k++) s.stock[k] = v.stock().get(st.stocks().get(k).id());
        for (int k = 0; k < s.nR; k++) {
            String id = st.resources().get(k).id();
            s.cap[k] = v.capacity().get(id);
            Integer ra = v.restoreAt().get(id);
            s.downUntil[k] = ra == null ? -1 : ra;
        }
        return s;
    }

    public ExecState copy() { return new ExecState(this, scenario); }

    /** Copie de planification d'un agent EN LIGNE : futur scenario inconnu (restaurations deja annoncees conservees), evaluations comptees. */
    public ExecState planningCopy(EvalCounter c) {
        ExecState s = new ExecState(this, scenario.withoutFuture());
        s.counter = c;
        return s;
    }
    public ExecState withCounter(EvalCounter c) { ExecState s = copy(); s.counter = c; return s; }

    public Outcome outcome() { return outcome; }
    public int finishTime() { return finishTime; }
    public int deadline() { return deadline; }
    public boolean isDone(int x) { return done[x]; }
    public boolean isVoid(int x) { return voided[x]; }
    public boolean isRunning(int x) { return runMode[x] >= 0; }
    public boolean inGoal(int x) { return inGoal[x]; }
    public int runningFinish(int x) { return runFinish[x]; }
    public int runningMode(int x) { return runMode[x]; }
    public int delayOf(int x) { return delay[x]; }
    public int stockOf(int s) { return stock[s]; }
    public int capOf(int r) { return cap[r]; }
    public int usageOf(int r) { return usage[r]; }
    public int downUntil(int r) { return downUntil[r]; }
    public int[] prereqOf(int x) { return prereq[x]; }

    public boolean overcommitted() { for (int r = 0; r < nR; r++) if (usage[r] > cap[r]) return true; return false; }
    private boolean prereqsMet(int x) { for (int p : prereq[x]) if (!done[p] && !voided[p]) return false; return true; }

    private void release(int x) {
        Mode m = st.tasks().get(x).modes().get(runMode[x]);
        int[] d = m.demand();
        for (int r = 0; r < nR; r++) usage[r] -= d[r];
        runMode[x] = -1;
    }

    /** Debut de tick : completions, restaurations, evenements scenario, test d'issue. */
    public List<Event> beginTick() {
        List<Event> out = new ArrayList<>();
        for (int x = 0; x < nT; x++) {
            if (runMode[x] >= 0 && runFinish[x] == t) {
                release(x);
                done[x] = true;
                int[] pr = st.tasks().get(x).produces();
                for (int s = 0; s < nS; s++) stock[s] += pr[s];
                out.add(Event.taskCompleted(t, st.tasks().get(x).id()));
            }
        }
        for (int r = 0; r < nR; r++) {
            if (downUntil[r] == t) {
                downUntil[r] = -1; cap[r] = st.resources().get(r).capacity();
                out.add(Event.resourceUp(t, st.resources().get(r).id(), cap[r]));
            }
        }
        for (Event e : scenario.at(t)) {
            out.add(e);
            switch (e.type) {
                case RESOURCE_DOWN -> { int r = st.resourceIndex(e.resource); cap[r] = e.amount; downUntil[r] = t + e.duration; }
                case TASK_CANCELLED -> {
                    int x = st.taskIndex(e.task);
                    if (!done[x] && !voided[x]) {
                        if (runMode[x] >= 0) { release(x); out.add(Event.taskAborted(t, e.task, "CANCELLED")); }
                        voided[x] = true; inGoal[x] = false;
                    }
                }
                case TASK_DELAYED -> {
                    int x = st.taskIndex(e.task);
                    if (!done[x] && !voided[x]) { delay[x] += e.duration; if (runMode[x] >= 0) runFinish[x] += e.duration; }
                }
                case GOAL_CHANGE -> {
                    for (String a : e.add) { int x = st.taskIndex(a); if (!voided[x]) inGoal[x] = true; }
                    for (String d : e.drop) inGoal[st.taskIndex(d)] = false;
                    if (e.newDeadline >= 0) deadline = e.newDeadline;
                }
                default -> throw new IllegalStateException();
            }
        }
        boolean goalDone = true;
        for (int x = 0; x < nT; x++) if (inGoal[x] && !done[x]) { goalDone = false; break; }
        if (goalDone && t >= scenario.lastScriptTime) { outcome = t <= deadline ? Outcome.SUCCESS : Outcome.FAILED; finishTime = t; }
        else if (t > deadline) { outcome = Outcome.FAILED; finishTime = t; }
        return out;
    }

    /** Raison de rejet d'un START, ou null si valide. */
    public String startRejection(int x, int m) {
        if (outcome != Outcome.ONGOING) return "EPISODE_OVER";
        if (x < 0) return "UNKNOWN_TASK";
        if (done[x]) return "ALREADY_DONE";
        if (voided[x]) return "VOIDED";
        if (runMode[x] >= 0) return "ALREADY_RUNNING";
        if (overcommitted()) return "OVERCOMMITTED";
        if (!prereqsMet(x)) return "PREREQ_MISSING";
        TaskSpec ts = st.tasks().get(x);
        if (m < 0 || m >= ts.modes().size()) return "BAD_MODE";
        int[] d = ts.modes().get(m).demand();
        for (int r = 0; r < nR; r++) if (usage[r] + d[r] > cap[r]) return "CAPACITY";
        int[] c = ts.consumes();
        for (int s = 0; s < nS; s++) if (stock[s] < c[s]) return "STOCK";
        return null;
    }

    private StepResult reject(String reason, Action a) { return new StepResult(false, reason, List.of(Event.rejected(t, reason, a))); }

    public StepResult apply(Action a) {
        if (counter != null && a.type() != ActionType.WAIT) counter.count++;
        if (outcome != Outcome.ONGOING) return reject("EPISODE_OVER", a);
        switch (a.type()) {
            case START -> {
                int x = st.taskIndex(a.task());
                String rej = startRejection(x, a.mode());
                if (rej != null) return reject(rej, a);
                TaskSpec ts = st.tasks().get(x);
                Mode m = ts.modes().get(a.mode());
                int[] d = m.demand(), c = ts.consumes();
                for (int r = 0; r < nR; r++) usage[r] += d[r];
                for (int s = 0; s < nS; s++) stock[s] -= c[s];
                runMode[x] = a.mode(); runFinish[x] = t + m.duration() + delay[x];
                return new StepResult(true, null, List.of(Event.taskStarted(t, a.task(), a.mode())));
            }
            case ABORT -> {
                int x = st.taskIndex(a.task());
                if (x < 0) return reject("UNKNOWN_TASK", a);
                if (runMode[x] < 0) return reject("NOT_RUNNING", a);
                release(x);
                return new StepResult(true, null, List.of(Event.taskAborted(t, a.task(), "ACTION")));
            }
            default -> { return waitTick(); }
        }
    }

    /** WAIT. Valide ssi pas de surcharge. */
    public StepResult waitTick() {
        if (counter != null) counter.count++;
        if (outcome != Outcome.ONGOING) return reject("EPISODE_OVER", Action.WAIT);
        if (overcommitted()) return reject("OVERCOMMITTED", Action.WAIT);
        t++;
        return new StepResult(true, null, beginTick());
    }

    public List<Action> legalActions() {
        List<Action> l = new ArrayList<>();
        if (outcome != Outcome.ONGOING) return l;
        for (int x = 0; x < nT; x++) {
            if (runMode[x] >= 0) l.add(Action.abort(st.tasks().get(x).id()));
        }
        if (overcommitted()) return l;
        for (int x = 0; x < nT; x++)
            for (int m = 0; m < st.tasks().get(x).modes().size(); m++)
                if (startRejection(x, m) == null) l.add(Action.start(st.tasks().get(x).id(), m));
        l.add(Action.WAIT);
        return l;
    }

    public StateView view() {
        List<String> dn = new ArrayList<>(), vd = new ArrayList<>(), gl = new ArrayList<>();
        List<StateView.Running> run = new ArrayList<>();
        for (int x = 0; x < nT; x++) {
            String id = st.tasks().get(x).id();
            if (done[x]) dn.add(id);
            if (voided[x]) vd.add(id);
            if (inGoal[x]) gl.add(id);
            if (runMode[x] >= 0) run.add(new StateView.Running(id, runMode[x], runFinish[x] - t));
        }
        Map<String, Integer> sk = new LinkedHashMap<>(), cp = new LinkedHashMap<>(), us = new LinkedHashMap<>();
        for (int s = 0; s < nS; s++) sk.put(st.stocks().get(s).id(), stock[s]);
        for (int r = 0; r < nR; r++) { cp.put(st.resources().get(r).id(), cap[r]); us.put(st.resources().get(r).id(), usage[r]); }
        Map<String, Integer> dl = new LinkedHashMap<>(), ra = new LinkedHashMap<>();
        for (int x = 0; x < nT; x++) if (delay[x] != 0 && !done[x] && !voided[x]) dl.put(st.tasks().get(x).id(), delay[x]);
        for (int r = 0; r < nR; r++) if (downUntil[r] >= 0) ra.put(st.resources().get(r).id(), downUntil[r]);
        return new StateView(t, deadline, dn, vd, run, sk, cp, us, gl, overcommitted(), dl, ra);
    }

    /** Cle d'etat canonique (inclut le temps absolu : le scenario depend du temps). */
    public String key() {
        StringBuilder sb = new StringBuilder(64);
        sb.append(t).append('|').append(deadline).append('|');
        for (int x = 0; x < nT; x++) {
            char c = done[x] ? 'D' : voided[x] ? 'V' : runMode[x] >= 0 ? 'R' : 'N';
            sb.append(c);
            if (c == 'R') sb.append(runMode[x]).append(',').append(runFinish[x]).append(';');
            if (delay[x] != 0) sb.append('d').append(delay[x]);
            if (inGoal[x]) sb.append('g');
        }
        sb.append('|');
        for (int s : stock) sb.append(s).append(',');
        sb.append('|');
        for (int r = 0; r < nR; r++) sb.append(cap[r]).append(':').append(downUntil[r]).append(',');
        return sb.toString();
    }
}
