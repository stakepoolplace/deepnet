package fr.rcrn.cogloop.env;

import java.util.*;

/**
 * Solveur exact par recherche explicite (profondeur d'abord, bornes, memoisation d'etats) qui minimise le temps de fin, en utilisant
 * l'executeur exact (ExecState) comme seul modele. Trois usages : oracle de generation/verification (connaissance complete du scenario,
 * "retrospectif"), mesure d'optimalite, et CONTROLE "recherche a budget borne" (futur inconnu, evaluations comptees).
 *
 * Espace d'actions explore (documente) : demarrer toute combinaison de taches candidates demarrables (avec choix de mode), attendre ;
 * abandons FORCES (tache devenue inutile ; surcharge apres baisse de capacite : sous-ensembles minimaux). Pas d'abandon volontaire d'une tache
 * utile hors surcharge. Un controle de force brute sur petites instances (tests) verifie que cette restriction ne perd pas d'optimum.
 */
public final class ExactSolver {
    public record Timed(int time, Action action) {}
    public static final class Result {
        public boolean found, proven, truncated;
        public int finish = -1;
        public List<Timed> plan = List.of();
        public long evaluations;
        public long nodes;
    }
    public static final class Config {
        public long budget = Long.MAX_VALUE;
        /** true : le scenario du root (evenements futurs) est connu du solveur (oracle). */
        public boolean hindsight = false;
    }

    private final ExecState root;
    private final Config cfg;
    private final Statement st;
    private final int n, nR, nS;
    private final EvalCounter counter;
    private final boolean[] finalGoal;
    private final boolean[] willVoid;
    private final int[] minDur;
    private final int[] topo;         // ordre topologique des taches
    private final int[] order;        // ordre de priorite pour l'enumeration (tail decroissante)
    private final int[] tail;
    private final int deadlineCap;
    private final int lastScript;
    private final LongSet visited = new LongSet();
    private final ArrayList<Timed> path = new ArrayList<>();
    private int best = Integer.MAX_VALUE;
    private List<Timed> bestPlan = null;
    private boolean truncated;
    private long nodes;

    private ExactSolver(ExecState root, Config cfg) {
        this.cfg = cfg;
        this.counter = new EvalCounter(cfg.budget);
        this.root = root.withCounter(counter);
        this.st = root.st;
        n = st.tasks().size(); nR = st.resources().size(); nS = st.stocks().size();
        finalGoal = new boolean[n]; willVoid = new boolean[n];
        Scenario sc = root.scenario;
        if (cfg.hindsight) {
            for (String g : sc.finalGoal()) finalGoal[st.taskIndex(g)] = true;
            for (Event e : sc.script) if (e.type == EventType.TASK_CANCELLED && e.time > root.t) willVoid[st.taskIndex(e.task)] = true;
            int d = root.deadline();
            for (Event e : sc.script) if (e.type == EventType.GOAL_CHANGE && e.newDeadline >= 0 && e.time > root.t) d = Math.max(d, e.newDeadline);
            deadlineCap = d; lastScript = sc.lastScriptTime;
        } else {
            for (int x = 0; x < n; x++) finalGoal[x] = root.inGoal(x);
            deadlineCap = root.deadline(); lastScript = root.t;
        }
        minDur = new int[n];
        for (int x = 0; x < n; x++) { int m = Integer.MAX_VALUE; for (Mode md : st.tasks().get(x).modes()) m = Math.min(m, md.duration()); minDur[x] = m; }
        // ordre topologique (Kahn)
        int[] indeg = new int[n]; List<List<Integer>> succ = new ArrayList<>();
        for (int i = 0; i < n; i++) succ.add(new ArrayList<>());
        for (int x = 0; x < n; x++) for (int p : root.prereqOf(x)) { indeg[x]++; succ.get(p).add(x); }
        topo = new int[n]; int k = 0; ArrayDeque<Integer> q = new ArrayDeque<>();
        for (int x = 0; x < n; x++) if (indeg[x] == 0) q.add(x);
        while (!q.isEmpty()) { int x = q.poll(); topo[k++] = x; for (int y : succ.get(x)) if (--indeg[y] == 0) q.add(y); }
        if (k != n) throw new IllegalStateException("cycle de prerequis");
        tail = new int[n];
        for (int i = n - 1; i >= 0; i--) { int x = topo[i]; int m = 0; for (int y : succ.get(x)) m = Math.max(m, tail[y]); tail[x] = m + minDur[x]; }
        Integer[] o = new Integer[n]; for (int i = 0; i < n; i++) o[i] = i;
        Arrays.sort(o, (a, b) -> tail[a] != tail[b] ? Integer.compare(tail[b], tail[a]) : Integer.compare(a, b));
        order = new int[n]; for (int i = 0; i < n; i++) order[i] = o[i];
    }

    /** Oracle : etat initial deja passe par beginTick() ; connaissance complete du scenario. */
    public static Result solveHindsight(Scenario sc, long budget) {
        ExecState s = ExecState.initial(sc);
        s.beginTick();
        Config c = new Config(); c.budget = budget; c.hindsight = true;
        return new ExactSolver(s, c).run();
    }
    /** Planification en ligne a partir de l'etat courant (futur inconnu). */
    public static Result solveOnline(ExecState current, long budget) {
        Config c = new Config(); c.budget = budget; c.hindsight = false;
        ExecState r = current.planningCopy(null);
        return new ExactSolver(r, c).run();
    }

    private Result run() {
        dfs(root.copy());
        Result r = new Result();
        r.found = bestPlan != null; r.finish = r.found ? best : -1; r.plan = r.found ? bestPlan : List.of();
        r.truncated = truncated; r.proven = !truncated; r.evaluations = counter.count; r.nodes = nodes;
        return r;
    }

    private int bound() { return Math.min(best, deadlineCap + 1); }

    private void dfs(ExecState s) {
        if (counter.exhausted()) { truncated = true; return; }
        nodes++;
        if (s.outcome() == ExecState.Outcome.SUCCESS) {
            if (s.t < best) { best = s.t; bestPlan = new ArrayList<>(path); }
            return;
        }
        if (s.outcome() == ExecState.Outcome.FAILED) return;
        if (lowerBound(s) >= bound()) return;
        if (!visited.add(LongSet.hash(s.key()))) return;
        boolean[] cand = candidates(s);
        // abandons forces des taches en cours devenues inutiles
        int mark = path.size();
        for (int x = 0; x < n; x++) if (s.isRunning(x) && !cand[x]) { s.apply(Action.abort(st.tasks().get(x).id())); path.add(new Timed(s.t, Action.abort(st.tasks().get(x).id()))); }
        if (s.overcommitted()) {
            List<Integer> run = new ArrayList<>();
            for (int x = 0; x < n; x++) if (s.isRunning(x)) run.add(x);
            int k = run.size();
            List<Integer> masks = new ArrayList<>();
            for (int m = 1; m < (1 << k); m++) masks.add(m);
            masks.sort(Comparator.comparingInt((Integer m) -> Integer.bitCount(m)).thenComparingInt(m -> m));
            List<Integer> feasible = new ArrayList<>();
            for (int m : masks) {
                boolean sup = false; for (int f : feasible) if ((m & f) == f) { sup = true; break; }
                if (sup) continue;
                ExecState c = s.copy();
                int pm = path.size();
                for (int i = 0; i < k; i++) if ((m & (1 << i)) != 0) { Action a = Action.abort(st.tasks().get(run.get(i)).id()); c.apply(a); path.add(new Timed(c.t, a)); }
                if (!c.overcommitted()) { feasible.add(m); startPhase(c, cand, 0); }
                while (path.size() > pm) path.remove(path.size() - 1);
                if (truncated) break;
            }
        } else startPhase(s, cand, 0);
        while (path.size() > mark) path.remove(path.size() - 1);
    }

    /** Choisit un sous-ensemble de (tache,mode) a demarrer, puis avance d'un tick. */
    private void startPhase(ExecState s, boolean[] cand, int from) {
        for (int oi = from; oi < n && !truncated; oi++) {
            int x = order[oi];
            if (!cand[x] || s.isDone(x) || s.isVoid(x) || s.isRunning(x)) continue;
            int nm = st.tasks().get(x).modes().size();
            Integer[] ms = new Integer[nm]; for (int m = 0; m < nm; m++) ms[m] = m;
            final int fx = x;
            Arrays.sort(ms, Comparator.comparingInt((Integer m) -> st.tasks().get(fx).modes().get(m).duration()).thenComparingInt(m -> m));
            for (int m : ms) {
                if (s.startRejection(x, m) != null) continue;
                ExecState c = s.copy();
                Action a = Action.start(st.tasks().get(x).id(), m);
                c.apply(a);
                path.add(new Timed(c.t, a));
                startPhase(c, cand, oi + 1);
                path.remove(path.size() - 1);
                if (truncated) return;
            }
        }
        if (truncated) return;
        ExecState c = s.copy();
        ExecState.StepResult r = c.waitTick();
        if (!r.valid()) return;
        dfs(c);
    }

    /** Taches candidates : fermeture de l'objectif (moins terminees/void) + producteurs de stock en cas de deficit. */
    private boolean[] candidates(ExecState s) {
        boolean[] cand = new boolean[n];
        ArrayDeque<Integer> q = new ArrayDeque<>();
        for (int x = 0; x < n; x++) if (finalGoal[x] && !s.isDone(x) && !s.isVoid(x)) { cand[x] = true; q.add(x); }
        drain(s, cand, q);
        boolean changed = true;
        while (changed) {
            changed = false;
            for (int sIdx = 0; sIdx < nS; sIdx++) {
                int need = 0, have = s.stockOf(sIdx);
                for (int x = 0; x < n; x++) {
                    if (s.isRunning(x)) have += st.tasks().get(x).produces()[sIdx];
                    else if (cand[x]) need += st.tasks().get(x).consumes()[sIdx];
                }
                if (need > have) {
                    for (int x = 0; x < n; x++)
                        if (!cand[x] && !s.isDone(x) && !s.isVoid(x) && st.tasks().get(x).produces()[sIdx] > 0) { cand[x] = true; q.add(x); changed = true; }
                    drain(s, cand, q);
                }
            }
        }
        return cand;
    }
    private void drain(ExecState s, boolean[] cand, ArrayDeque<Integer> q) {
        while (!q.isEmpty()) {
            int x = q.poll();
            for (int p : s.prereqOf(x)) if (!cand[p] && !s.isDone(p) && !s.isVoid(p)) { cand[p] = true; q.add(p); }
        }
    }

    /** Borne inferieure (admissible) du temps de fin : chemin critique + energie par ressource. */
    private int lowerBound(ExecState s) {
        int[] ef = new int[n];
        int lb = Math.max(s.t, lastScript);
        for (int i = 0; i < n; i++) {
            int x = topo[i];
            if (s.isDone(x) || s.isVoid(x) || willVoid[x]) { ef[x] = s.t; continue; }
            if (s.isRunning(x)) { ef[x] = s.runningFinish(x); }
            else {
                int start = s.t;
                for (int p : s.prereqOf(x)) start = Math.max(start, ef[p]);
                ef[x] = start + minDur[x] + s.delayOf(x);
            }
            if (finalGoal[x]) lb = Math.max(lb, ef[x]);
        }
        // energie : travail minimal restant des taches de l'objectif final (et de leurs ancetres)
        boolean[] needed = new boolean[n];
        for (int i = n - 1; i >= 0; i--) {
            int x = topo[i];
            if (s.isDone(x) || s.isVoid(x) || willVoid[x]) continue;
            if (finalGoal[x]) needed[x] = true;
            if (needed[x]) for (int p : s.prereqOf(x)) needed[p] = true;
        }
        for (int r = 0; r < nR; r++) {
            long work = 0;
            for (int x = 0; x < n; x++) {
                if (!needed[x] || s.isDone(x) || s.isVoid(x)) continue;
                if (s.isRunning(x)) { work += (long) (s.runningFinish(x) - s.t) * st.tasks().get(x).modes().get(s.runningMode(x)).demand()[r]; continue; }
                long mn = Long.MAX_VALUE;
                for (Mode m : st.tasks().get(x).modes()) mn = Math.min(mn, (long) m.duration() * m.demand()[r]);
                work += mn;
            }
            int c = st.resources().get(r).capacity();
            if (c > 0 && work > 0) lb = Math.max(lb, s.t + (int) ((work + c - 1) / c));
        }
        return lb;
    }
}
