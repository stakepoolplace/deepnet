package fr.rcrn.cogloop.guide;

import fr.rcrn.cogloop.ctrl.Blind;
import fr.rcrn.cogloop.env.*;
import fr.rcrn.cogloop.env.agent.GreedyAgent;

import java.lang.management.ManagementFactory;
import java.util.*;

/**
 * Recherche bornee GUIDEE. Reproduit {@link fr.rcrn.cogloop.env.agent.SearchAgent} (memes declencheurs de replanification, meme partage du budget
 * {@code max(40, restant/2)}, meme repli sur le glouton calcule) en remplacant l'ordre d'enumeration du solveur par celui d'un {@link Ranker}.
 * Le reseau (s'il y en a un) ne voit que {@code Blind.of(obs)} ; l'executeur (vue exacte, solveur, legalite) n'est utilise que par la partie CALCULEE.
 * Aucune action n'est executee sans avoir ete acceptee par l'executeur en planification (plan) ou choisie par le glouton calcule (repli).
 * {@code hardCap} : plafond dur du budget (le total d'evaluations ne depasse jamais {@code budget}).
 */
public final class GuidedSearchAgent implements Agent {
    private final long budget; private final Ranker ranker; private final boolean hardCap, diag; private final String name;
    private Statement st; private long used;
    private ArrayDeque<ExactSolver.Timed> plan = new ArrayDeque<>();
    private boolean needReplan, planFailed;
    private int replans, fallbacks, planEnd;
    // diagnostics
    private long planActions, fallbackActions, decisions, agree, agreeDen, plansDiffFirstTick, plansDiffFinish, plansBetter, plansWorse, plansCompared, plansFound, searchNs;
    private static final java.lang.management.ThreadMXBean TM = ManagementFactory.getThreadMXBean();

    public GuidedSearchAgent(long budget, Ranker ranker, boolean hardCap, boolean diag) {
        this.budget = budget; this.ranker = ranker; this.hardCap = hardCap; this.diag = diag; this.name = "GSEARCH_B" + budget + "_" + ranker.name();
    }
    @Override public String name() { return name; }
    @Override public long evaluations() { return used; }
    @Override public void begin(Statement s, long seed) {
        st = s; used = 0; plan.clear(); needReplan = true; planFailed = false; replans = 0; fallbacks = 0;
        planActions = fallbackActions = decisions = agree = agreeDen = plansDiffFirstTick = plansDiffFinish = plansBetter = plansWorse = plansCompared = plansFound = searchNs = 0;
        ranker.begin(s, seed);
    }
    @Override public Map<String, Object> diagnostics() {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("replans", replans); m.put("fallbackSteps", fallbacks); m.put("planActions", planActions); m.put("fallbackActions", fallbackActions); m.put("decisions", decisions);
        m.put("passes", ranker.passes()); m.put("cpuNetNs", ranker.cpuNanos()); m.put("cpuSearchNs", searchNs); m.put("plansFound", plansFound);
        m.put("agreeNet", agree); m.put("agreeDen", agreeDen);
        m.put("plansCompared", plansCompared); m.put("plansDiffFirstTick", plansDiffFirstTick); m.put("plansDiffFinish", plansDiffFinish); m.put("plansBetter", plansBetter); m.put("plansWorse", plansWorse);
        return m;
    }

    @Override public Action act(Observation obs) {
        decisions++;
        if (ranker.isNet()) ranker.observe(Blind.of(obs));      // le reseau ne voit que l'observation aveugle
        Action a = decide(obs);
        if (ranker.isNet()) {
            ranker.executed(a);
            if (diag) {
                ExecState cur = ExecState.fromView(st, obs.state());
                Action best = null; double bl = Double.NEGATIVE_INFINITY;
                for (Action l : cur.legalActions()) { double v = ranker.logit(l); if (!Double.isNaN(v) && v > bl) { bl = v; best = l; } }
                if (best != null) { agreeDen++; if (best.equals(a)) agree++; }
            }
        }
        return a;
    }

    private Action decide(Observation obs) {
        for (Event e : obs.events) if (e.type.exogenous || e.type == EventType.ACTION_REJECTED) { needReplan = true; planFailed = false; }
        long remaining = budget - used;
        if (needReplan && !planFailed && remaining >= 40) {
            needReplan = false;
            ExecState cur = ExecState.fromView(st, obs.state());
            long budgetHere = Math.max(40, remaining / 2);
            GuidedSolver.Ranking rk = ranker.rank();
            long t0 = TM.getCurrentThreadCpuTime();
            ExactSolver.Result r = GuidedSolver.solveOnline(cur, budgetHere, rk, hardCap);
            searchNs += TM.getCurrentThreadCpuTime() - t0;
            used += r.evaluations; replans++;
            plan.clear();
            if (r.found) { plan.addAll(r.plan); planEnd = r.finish; plansFound++; } else planFailed = true;
            if (diag && rk != null) {      // plan diagnostic NON COMPTE : meme budget, ordre par defaut
                ExactSolver.Result d = GuidedSolver.solveOnline(cur, budgetHere, null, hardCap);
                plansCompared++;
                if (!firstTick(r, obs.time).equals(firstTick(d, obs.time))) plansDiffFirstTick++;
                int fr = r.found ? r.finish : Integer.MAX_VALUE, fd = d.found ? d.finish : Integer.MAX_VALUE;
                if (fr != fd) { plansDiffFinish++; if (fr < fd) plansBetter++; else plansWorse++; }
            }
        }
        boolean cannotReplan = budget - used < 40;
        boolean rejectedNow = false;
        for (Event e : obs.events) if (e.type == EventType.ACTION_REJECTED) rejectedNow = true;
        if (cannotReplan && (rejectedNow || obs.state().overcommitted())) { plan.clear(); planFailed = true; }
        if (!planFailed) {
            while (!plan.isEmpty() && plan.peek().time() < obs.time) plan.poll();
            if (!plan.isEmpty() && plan.peek().time() == obs.time) { planActions++; return plan.poll().action(); }
            if (plan.isEmpty() && obs.time >= planEnd && obs.state().goal().stream().anyMatch(g -> !obs.state().isDone(g)) && budget - used >= 40) { needReplan = true; }
            if (!plan.isEmpty() || obs.time < planEnd) { planActions++; return Action.WAIT; }
        }
        fallbacks++; fallbackActions++;
        return GreedyAgent.decide(st, obs.state());
    }

    private static Set<String> firstTick(ExactSolver.Result r, int t) {
        Set<String> s = new TreeSet<>();
        if (!r.found) { s.add("NOPLAN"); return s; }
        for (ExactSolver.Timed x : r.plan) if (x.time() == t) s.add(x.action().toString());
        return s;
    }
}
