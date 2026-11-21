package fr.rcrn.cogloop.memory.bench;

import fr.rcrn.cogloop.env.*;
import fr.rcrn.cogloop.env.agent.Needs;

import java.util.*;

/**
 * Adaptateur domaine -> (situation, objectif, decision) a partir de (enonce, vue d'etat exacte, action). Aucun nom de tache : invariant aux
 * renommages. N'utilise NI le scenario NI le futur (seulement l'enonce et la vue). Calcul pur, aucun apprentissage.
 */
public final class Features {
    private Features() {}
    public static final int SIT = 6, GOAL = 3;
    public static int decDim(boolean setB) { return setB ? 11 : 10; }

    public record Vec(double[] sit, double[] goal, double[] dec, double utility) {}

    public static Vec of(Statement st, StateView v, Action a, boolean setB) {
        int n = st.tasks().size();
        int[] minDur = new int[n];
        for (int i = 0; i < n; i++) { int m = Integer.MAX_VALUE; for (Mode md : st.tasks().get(i).modes()) m = Math.min(m, md.duration()); minDur[i] = m; }
        Set<String> needed = Needs.needed(st, v);
        int nn = needed.size();
        // successeurs dans l'ensemble necessaire
        Map<String, List<String>> succ = new HashMap<>();
        for (String x : needed) for (String p : st.tasks().get(st.taskIndex(x)).prerequisites()) if (needed.contains(p)) succ.computeIfAbsent(p, k -> new ArrayList<>()).add(x);
        Map<String, Integer> tail = new HashMap<>();
        double cp = 0;
        for (String x : needed) cp = Math.max(cp, tail(x, st, minDur, succ, tail));
        Map<String, Set<String>> desc = new HashMap<>();
        int readyNeeded = 0; double work = 0; int maxReadyTail = 0;
        for (String x : needed) {
            work += minDur[st.taskIndex(x)];
            if (ready(st, v, x)) { readyNeeded++; maxReadyTail = Math.max(maxReadyTail, tail.get(x)); }
        }
        double maxUse = 0;
        for (int r = 0; r < st.resources().size(); r++) {
            String id = st.resources().get(r).id(); int cap = v.capacity().get(id);
            maxUse = Math.max(maxUse, cap <= 0 ? 1.0 : Math.min(1.0, v.usage().get(id) / (double) cap));
        }
        boolean disrupt = !v.delays().isEmpty() || !v.restoreAt().isEmpty();
        int horizon = Math.max(1, v.deadline() - v.time() + 1);
        double[] sit = { nn / (double) n, clip((v.deadline() - v.time() - cp) / Math.max(1, v.deadline()), -1, 1), readyNeeded / (double) Math.max(1, nn),
                v.running().size() / (double) n, maxUse, disrupt ? 1 : 0 };
        double[] goal = { Math.min(2.0, cp / horizon) / 2, Math.min(2.0, work / horizon / 3) / 2, v.goal().size() / (double) n };
        double[] dec = new double[decDim(setB)];
        double utility = 0;
        switch (a.type()) {
            case WAIT -> dec[1] = 1;
            case START, ABORT -> {
                boolean start = a.type() == ActionType.START;
                dec[start ? 0 : 2] = 1;
                int xi = st.taskIndex(a.task());
                boolean inNeed = needed.contains(a.task());
                double tl = inNeed && cp > 0 ? tail.get(a.task()) / cp : 0;
                dec[3] = inNeed ? 1 : 0; dec[4] = tl;
                utility = inNeed ? tl : 0;
                if (start) {
                    TaskSpec ts = st.tasks().get(xi); Mode md = ts.modes().get(a.mode());
                    dec[5] = Math.min(1.0, md.duration() / (double) Math.max(1, minDur[xi]) - 1);
                    double df = 0; int[] dem = md.demand();
                    for (int r = 0; r < dem.length; r++) { int c = st.resources().get(r).capacity(); df = Math.max(df, c <= 0 ? 0 : dem[r] / (double) c); }
                    dec[6] = Math.min(1.0, df);
                    boolean cons = false, prod = false;
                    for (int q : ts.consumes()) if (q > 0) cons = true;
                    for (int q : ts.produces()) if (q > 0) prod = true;
                    dec[7] = cons ? 1 : 0; dec[8] = prod ? 1 : 0;
                    dec[9] = inNeed ? descendants(a.task(), succ, new HashSet<>()) / (double) Math.max(1, nn) : 0;
                    if (setB) dec[10] = inNeed && maxReadyTail > 0 ? tail.get(a.task()) / (double) maxReadyTail : 0;
                }
            }
        }
        return new Vec(sit, goal, dec, utility);
    }

    private static int tail(String x, Statement st, int[] minDur, Map<String, List<String>> succ, Map<String, Integer> memo) {
        Integer m = memo.get(x);
        if (m != null) return m;
        int best = 0;
        for (String y : succ.getOrDefault(x, List.of())) best = Math.max(best, tail(y, st, minDur, succ, memo));
        int t = best + minDur[st.taskIndex(x)];
        memo.put(x, t);
        return t;
    }
    private static int descendants(String x, Map<String, List<String>> succ, Set<String> seen) {
        for (String y : succ.getOrDefault(x, List.of())) if (seen.add(y)) descendants(y, succ, seen);
        return seen.size();
    }
    private static boolean ready(Statement st, StateView v, String x) {
        if (v.isDone(x) || v.isVoid(x) || v.runningOf(x) != null) return false;
        for (String p : st.tasks().get(st.taskIndex(x)).prerequisites()) if (!v.isDone(p) && !v.isVoid(p)) return false;
        return true;
    }
    private static double clip(double v, double lo, double hi) { return Math.max(lo, Math.min(hi, v)); }
}
