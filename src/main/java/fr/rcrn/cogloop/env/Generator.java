package fr.rcrn.cogloop.env;

import java.util.*;

/**
 * Generateur deterministe d'instances. Aucune sortie destinee a l'agent ne contient la solution : l'ordre des taches de l'enonce et leurs
 * identifiants sont permutes ; les taches inutiles sont presentes ; le generateur utilise l'oracle exact uniquement pour (i) verifier la
 * faisabilite retrospective, (ii) fixer l'echeance = ceil(T*(1+slack)) (information : une borne, pas un plan).
 */
public final class Generator {
    private Generator() {}

    public static final class Spec {
        public Split split;
        public int nMin = 4, nMax = 7;
        public List<Family> families = List.of(Family.CHAIN_FORK, Family.LAYERED, Family.DIAMOND);
        public double slack = 0.5;
        public long oracleBudget = 3_000_000L;
        public Spec(Split s) { split = s; }
        public Spec sizes(int lo, int hi) { nMin = lo; nMax = hi; return this; }
        public Spec families(Family... f) { families = List.of(f); return this; }
        public Spec slack(double s) { slack = s; return this; }
    }

    private static long mixSeed(long a, long b, long c, long d) {
        long h = a * 0x9E3779B97F4A7C15L; h ^= b + 0xBF58476D1CE4E5B9L + (h << 6); h *= 0x94D049BB133111EBL; h ^= c + (h >>> 29); h *= 0xD6E8FEB86659FD93L; h ^= d + (h >>> 31);
        return h;
    }

    /** Genere l'instance d'indice `index` ; rejette (et regenere) tout candidat dont la signature est dans `forbidden`. */
    public static Instance generate(Spec spec, long seed, int index, Set<Long> forbidden) {
        for (int attempt = 0; attempt < 400; attempt++) {
            Instance inst = tryOnce(spec, new Random(mixSeed(seed, spec.split.ordinal(), index, attempt)), index, forbidden);
            if (inst != null) return inst;
        }
        throw new IllegalStateException("generation impossible : split=" + spec.split + " index=" + index);
    }

    private static Instance tryOnce(Spec spec, Random rng, int index, Set<Long> forbidden) {
        Family fam = spec.families.get(rng.nextInt(spec.families.size()));
        int m0 = spec.nMin + rng.nextInt(spec.nMax - spec.nMin + 1);
        List<List<Integer>> preds = GraphBuilder.build(fam, m0, rng);
        int m = preds.size();
        boolean[] hasSucc = new boolean[m];
        for (List<Integer> p : preds) for (int y : p) hasSucc[y] = true;
        List<Integer> sinks = new ArrayList<>();
        for (int i = 0; i < m; i++) if (!hasSucc[i]) sinks.add(i);
        if (sinks.size() > 3) return null;
        int nD = Math.max(2, (int) Math.round(0.35 * m));
        int N = m + nD;
        for (int i = m; i < N; i++) {
            Set<Integer> p = new TreeSet<>();
            int k = rng.nextInt(3);
            for (int j = 0; j < k; j++) p.add(rng.nextInt(i));
            preds.add(new ArrayList<>(p));
        }
        boolean[] dHasSucc = new boolean[N];
        for (List<Integer> p : preds) for (int y : p) dHasSucc[y] = true;
        List<Integer> distractorSinks = new ArrayList<>();
        for (int i = m; i < N; i++) if (!dHasSucc[i]) distractorSinks.add(i);
        // profondeur minimale >= 3 taches enchainees
        int[] depth = new int[N]; int maxDepth = 0;
        for (int i = 0; i < m; i++) { int d = 1; for (int p : preds.get(i)) d = Math.max(d, depth[p] + 1); depth[i] = d; maxDepth = Math.max(maxDepth, d); }
        if (maxDepth < 3) return null;

        // ressources / stocks
        List<String> resNames = new ArrayList<>(Names.resourceNames(spec.split)); Collections.shuffle(resNames, rng);
        List<String> stkNames = new ArrayList<>(Names.stockNames(spec.split)); Collections.shuffle(stkNames, rng);
        int nR = 2 + rng.nextInt(2), nS = 1 + rng.nextInt(2);
        int[] capv = new int[nR];
        for (int r = 0; r < nR; r++) capv[r] = rng.nextDouble() < 0.15 ? 3 : 2;
        // identifiants permutes
        List<String> pool = new ArrayList<>(Names.taskNames(spec.split)); Collections.shuffle(pool, rng);
        String[] ids = new String[N];
        for (int i = 0; i < N; i++) ids[i] = pool.get(i);
        int[][] cons = new int[N][nS], prod = new int[N][nS];
        List<List<Mode>> modes = new ArrayList<>();
        for (int i = 0; i < N; i++) {
            double u = rng.nextDouble();
            int d0 = u < 0.30 ? 1 : u < 0.60 ? 2 : u < 0.85 ? 3 : 4;
            int r0 = rng.nextInt(nR);
            int[] dem0 = new int[nR];
            dem0[r0] = 1 + (rng.nextDouble() < 0.35 && capv[r0] >= 2 ? 1 : 0);
            if (nR > 1 && rng.nextDouble() < 0.3) { int r1 = (r0 + 1 + rng.nextInt(nR - 1)) % nR; dem0[r1] = 1; }
            List<Mode> ml = new ArrayList<>(); ml.add(new Mode(d0, dem0));
            if (nR > 1 && rng.nextDouble() < 0.4) {
                int r1 = (r0 + 1 + rng.nextInt(nR - 1)) % nR; int[] dem1 = new int[nR]; dem1[r1] = 1;
                ml.add(new Mode(d0 + 1 + rng.nextInt(2), dem1));
            }
            modes.add(ml);
            if (rng.nextDouble() < 0.30) cons[i][rng.nextInt(nS)] = rng.nextDouble() < 0.2 ? 2 : 1;
            if (rng.nextDouble() < 0.15) prod[i][rng.nextInt(nS)] = 1 + rng.nextInt(2);
        }
        int[] initStock = new int[nS];
        for (int s = 0; s < nS; s++) { int tot = 0; for (int i = 0; i < m; i++) tot += cons[i][s]; initStock[s] = (int) Math.ceil(0.6 * tot); }
        List<ResourceSpec> rl = new ArrayList<>(); for (int r = 0; r < nR; r++) rl.add(new ResourceSpec(resNames.get(r), capv[r]));
        List<StockSpec> sl = new ArrayList<>(); for (int s = 0; s < nS; s++) sl.add(new StockSpec(stkNames.get(s), initStock[s]));
        List<Integer> perm = new ArrayList<>(); for (int i = 0; i < N; i++) perm.add(i); Collections.shuffle(perm, rng);
        List<TaskSpec> tl = new ArrayList<>();
        for (int idx : perm) {
            List<String> pr = new ArrayList<>(); for (int p : preds.get(idx)) pr.add(ids[p]);
            Collections.shuffle(pr, rng);
            tl.add(new TaskSpec(ids[idx], pr, modes.get(idx), cons[idx], prod[idx]));
        }
        List<String> goal = new ArrayList<>(); for (int s : sinks) goal.add(ids[s]);
        final int BIG = 400;
        Statement stBig = new Statement(rl, sl, tl, goal, BIG);
        ExactSolver.Result r0 = ExactSolver.solveHindsight(new Scenario(stBig, List.of()), spec.oracleBudget);
        if (!r0.found || !r0.proven || r0.finish < 4) return null;
        int T0 = r0.finish;

        // evenements
        double u = rng.nextDouble();
        String profile = u < 0.10 ? "NONE" : u < 0.40 ? "INTERRUPT" : u < 0.60 ? "GOAL" : "BOTH";
        List<Event> ev = new ArrayList<>();
        int tmax = Math.max(1, T0 - 1);
        boolean tight = false;
        if (profile.equals("INTERRUPT") || profile.equals("BOTH")) {
            int k = 1 + rng.nextInt(3);
            Map<String, int[]> windows = new HashMap<>();
            for (int j = 0; j < k; j++) {
                double w = rng.nextDouble();
                int t = 1 + rng.nextInt(tmax);
                if (w < 0.4) {
                    int r = rng.nextInt(nR), dur = 2 + rng.nextInt(4);
                    int[] win = windows.get(resNames.get(r));
                    if (win != null && t < win[1] && win[0] < t + dur) continue;
                    windows.put(resNames.get(r), new int[]{t, t + dur});
                    ev.add(Event.resourceDown(t, resNames.get(r), rng.nextInt(capv[r]), dur));
                } else if (w < 0.65) {
                    int x = rng.nextDouble() < 0.7 ? rng.nextInt(m) : m + rng.nextInt(nD);
                    if (sinks.contains(x)) continue;
                    ev.add(Event.taskCancelled(t, ids[x]));
                } else {
                    int x = rng.nextDouble() < 0.8 ? rng.nextInt(m) : m + rng.nextInt(nD);
                    ev.add(Event.taskDelayed(t, ids[x], 1 + rng.nextInt(3)));
                }
            }
        }
        if (profile.equals("GOAL") || profile.equals("BOTH")) {
            List<String> add = new ArrayList<>(), drop = new ArrayList<>();
            boolean canDrop = sinks.size() >= 2, canAdd = !distractorSinks.isEmpty();
            double w = rng.nextDouble();
            if (canDrop && (w < 0.4 || !canAdd)) drop.add(ids[sinks.get(rng.nextInt(sinks.size()))]);
            if (canAdd && (w >= 0.3 || !canDrop)) add.add(ids[distractorSinks.get(rng.nextInt(distractorSinks.size()))]);
            if (!add.isEmpty() || !drop.isEmpty()) {
                tight = rng.nextDouble() < 0.3;
                ev.add(Event.goalChange(1 + rng.nextInt(tmax), add, drop, -1));
            }
        }
        Scenario scBig = new Scenario(stBig, ev);
        if (scBig.finalGoal().isEmpty()) return null;
        ExactSolver.Result rs = ExactSolver.solveHindsight(scBig, spec.oracleBudget);
        if (!rs.found || !rs.proven) return null;
        int Tstar = rs.finish;
        int D = (int) Math.ceil(Tstar * (1.0 + spec.slack));
        if (spec.slack > 0 && D == Tstar) D++;
        List<Event> ev2 = new ArrayList<>();
        int D0 = D;
        for (Event e : ev) {
            if (e.type == EventType.GOAL_CHANGE && tight) { ev2.add(Event.goalChange(e.time, e.add, e.drop, D)); D0 = D + (int) Math.ceil(0.25 * Tstar); }
            else ev2.add(e);
        }
        Statement stF = new Statement(rl, sl, tl, goal, D0);
        Scenario scF = new Scenario(stF, ev2);
        Plans.Replay rep = Plans.replay(scF, rs.plan);
        if (rep.outcome() != ExecState.Outcome.SUCCESS || rep.finish() != Tstar || rep.rejected() != 0)
            throw new IllegalStateException("plan oracle non rejouable : " + rep + " T*=" + Tstar);
        long sig = Signature.of(scF);
        if (forbidden != null && forbidden.contains(sig)) return null;
        String id = spec.split.name().toLowerCase(Locale.ROOT) + "-" + index;
        int nNeeded = closureSize(preds, sinks);
        return new Instance(id, spec.split, fam, scF, sig, nNeeded, Tstar, T0, spec.slack, rs.evaluations + r0.evaluations, profile);
    }

    /** Meme structure, echeance recalculee pour une autre marge (calibration sur la validation). */
    public static Instance withSlack(Instance in, double slack) {
        int T = in.optimum;
        int D = (int) Math.ceil(T * (1.0 + slack));
        if (slack > 0 && D == T) D++;
        boolean tight = in.scenario.script.stream().anyMatch(e -> e.type == EventType.GOAL_CHANGE && e.newDeadline >= 0);
        List<Event> ev = new ArrayList<>();
        for (Event e : in.scenario.script)
            ev.add(e.type == EventType.GOAL_CHANGE && e.newDeadline >= 0 ? Event.goalChange(e.time, e.add, e.drop, D) : e);
        Statement s = in.scenario.statement.withDeadline(tight ? D + (int) Math.ceil(0.25 * T) : D);
        return new Instance(in.id, in.split, in.family, new Scenario(s, ev), in.signature, in.nNeeded, in.optimum, in.nominalOptimum, slack, in.oracleEvaluations, in.profile);
    }

    private static int closureSize(List<List<Integer>> preds, List<Integer> goal) {
        Set<Integer> seen = new HashSet<>(); ArrayDeque<Integer> q = new ArrayDeque<>(goal);
        while (!q.isEmpty()) { int x = q.poll(); if (seen.add(x)) q.addAll(preds.get(x)); }
        return seen.size();
    }
}
