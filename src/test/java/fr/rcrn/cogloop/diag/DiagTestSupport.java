package fr.rcrn.cogloop.diag;

import fr.rcrn.cogloop.env.*;

import java.util.*;

final class DiagTestSupport {
    private DiagTestSupport() {}

    static List<Instance> sample(int n, int lo, int hi, long seed, int maxTasks) {
        Generator.Spec sp = new Generator.Spec(Split.VALIDATION).sizes(lo, hi).slack(0.3).families(Family.CHAIN_FORK, Family.DIAMOND, Family.LAYERED);
        List<Instance> l = new ArrayList<>(); Set<Long> seen = new HashSet<>();
        for (int i = 0; l.size() < n && i < 200; i++) {
            Instance in = Generator.generate(sp, seed, i, seen); seen.add(in.signature);
            if (in.statement().tasks().size() <= maxTasks) l.add(in);
        }
        return l;
    }

    /** Force brute depuis un etat quelconque (futur inconnu) : espace d'actions COMPLET, BFS par couches de temps jusqu'a l'echeance ; -1 si infaisable. */
    static int bruteForce(ExecState from) {
        ExecState init = from.planningCopy(null);
        List<ExecState> layer = new ArrayList<>(List.of(init));
        for (int t = init.t; t <= init.deadline() + 1; t++) {
            Map<String, ExecState> seen = new LinkedHashMap<>();
            Deque<ExecState> q = new ArrayDeque<>(layer);
            for (ExecState s : layer) seen.put(s.key(), s);
            List<ExecState> next = new ArrayList<>();
            while (!q.isEmpty()) {
                ExecState s = q.poll();
                if (s.outcome() == ExecState.Outcome.SUCCESS) return s.finishTime();
                if (s.outcome() == ExecState.Outcome.FAILED) continue;
                for (Action a : s.legalActions()) {
                    ExecState c = s.copy();
                    if (a.type() == ActionType.WAIT) { c.waitTick(); next.add(c); }
                    else { c.apply(a); if (seen.putIfAbsent(c.key(), c) == null) q.add(c); }
                }
            }
            Map<String, ExecState> dedup = new LinkedHashMap<>();
            for (ExecState s : next) dedup.putIfAbsent(s.key(), s);
            layer = new ArrayList<>(dedup.values());
            if (layer.isEmpty()) return -1;
        }
        return -1;
    }

    /** Etat intermediaire deterministe : quelques actions legales tirees au hasard (graine) depuis l'etat initial. */
    static ExecState walk(Instance in, long seed, int steps) {
        ExecState s = ExecState.initial(in.scenario); s.beginTick();
        Random r = new Random(seed);
        for (int i = 0; i < steps && s.outcome() == ExecState.Outcome.ONGOING; i++) {
            List<Action> l = s.legalActions();
            Action a = l.get(r.nextInt(l.size()));
            s.apply(a);
        }
        return s;
    }
}
