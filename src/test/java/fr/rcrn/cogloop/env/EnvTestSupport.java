package fr.rcrn.cogloop.env;

import java.util.*;

final class EnvTestSupport {
    private EnvTestSupport() {}
    /** Petit lot d'instances deterministes (graine de test dediee, distincte de celles des jeux). */
    static List<Instance> sample(Split split, int n, int lo, int hi, long seed, Family... fams) {
        Generator.Spec sp = new Generator.Spec(split).sizes(lo, hi).slack(0.3);
        if (fams.length > 0) sp.families(fams);
        List<Instance> l = new ArrayList<>();
        Set<Long> seen = new HashSet<>();
        for (int i = 0; i < n; i++) { Instance in = Generator.generate(sp, seed, i, seen); seen.add(in.signature); l.add(in); }
        return l;
    }
    static Statement tiny(int deadline, List<String> goal) {
        // a -> b -> c ; d independant ; ressource r (cap 1) ; stock s (1)
        List<TaskSpec> t = List.of(
            new TaskSpec("a", List.of(), List.of(new Mode(2, new int[]{1})), new int[]{1}, new int[]{0}),
            new TaskSpec("b", List.of("a"), List.of(new Mode(1, new int[]{1}), new Mode(3, new int[]{0})), new int[]{0}, new int[]{0}),
            new TaskSpec("c", List.of("b"), List.of(new Mode(1, new int[]{1})), new int[]{0}, new int[]{1}),
            new TaskSpec("d", List.of(), List.of(new Mode(1, new int[]{1})), new int[]{0}, new int[]{0}));
        return new Statement(List.of(new ResourceSpec("r", 1)), List.of(new StockSpec("s", 1)), t, goal, deadline);
    }
}
