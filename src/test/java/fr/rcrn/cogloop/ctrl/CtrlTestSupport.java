package fr.rcrn.cogloop.ctrl;

import fr.rcrn.cogloop.env.*;

import java.util.*;

final class CtrlTestSupport {
    private CtrlTestSupport() {}
    /** Petit lot d'instances deterministes (graine dediee, distincte de celles des jeux). */
    static List<Instance> sample(Split split, int n, int lo, int hi, long seed, Family... fams) {
        Generator.Spec sp = new Generator.Spec(split).sizes(lo, hi).slack(0.3);
        if (fams.length > 0) sp.families(fams);
        List<Instance> l = new ArrayList<>();
        Set<Long> seen = new HashSet<>();
        for (int i = 0; i < n; i++) { Instance in = Generator.generate(sp, seed, i, seen); seen.add(in.signature); l.add(in); }
        return l;
    }
}
