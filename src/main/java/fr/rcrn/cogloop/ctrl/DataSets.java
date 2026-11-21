package fr.rcrn.cogloop.ctrl;

import fr.rcrn.cogloop.env.*;
import fr.rcrn.cogloop.env.eval.EvalMain;

import java.util.*;

/** Jeux de l'experience : ceux du MVP 0 (cellule calibree n=18, marge 0,05) + variantes structurelles d'ENTRAINEMENT (tailles 8 a 12, graine 4004). */
public final class DataSets {
    private DataSets() {}
    public static final int TEST_N = 18; public static final double SLACK = 0.05;
    public static final long SEED_EXTRA = 4004L;
    public static final int EXTRA_COUNT = 300, EXTRA_LO = 8, EXTRA_HI = 12;

    public static Map<String, List<Instance>> all() {
        Map<String, List<Instance>> m = EvalMain.buildSets(TEST_N, SLACK);
        Set<Long> forb = new HashSet<>();
        for (List<Instance> l : m.values()) for (Instance i : l) forb.add(i.signature);
        Generator.Spec sp = new Generator.Spec(Split.TRAIN).sizes(EXTRA_LO, EXTRA_HI).slack(SLACK).families(Family.CHAIN_FORK, Family.LAYERED, Family.DIAMOND);
        List<Instance> extra = new ArrayList<>();
        for (int i = 0; i < EXTRA_COUNT; i++) { Instance in = Generator.generate(sp, SEED_EXTRA, i, forb); forb.add(in.signature); extra.add(in); }
        m.put("EXTRA", extra);
        return m;
    }
    public static List<Instance> trainPool(Map<String, List<Instance>> m) { List<Instance> l = new ArrayList<>(m.get("TRAIN")); l.addAll(m.get("EXTRA")); return l; }
}
