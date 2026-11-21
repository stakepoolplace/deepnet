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
    public static List<Instance> trainPool(Map<String, List<Instance>> m) { List<Instance> l = new ArrayList<>(m.get("TRAIN")); l.addAll(m.get("EXTRA")); if (m.containsKey("EXTRA2")) l.addAll(m.get("EXTRA2")); return l; }

    /** MVP 2b : variantes d'ENTRAINEMENT de tailles couvrant la gamme du test (13 a 20 taches necessaires), graine 6006, signatures disjointes de tout jeu de validation/test. */
    public static final long SEED_EXTRA2 = 6006L; public static final int EXTRA2_COUNT = 150, EXTRA2_LO = 13, EXTRA2_HI = 20;
    public static void addExtra2(Map<String, List<Instance>> m) {
        Set<Long> forb = new HashSet<>();
        for (List<Instance> l : m.values()) for (Instance i : l) forb.add(i.signature);
        Generator.Spec sp = new Generator.Spec(Split.TRAIN).sizes(EXTRA2_LO, EXTRA2_HI).slack(SLACK).families(Family.CHAIN_FORK, Family.LAYERED, Family.DIAMOND);
        List<Instance> l = new ArrayList<>();
        for (int i = 0; i < EXTRA2_COUNT; i++) { Instance in = Generator.generate(sp, SEED_EXTRA2, i, forb); forb.add(in.signature); l.add(in); }
        m.put("EXTRA2", l);
    }
}
