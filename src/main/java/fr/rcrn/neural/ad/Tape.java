package fr.rcrn.neural.ad;

import java.util.ArrayList;

/** Ruban d'enregistrement du graphe de calcul (un par thread). */
public final class Tape {
    private static final ThreadLocal<Tape> CUR = ThreadLocal.withInitial(Tape::new);
    private final ArrayList<Mat> nodes = new ArrayList<>();

    private Tape() { }

    public static Tape get() { return CUR.get(); }

    /** Vide le ruban (à appeler avant chaque nouvel exemple). */
    public static void reset() { CUR.get().nodes.clear(); }

    public static int size() { return CUR.get().nodes.size(); }

    static void record(Mat m) { if (m.back != null) CUR.get().nodes.add(m); }

    /** Rétropropagation depuis un scalaire. */
    public static void backward(Mat loss) {
        if (loss.v.length != 1) throw new IllegalArgumentException("la perte doit être un scalaire");
        if (!loss.needsGrad) return;
        loss.g[0] = 1.0;
        ArrayList<Mat> n = CUR.get().nodes;
        for (int i = n.size() - 1; i >= 0; i--) n.get(i).back.run();
    }
}
