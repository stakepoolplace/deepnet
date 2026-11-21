package fr.rcrn.cogloop.memory;

import java.util.List;

/**
 * Calcule les signaux a l'ECRITURE, uniquement a partir de l'episode et de l'etat courant (memoire, modele). Aucune lecture du futur :
 * le signal d'un episode ne depend ni des episodes ulterieurs ni d'une etiquette cachee.
 */
public final class SignalComputer {
    /** Echelle fixe de la nouveaute : nov = 1 - exp(-d/NOVELTY_SCALE), d = distance euclidienne normalisee par sqrt(F). */
    public static final double NOVELTY_SCALE = 0.2;
    private SignalComputer() {}

    public static Signals compute(EpisodeRecord e, List<EpisodicMemory.Entry> memory, AssociativeModel model) {
        double[] x = e.vector();
        double pred = model.predict(x, memory);
        double surprise = Math.min(1.0, Math.abs(e.consequence - pred));
        return new Signals(surprise, clamp01(e.goalUtility), novelty(x, memory), clamp01(e.consequence));
    }

    public static double novelty(double[] x, List<EpisodicMemory.Entry> memory) {
        if (memory.isEmpty()) return 1.0;
        double best = Double.MAX_VALUE;
        for (EpisodicMemory.Entry m : memory) {
            double[] y = m.vector();
            double s = 0;
            for (int i = 0; i < x.length; i++) { double d = x[i] - y[i]; s += d * d; }
            best = Math.min(best, s);
        }
        return 1.0 - Math.exp(-Math.sqrt(best / x.length) / NOVELTY_SCALE);
    }

    static double clamp01(double v) { return v < 0 ? 0 : Math.min(v, 1); }
}
