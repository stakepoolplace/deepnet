package fr.rcrn.cogloop.memory;

import fr.rcrn.neural.ad.Mat;
import fr.rcrn.neural.ad.Tape;

import java.util.*;

/**
 * APPRENTISSAGE HORS LIGNE : rejeu des episodes RETENUS qui met a jour les poids (tete g et cles Wk) du modele associatif. C'est la seule
 * "consolidation" au sens des poids. Composant separe, desactivable (enabled=false : aucun poids ne bouge). Budget fixe : steps pas d'Adam
 * sur des lots de `batch` episodes tires dans la memoire, avec `refs` autres episodes comme memoire de reference (leave-batch-out).
 */
public final class ReplayConsolidator {
    private final boolean enabled;
    private final int batch, refs;
    private final double lr;
    private final Random rng;

    public ReplayConsolidator(boolean enabled, int batch, int refs, double lr, long seed) {
        this.enabled = enabled; this.batch = batch; this.refs = refs; this.lr = lr; this.rng = new Random(seed);
    }
    public boolean enabled() { return enabled; }

    /** Retourne la perte moyenne des pas effectues (NaN si rien n'est fait). */
    public double replay(AssociativeModel model, EpisodicMemory memory, int steps) {
        if (!enabled || steps <= 0 || memory.size() < 4) return Double.NaN;
        List<EpisodicMemory.Entry> es = memory.entries();
        int n = es.size();
        double total = 0; int done = 0;
        for (int s = 0; s < steps; s++) {
            int b = Math.min(batch, Math.max(1, n / 2)), m = Math.min(refs, n - b);
            int[] perm = shuffled(n);
            double[][] xb = new double[b][], xm = new double[m][]; double[] yb = new double[b], ym = new double[m];
            for (int i = 0; i < b; i++) { EpisodeRecord r = es.get(perm[i]).record(); xb[i] = r.vector(); yb[i] = r.consequence; }
            for (int i = 0; i < m; i++) { EpisodeRecord r = es.get(perm[b + i]).record(); xm[i] = r.vector(); ym[i] = r.consequence; }
            Tape.reset();
            model.store.zeroGrad();
            Mat loss = model.replayLoss(xb, yb, xm, ym);
            Tape.backward(loss);
            model.store.clipGlobalNorm(5.0);
            model.store.adamStep(lr);
            total += loss.scalar(); done++;
        }
        Tape.reset();
        model.bump();
        return total / done;
    }

    private int[] shuffled(int n) {
        int[] p = new int[n];
        for (int i = 0; i < n; i++) p[i] = i;
        for (int i = n - 1; i > 0; i--) { int j = rng.nextInt(i + 1); int t = p[i]; p[i] = p[j]; p[j] = t; }
        return p;
    }
}
