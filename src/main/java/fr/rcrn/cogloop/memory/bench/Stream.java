package fr.rcrn.cogloop.memory.bench;

import fr.rcrn.cogloop.memory.EpisodeRecord;

import java.util.*;

/** Flux d'episodes : decisions du pool tirees sans remise (40/25/35 % SEARCH/GREEDY/RANDOM), conséquence OBSERVEE bruitee avec probabilite nu. */
public final class Stream {
    public final Decision[] d;
    public final double[] observed;
    public final boolean[] noise;

    private Stream(Decision[] d, double[] observed, boolean[] noise) { this.d = d; this.observed = observed; this.noise = noise; }
    public int size() { return d.length; }

    /** Pool par source. */
    public record PoolData(Map<String, List<Decision>> bySource) {
        public int total() { int t = 0; for (List<Decision> l : bySource.values()) t += l.size(); return t; }
    }

    public static Stream draw(PoolData pool, Setup s, long seed) {
        Random rng = new Random(seed * 2654435761L + 11);
        int nS = (int) Math.round(s.n * s.shareSearch), nG = (int) Math.round(s.n * s.shareGreedy), nR = s.n - nS - nG;
        List<Decision> all = new ArrayList<>();
        all.addAll(sample(pool.bySource().get(Pool.SEARCH), nS, rng));
        all.addAll(sample(pool.bySource().get(Pool.GREEDY), nG, rng));
        all.addAll(sample(pool.bySource().get(Pool.RANDOM), nR, rng));
        Collections.shuffle(all, rng);
        int n = all.size();
        Decision[] d = all.toArray(new Decision[0]);
        double[] obs = new double[n]; boolean[] noise = new boolean[n];
        for (int i = 0; i < n; i++) {
            if (rng.nextDouble() < s.noise) { noise[i] = true; obs[i] = rng.nextInt(Labeler.R + 1) / (double) Labeler.R; }
            else obs[i] = d[i].cleanY();
        }
        return new Stream(d, obs, noise);
    }

    private static List<Decision> sample(List<Decision> src, int k, Random rng) {
        List<Decision> c = new ArrayList<>(src);
        Collections.shuffle(c, rng);
        return c.subList(0, Math.min(k, c.size()));
    }

    /** Episode i : observe (bruite) ou propre (bras FULL_CLEAN / oracle). Provenance = agent source, instance, pas, rang d'arrivee. */
    public EpisodeRecord record(int i, boolean clean) {
        Decision x = d[i];
        return new EpisodeRecord("e" + i, x.sit(), x.goal(), x.dec(), clean ? x.cleanY() : observed[i], x.utility(),
                new EpisodeRecord.Provenance(x.source(), x.instanceId(), x.step(), i));
    }
}
