package fr.rcrn.cogloop.memory;

import fr.rcrn.cogloop.memory.bench.*;

import java.util.*;

final class MemoryTestSupport {
    private MemoryTestSupport() {}

    static EpisodeRecord rec(int i, double[] x, double y) {
        double[] sit = Arrays.copyOfRange(x, 0, 3), goal = Arrays.copyOfRange(x, 3, 5), dec = Arrays.copyOfRange(x, 5, x.length);
        return new EpisodeRecord("e" + i, sit, goal, dec, y, 0.5, new EpisodeRecord.Provenance("SRC" + (i % 3), "inst" + i, i % 7, i));
    }

    static double[] randomX(Random r, int f) { double[] x = new double[f]; for (int i = 0; i < f; i++) x[i] = r.nextDouble(); return x; }

    /** Pool synthetique (sans solveur) : regret = fonction deterministe des traits ; 3 sources. */
    static Stream.PoolData synthPool(int n, long seed) {
        Random r = new Random(seed);
        Map<String, List<Decision>> m = new LinkedHashMap<>();
        for (String src : new String[] { Pool.SEARCH, Pool.GREEDY, Pool.RANDOM }) {
            List<Decision> l = new ArrayList<>();
            for (int i = 0; i < n; i++) {
                double[] sit = randomX(r, 6), goal = randomX(r, 3), dec = randomX(r, 10);
                int reg = src.equals(Pool.RANDOM) ? (int) Math.round(8 * Math.min(1, dec[4] * 0.7 + sit[1] * 0.3)) : (dec[4] > 0.8 ? 1 : 0);
                l.add(new Decision(src, "i" + i, i % 20, sit, goal, dec, dec[4], reg));
            }
            m.put(src, l);
        }
        return new Stream.PoolData(m);
    }
}
