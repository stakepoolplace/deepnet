package fr.rcrn.icl;

import java.util.*;
import java.util.stream.*;

/**
 * V21 — ACQ-01 réplication (PREREGISTRATION_V21_ACQ01_REP.md) : cycle d'acquisition cumulative, graines 101–150 (disjointes de 1–5), filtre d'irréductibilité fixé
 * (Acq01Test.irreducible, 300 tirages maximum), coûts totaux (découverte + construction de la bibliothèque comprises). CLI : Acq01Rep <graine_début> <graine_fin> <tâches/étape> <budget>.
 */
public final class Acq01Rep {
    public static void main(String[] a) throws Exception {
        int s0 = Integer.parseInt(a[0]), s1 = Integer.parseInt(a[1]), T = Integer.parseInt(a[2]); long budget = Long.parseLong(a[3]); String[] modes = { "LIB", "NOLIB", "BIGBUDGET" };
        Acq01Test.sigs(new Acq01(1));
        Map<String, List<double[]>> res = new LinkedHashMap<>(); for (String m : modes) res.put(m, Collections.synchronizedList(new ArrayList<>()));
        List<long[]> jobs = new ArrayList<>(); for (long s = s0; s <= s1; s++) for (int mi = 0; mi < modes.length; mi++) jobs.add(new long[] { s, mi });
        jobs.parallelStream().forEach(j -> { double[] c = Acq01Test.cycle(j[0], modes[(int) j[1]], T, budget); double[] d = Arrays.copyOf(c, c.length + 1); d[c.length] = j[0]; res.get(modes[(int) j[1]]).add(d); System.out.printf("RUN seed=%d mode=%s s1=%.3f s2=%.3f s3=%.3f cout1=%.0f cout2=%.0f cout3=%.0f reuse=%.3f fausses=%.0f%n", j[0], modes[(int) j[1]], c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]); });
        Map<String, Map<Long, double[]>> by = new HashMap<>(); for (String m : modes) { Map<Long, double[]> mm = new TreeMap<>(); for (double[] d : res.get(m)) mm.put((long) d[8], d); by.put(m, mm); }
        for (String m : modes) { Map<Long, double[]> mm = by.get(m); double[] mean = new double[8]; for (double[] d : mm.values()) for (int k = 0; k < 8; k++) mean[k] += d[k] / mm.size(); double tot = mean[3] + mean[4] + mean[5];
            System.out.printf("MOYENNE %-9s n=%d etape1=%.3f etape2=%.3f etape3=%.3f | evaluations/tache : %.0f / %.0f / %.0f ; total par tache-trio=%.0f ; reutilisation=%.3f ; fausses_generalisations=%.1f%n", m, mm.size(), mean[0], mean[1], mean[2], mean[3], mean[4], mean[5], tot * 3, mean[6], mean[7]); }
        // différence appariée LIB − NOLIB (étape 3) : intervalle bootstrap 95 %
        List<Long> seeds = new ArrayList<>(by.get("LIB").keySet()); double[] dif = new double[seeds.size()], difBig = new double[seeds.size()]; for (int i = 0; i < seeds.size(); i++) { dif[i] = by.get("LIB").get(seeds.get(i))[2] - by.get("NOLIB").get(seeds.get(i))[2]; difBig[i] = by.get("LIB").get(seeds.get(i))[2] - by.get("BIGBUDGET").get(seeds.get(i))[2]; }
        System.out.printf("DIFF LIB-NOLIB etape3 = %.3f IC95 [%.3f ; %.3f]%n", mean(dif), boot(dif, 0.025), boot(dif, 0.975)); System.out.printf("DIFF LIB-BIGBUDGET etape3 = %.3f IC95 [%.3f ; %.3f]%n", mean(difBig), boot(difBig, 0.025), boot(difBig, 0.975));
        double libCost = 0, bigCost = 0; for (long s : seeds) { double[] l = by.get("LIB").get(s), b = by.get("BIGBUDGET").get(s); libCost += (l[3] + l[4] + l[5]) * 3 * T; bigCost += (b[3] + b[4] + b[5]) * 3 * T; } // coût total sur toutes les tâches (3 étapes × T)
        double libSolved = 0, bigSolved = 0; for (long s : seeds) { double[] l = by.get("LIB").get(s), b = by.get("BIGBUDGET").get(s); libSolved += (l[0] + l[1] + l[2]) * T; bigSolved += (b[0] + b[1] + b[2]) * T; }
        System.out.printf("COUT_TOTAL (evaluations, toutes tâches, découverte et construction comprises) LIB=%.0f BIGBUDGET=%.0f ; par tâche résolue LIB=%.0f BIGBUDGET=%.0f%n", libCost, bigCost, libCost / Math.max(1, libSolved), bigCost / Math.max(1, bigSolved));
    }
    static double mean(double[] x) { double s = 0; for (double v : x) s += v; return s / x.length; }
    static double boot(double[] x, double q) { Random r = new Random(7); double[] m = new double[2000]; for (int i = 0; i < m.length; i++) { double s = 0; for (int k = 0; k < x.length; k++) s += x[r.nextInt(x.length)]; m[i] = s / x.length; } Arrays.sort(m); return m[(int) (q * (m.length - 1))]; }
}
