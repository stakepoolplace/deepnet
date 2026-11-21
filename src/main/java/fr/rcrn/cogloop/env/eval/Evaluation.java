package fr.rcrn.cogloop.env.eval;

import fr.rcrn.cogloop.env.*;
import java.util.*;
import java.util.concurrent.*;
import java.util.function.Supplier;

/** Execution d'un agent sur un jeu d'instances (fils bornes) et agregation des metriques. */
public final class Evaluation {
    private Evaluation() {}

    public record Run(Instance instance, EpisodeResult result) {}

    /** Execute `seeds` graines d'agent par instance ; `threads` <= 3. */
    public static List<Run> run(List<Instance> instances, Supplier<Agent> factory, int seeds, int threads, Renderer.Paraphrases para) {
        ExecutorService ex = Executors.newFixedThreadPool(Math.min(3, threads));
        List<Future<Run>> fs = new ArrayList<>();
        for (Instance in : instances) for (int s = 1; s <= seeds; s++) {
            final int seed = s;
            fs.add(ex.submit(() -> new Run(in, Episode.run(in.scenario, in.id, factory.get(), seed, para, 7000L + seed))));
        }
        List<Run> out = new ArrayList<>();
        try { for (Future<Run> f : fs) out.add(f.get()); } catch (Exception e) { throw new RuntimeException(e); } finally { ex.shutdown(); }
        return out;
    }

    public record Agg(String label, int n, int successes, double rate, double lo, double hi, double meanActions, double meanEvals, double meanWaits,
                      double constraintRate, double meanRejected, double meanRatioToOptimum, double seedSd, int nInterr, double rateInterr,
                      int nGoal, double rateGoal, int nPlain, double ratePlain, double blockSd) {}

    public static Agg aggregate(String label, List<Run> runs, int seeds) {
        int n = runs.size(), k = 0, cr = 0, rej = 0, ni = 0, ki = 0, ng = 0, kg = 0, np = 0, kp = 0;
        double act = 0, ev = 0, wt = 0, ratio = 0; int nr = 0;
        for (Run r : runs) {
            EpisodeResult e = r.result();
            if (e.success()) { k++; ratio += (double) e.finishTime() / r.instance().optimum; nr++; }
            if (e.constraintRespecting()) cr++;
            rej += e.rejected(); act += e.actionCost(); ev += e.evaluations(); wt += e.waits();
            if (e.hasInterruption()) { ni++; if (e.success()) ki++; }
            if (e.hasGoalChange()) { ng++; if (e.success()) kg++; }
            if (!e.hasInterruption() && !e.hasGoalChange()) { np++; if (e.success()) kp++; }
        }
        double[] w = Stats.wilson(k, n);
        // variance entre graines d'agent (taux par graine) et entre blocs d'instances (20 instances)
        Map<Long, int[]> bySeed = new TreeMap<>();
        for (Run r : runs) { int[] c = bySeed.computeIfAbsent(r.result().agentSeed(), x -> new int[2]); c[1]++; if (r.result().success()) c[0]++; }
        double[] sr = bySeed.values().stream().mapToDouble(c -> (double) c[0] / c[1]).toArray();
        Map<Integer, int[]> byBlock = new TreeMap<>();
        Map<String, Integer> idx = new LinkedHashMap<>();
        for (Run r : runs) idx.putIfAbsent(r.instance().id, idx.size());
        for (Run r : runs) { int[] c = byBlock.computeIfAbsent(idx.get(r.instance().id) / 20, x -> new int[2]); c[1]++; if (r.result().success()) c[0]++; }
        double[] br = byBlock.values().stream().filter(c -> c[1] >= 10 * seeds).mapToDouble(c -> (double) c[0] / c[1]).toArray();
        return new Agg(label, n, k, (double) k / n, w[0], w[1], act / n, ev / n, wt / n, (double) cr / n, (double) rej / n, nr == 0 ? Double.NaN : ratio / nr,
                Stats.sd(sr), ni, ni == 0 ? Double.NaN : (double) ki / ni, ng, ng == 0 ? Double.NaN : (double) kg / ng, np, np == 0 ? Double.NaN : (double) kp / np, Stats.sd(br));
    }

    public static String header() {
        return "label;n;succes;taux;wilson_lo;wilson_hi;actions_moy;evals_moy;waits_moy;contraintes_ok;rejets_moy;ratio_opt_moy;sd_graines;n_interr;taux_interr;n_but;taux_but;n_plain;taux_plain;sd_blocs";
    }
    public static String csv(Agg a) {
        return String.format(Locale.ROOT, "%s;%d;%d;%.4f;%.4f;%.4f;%.2f;%.1f;%.2f;%.4f;%.3f;%.3f;%.4f;%d;%.4f;%d;%.4f;%d;%.4f;%.4f", a.label(), a.n(), a.successes(), a.rate(), a.lo(), a.hi(),
                a.meanActions(), a.meanEvals(), a.meanWaits(), a.constraintRate(), a.meanRejected(), a.meanRatioToOptimum(), a.seedSd(), a.nInterr(), a.rateInterr(), a.nGoal(), a.rateGoal(),
                a.nPlain(), a.ratePlain(), a.blockSd());
    }
}
