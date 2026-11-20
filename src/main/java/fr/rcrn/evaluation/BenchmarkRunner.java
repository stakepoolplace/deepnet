package fr.rcrn.evaluation;

import java.io.File;
import java.nio.file.Files;
import java.util.*;

/**
 * Lance les benchmarks et écrit le rapport :
 *   java -cp ... fr.rcrn.evaluation.BenchmarkRunner temporal --seeds 5 --epochs 30 --threads 6 --out experiments/report_temporal.md
 */
public final class BenchmarkRunner {
    private BenchmarkRunner() { }

    private static final double[] T975 = { 0, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262 };

    public static double[] meanCi(List<Double> xs) {
        int n = xs.size();
        double m = 0;
        for (double x : xs) m += x;
        m /= n;
        if (n < 2) return new double[] { m, 0 };
        double v = 0;
        for (double x : xs) v += (x - m) * (x - m);
        double sd = Math.sqrt(v / (n - 1));
        double t = n - 1 < T975.length ? T975[n - 1] : 1.96;
        return new double[] { m, t * sd / Math.sqrt(n), sd };
    }

    public static void main(String[] args) throws Exception {
        String task = args.length > 0 ? args[0] : "temporal";
        int seeds = 5, epochs = 30, threads = 4, trainPerDepth = 800;
        String out = "experiments/report_" + task + ".md";
        String only = null;
        for (int i = 1; i < args.length - 1; i += 2) {
            switch (args[i]) {
                case "--seeds" -> seeds = Integer.parseInt(args[i + 1]);
                case "--epochs" -> epochs = Integer.parseInt(args[i + 1]);
                case "--threads" -> threads = Integer.parseInt(args[i + 1]);
                case "--train-per-depth" -> trainPerDepth = Integer.parseInt(args[i + 1]);
                case "--out" -> out = args[i + 1];
                case "--only" -> only = args[i + 1];
                default -> throw new IllegalArgumentException("option inconnue : " + args[i]);
            }
        }
        if (task.equals("temporal")) {
            long[] sd = new long[seeds];
            for (int i = 0; i < seeds; i++) sd[i] = i + 1;
            TemporalBenchmark b = new TemporalBenchmark(epochs, trainPerDepth, s -> System.out.println(s));
            List<String> variants = only == null ? TemporalBenchmark.VARIANTS : Arrays.asList(only.split(","));
            List<TemporalBenchmark.RunResult> res = b.runAll(variants, sd, threads);
            String md = temporalReport(res, epochs, trainPerDepth, seeds);
            new File(out).getParentFile().mkdirs();
            Files.writeString(new File(out).toPath(), md);
            System.out.println(md);
        } else if (task.equals("cest") || task.equals("cest-strict")) {
            boolean strict = task.equals("cest-strict");
            CestBenchmark b = new CestBenchmark(trainPerDepth == 800 ? 500 : trainPerDepth, epochs, s -> System.out.println(s));
            long[] sd = new long[seeds];
            for (int i = 0; i < seeds; i++) sd[i] = i + 1;
            List<fr.rcrn.neural.CestConfig.Variant> vs = new ArrayList<>(Arrays.asList(fr.rcrn.neural.CestConfig.Variant.values()));
            if (only != null) { vs.clear(); for (String x : only.split(",")) vs.add(fr.rcrn.neural.CestConfig.Variant.valueOf(x)); }
            List<CestBenchmark.RunResult> res = b.runAll(vs, sd, strict ? fr.rcrn.world.cest.CestData.Regime.PHYSICAL_ONLY : fr.rcrn.world.cest.CestData.Regime.MAIN, threads);
            int nn = trainPerDepth == 800 ? 500 : trainPerDepth;
            String md = strict ? CestReport.strict(res, nn, epochs, seeds) : CestReport.main(res, nn, epochs, seeds);
            new File(out).getParentFile().mkdirs();
            Files.writeString(new File(out).toPath(), md);
            System.out.println(md);
        } else if (task.equals("capabilities")) {
            String md = capabilityReport(seeds, epochs, threads);
            new File(out).getParentFile().mkdirs();
            Files.writeString(new File(out).toPath(), md);
            System.out.println(md);
        } else {
            throw new IllegalArgumentException("tâche inconnue : " + task);
        }
    }

    static String temporalReport(List<TemporalBenchmark.RunResult> res, int epochs, int trainPerDepth, int seeds) {
        StringBuilder sb = new StringBuilder();
        sb.append("# Benchmark du raisonnement temporel récursif\n\n");
        sb.append(String.format("Graines : %d · epochs : %d · scénarios d'entraînement : %d (profondeurs 1–3, domaine transport, couples vus uniquement)\n\n", seeds, epochs, trainPerDepth * 3));
        sb.append("Exactitude = réponse (heure) exacte, moyenne sur les graines ± IC95 (loi de Student) ; jeux de test fixes (graines de test jamais utilisées pour l'entraînement ni la sélection).\n\n");
        sb.append("| Variante | paramètres | " + String.join(" | ", TemporalBenchmark.TESTS) + " |\n|---|---|" + "---|".repeat(TemporalBenchmark.TESTS.size()) + "\n");
        Map<String, List<TemporalBenchmark.RunResult>> by = new LinkedHashMap<>();
        for (TemporalBenchmark.RunResult r : res) by.computeIfAbsent(r.variant, k -> new ArrayList<>()).add(r);
        for (Map.Entry<String, List<TemporalBenchmark.RunResult>> e : by.entrySet()) {
            StringBuilder row = new StringBuilder("| " + e.getKey() + " | " + e.getValue().get(0).params + " |");
            for (String t : TemporalBenchmark.TESTS) {
                List<Double> xs = new ArrayList<>();
                for (TemporalBenchmark.RunResult r : e.getValue()) xs.add(100 * r.accuracy.get(t));
                double[] mc = meanCi(xs);
                row.append(String.format(" %.1f ± %.1f |", mc[0], mc[1]));
            }
            sb.append(row).append("\n");
        }
        sb.append("\n## Réutilisation récursive (profondeur ≥ 2 : réponse juste ET concept dérivé réutilisé comme opérande)\n\n| Variante | ");
        sb.append(String.join(" | ", TemporalBenchmark.TESTS)).append(" |\n|---|").append("---|".repeat(TemporalBenchmark.TESTS.size())).append("\n");
        for (Map.Entry<String, List<TemporalBenchmark.RunResult>> e : by.entrySet()) {
            if (e.getValue().get(0).reuse.isEmpty()) continue;
            StringBuilder row = new StringBuilder("| " + e.getKey() + " |");
            for (String t : TemporalBenchmark.TESTS) {
                List<Double> xs = new ArrayList<>();
                for (TemporalBenchmark.RunResult r : e.getValue()) xs.add(100 * r.reuse.get(t));
                row.append(String.format(" %.1f ± %.1f |", meanCi(xs)[0], meanCi(xs)[1]));
            }
            sb.append(row).append("\n");
        }
        sb.append("\n## Coûts (moyenne sur les graines)\n\n| Variante | entraînement (s) | inférence (ms/scénario) | nœuds du graphe | étapes de raisonnement | epoch retenu | gradients finis |\n|---|---|---|---|---|---|---|\n");
        for (Map.Entry<String, List<TemporalBenchmark.RunResult>> e : by.entrySet()) {
            List<Double> tr = new ArrayList<>(), inf = new ArrayList<>(), nodes = new ArrayList<>(), steps = new ArrayList<>(), be = new ArrayList<>();
            boolean fin = true;
            for (TemporalBenchmark.RunResult r : e.getValue()) { tr.add(r.trainSeconds); inf.add(r.inferMillis); nodes.add(r.avgNodes); steps.add(r.avgSteps); be.add((double) r.bestEpoch); fin &= r.finite; }
            sb.append(String.format("| %s | %.0f | %.2f | %.1f | %.2f | %.1f | %s |\n", e.getKey(), meanCi(tr)[0], meanCi(inf)[0], meanCi(nodes)[0], meanCi(steps)[0], meanCi(be)[0], fin ? "oui" : "NON"));
        }
        sb.append("\n## Exactitude par profondeur (moyenne sur les graines ; chaque jeu = blocs de profondeurs croissantes)\n\n");
        sb.append("| Variante | jeu | profondeurs | exactitude par profondeur (%) |\n|---|---|---|---|\n");
        for (Map.Entry<String, List<TemporalBenchmark.RunResult>> e : by.entrySet()) {
            for (String t : TemporalBenchmark.TESTS) {
                boolean deep = t.startsWith("DEPTH");
                int[] depths = deep ? new int[] { 4, 5, 6 } : new int[] { 1, 2, 3 };
                int per = e.getValue().get(0).flags.get(t).length / depths.length;
                StringBuilder row = new StringBuilder();
                for (int di = 0; di < depths.length; di++) {
                    double sum = 0;
                    for (TemporalBenchmark.RunResult r : e.getValue()) {
                        int ok = 0;
                        for (int i = di * per; i < (di + 1) * per; i++) if (r.flags.get(t)[i]) ok++;
                        sum += 100.0 * ok / per;
                    }
                    row.append(String.format("%s%.0f", di == 0 ? "" : " / ", sum / e.getValue().size()));
                }
                sb.append(String.format("| %s | %s | %s | %s |\n", e.getKey(), t, deep ? "4 / 5 / 6" : "1 / 2 / 3", row));
            }
        }
        // comparaisons appariées C vs autres (mêmes scénarios, mêmes graines)
        sb.append("\n## Comparaisons appariées (C_RCRN contre chaque variante, scénario par scénario, graines cumulées)\n\n| Variante | jeu | C meilleur | C pire | p (test des signes) |\n|---|---|---|---|---|\n");
        List<TemporalBenchmark.RunResult> cRuns = by.getOrDefault("C_RCRN", List.of());
        for (Map.Entry<String, List<TemporalBenchmark.RunResult>> e : by.entrySet()) {
            if (e.getKey().equals("C_RCRN")) continue;
            for (String t : TemporalBenchmark.TESTS) {
                int better = 0, worse = 0;
                for (TemporalBenchmark.RunResult c : cRuns) for (TemporalBenchmark.RunResult o : e.getValue()) {
                    if (o.seed != c.seed) continue;
                    boolean[] a = c.flags.get(t), b = o.flags.get(t);
                    for (int i = 0; i < a.length; i++) { if (a[i] && !b[i]) better++; if (!a[i] && b[i]) worse++; }
                }
                sb.append(String.format("| %s | %s | %d | %d | %s |\n", e.getKey(), t, better, worse, pStr(signP(better, worse))));
            }
        }
        sb.append("\n_Les scénarios d'une même graine ne sont pas indépendants entre graines ; le test des signes est indicatif._\n");
        return sb.toString();
    }

    public static double signPublic(int b, int c) { return signP(b, c); }

    static double signP(int b, int c) {
        int n = b + c;
        if (n == 0) return 1.0;
        int k = Math.min(b, c);
        double lp = 0, cum = 0;
        for (int i = 0; i <= k; i++) {
            lp = lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1) - n * Math.log(2);
            cum += Math.exp(lp);
        }
        return Math.min(1.0, 2 * cum);
    }

    private static String pStr(double p) { return p < 1e-4 ? "<1e-4" : String.format("%.4f", p); }

    private static double lgamma(double x) {
        double[] c = { 76.18009172947146, -86.50532032941677, 24.01409824083091, -1.231739572450155, 0.1208650973866179e-2, -0.5395239384953e-5 };
        double y = x, t = x + 5.5;
        t -= (x + 0.5) * Math.log(t);
        double ser = 1.000000000190015;
        for (double cj : c) ser += cj / ++y;
        return -t + Math.log(2.5066282746310005 * ser / x);
    }

    // ----------------------------------------------------------------------------------------- autres capacités
    static String capabilityReport(int seeds, int epochs, int threads) throws Exception {
        java.util.concurrent.ExecutorService ex = java.util.concurrent.Executors.newFixedThreadPool(threads);
        StringBuilder sb = new StringBuilder("# Benchmarks des autres capacités\n\n");
        sb.append(String.format("Graines : %d. Moyenne ± IC95 (Student). Jeux de test à graines fixes, séparés de l'entraînement et de la validation.\n\n", seeds));

        // ---- contexte
        List<java.util.concurrent.Future<Map<String, Double>>> fc = new ArrayList<>();
        List<String> cv = List.of("C_RCRN", "D_sans_attention_contextuelle");
        for (String v : cv) for (int s = 1; s <= seeds; s++) { final int sd = s; fc.add(ex.submit(() -> CapabilityBenchmarks.context(v, sd, 40))); }
        sb.append("## Pertinence contextuelle (précision@k des concepts activés ; contextes jamais vus : BUS × dans / en mouvement)\n\n");
        sb.append("| Variante | paramètres | contextes vus | contextes inédits | recouvrement entre contextes (0 = distincts) |\n|---|---|---|---|---|\n");
        int idx = 0;
        for (String v : cv) {
            List<Double> a = new ArrayList<>(), b = new ArrayList<>(), c = new ArrayList<>();
            double params = 0;
            for (int s = 0; s < seeds; s++) { Map<String, Double> m = fc.get(idx++).get(); a.add(100 * m.get("relevance_seen_combos")); b.add(100 * m.get("relevance_unseen_combos")); c.add(m.get("activation_overlap_between_contexts")); params = m.get("params"); }
            sb.append(String.format("| %s | %.0f | %.1f ± %.1f | %.1f ± %.1f | %.2f ± %.2f |\n", v, params, meanCi(a)[0], meanCi(a)[1], meanCi(b)[0], meanCi(b)[1], meanCi(c)[0], meanCi(c)[1]));
        }

        // ---- connaissance
        List<java.util.concurrent.Future<Map<String, Double>>> fk = new ArrayList<>();
        for (int s = 1; s <= seeds; s++) { final int sd = s; fk.add(ex.submit(() -> CapabilityBenchmarks.knowledge(sd, 40))); }
        sb.append("\n## Connaissances : relations, composition, contradictions (jeux de test = combinaisons jamais vues à l'entraînement)\n\n| Métrique | valeur (moyenne ± IC95) | n de test |\n|---|---|---|\n");
        Map<String, List<Double>> km = new LinkedHashMap<>();
        for (java.util.concurrent.Future<Map<String, Double>> f : fk) for (Map.Entry<String, Double> e : f.get().entrySet()) km.computeIfAbsent(e.getKey(), k -> new ArrayList<>()).add(e.getValue());
        for (String k : List.of("relation_prediction_accuracy", "relation_prediction_positives", "relation_prediction_negatives", "concept_composition_accuracy",
                "contradiction_detection_accuracy", "contradiction_detection_symbolic_validator")) {
            double[] mc = meanCi(km.get(k).stream().map(x -> 100 * x).collect(java.util.stream.Collectors.toList()));
            String n = k.startsWith("relation") ? "relation_test_n" : k.startsWith("concept") ? "composition_test_n" : "contradiction_test_n";
            sb.append(String.format("| %s | %.1f ± %.1f | %.0f |\n", k, mc[0], mc[1], km.get(n).get(0)));
        }
        sb.append(String.format("\nParamètres du modèle de connaissance : %.0f ; entraînement %.0f s par graine.\n", km.get("params").get(0), meanCi(km.get("trainSeconds"))[0]));
        sb.append("`contradiction_detection_symbolic_validator` est le VALIDATEUR déterministe du graphe (pas un modèle neuronal) : il sert d'étalon et de contrôle des étiquettes.\n");

        // ---- planification
        List<String> pv = CapabilityBenchmarks.PLAN_VARIANTS;
        Map<String, List<java.util.concurrent.Future<Map<String, Map<String, Double>>>>> fp = new LinkedHashMap<>();
        for (String v : pv) {
            List<java.util.concurrent.Future<Map<String, Map<String, Double>>>> l = new ArrayList<>();
            for (int s = 1; s <= seeds; s++) { final int sd = s; l.add(ex.submit(() -> CapabilityBenchmarks.planning(v, sd, epochs, 250))); }
            fp.put(v, l);
        }
        sb.append("\n## Planification (déroulement dans le simulateur ; validité = toutes les actions proposées sont exécutables ; succès = but atteint)\n\n");
        sb.append("| Variante | paramètres | jeu | plan valide (%) | but atteint (%) | pas valides (%) |\n|---|---|---|---|---|---|\n");
        for (String v : pv) {
            List<Map<String, Map<String, Double>>> runs = new ArrayList<>();
            for (java.util.concurrent.Future<Map<String, Map<String, Double>>> f : fp.get(v)) runs.add(f.get());
            for (String t : CapabilityBenchmarks.PLAN_TESTS) {
                List<Double> val = new ArrayList<>(), suc = new ArrayList<>(), st = new ArrayList<>();
                for (Map<String, Map<String, Double>> r : runs) { val.add(100 * r.get(t).get("plan_validity_rate")); suc.add(100 * r.get(t).get("goal_success_rate")); st.add(100 * r.get(t).get("step_validity")); }
                sb.append(String.format("| %s | %.0f | %s | %.1f ± %.1f | %.1f ± %.1f | %.1f ± %.1f |\n", v, runs.get(0).get("meta").get("params"), t,
                        meanCi(val)[0], meanCi(val)[1], meanCi(suc)[0], meanCi(suc)[1], meanCi(st)[0], meanCi(st)[1]));
            }
        }
        ex.shutdown();
        return sb.toString();
    }
}
