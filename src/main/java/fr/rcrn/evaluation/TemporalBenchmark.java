package fr.rcrn.evaluation;

import fr.rcrn.evaluation.baseline.*;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.ParamStore;
import fr.rcrn.world.TemporalScenario;

import java.util.*;
import java.util.concurrent.*;
import java.util.function.Consumer;

/**
 * Benchmark du raisonnement temporel : RCRN complet (C), RCRN sans attention contextuelle (D), graphe statique (B),
 * Transformer séquentiel avec chaîne de pensée (A) et sans (A0). Mêmes données, même budget d'entraînement
 * (epochs, taille de lot, optimiseur), budgets de paramètres appariés à C (écart affiché).
 */
public final class TemporalBenchmark {
    public static final List<String> VARIANTS = List.of("C_RCRN", "C0_etat_recurrent", "D_sans_attention_contextuelle", "B_graphe_statique", "A_transformer_CoT", "A0_transformer_direct");
    public static final List<String> TESTS = List.of("IID", "COMP", "DEPTH", "DEPTH_COMP", "TRANSFER");

    public static final class RunResult {
        public String variant; public long seed;
        public long params; public double trainSeconds, inferMillis, avgNodes, avgSteps;
        public final Map<String, Double> accuracy = new LinkedHashMap<>();
        public final Map<String, Double> reuse = new LinkedHashMap<>();
        public final Map<String, boolean[]> flags = new LinkedHashMap<>();
        public double validation; public int bestEpoch; public boolean finite = true;
        public double maxGradNorm;
    }

    private final int epochs, trainPerDepth;
    private final Consumer<String> log;

    public TemporalBenchmark(int epochs, int trainPerDepth, Consumer<String> log) {
        this.epochs = epochs; this.trainPerDepth = trainPerDepth; this.log = log;
    }

    private static Map<String, List<TemporalScenario>> tests(ExperimentData d) {
        Map<String, List<TemporalScenario>> t = new LinkedHashMap<>();
        t.put("IID", d.testIid); t.put("COMP", d.testComp); t.put("DEPTH", d.testDepth);
        t.put("DEPTH_COMP", d.testDepthComp); t.put("TRANSFER", d.testTransfer);
        return t;
    }

    public RunResult run(String variant, long seed) {
        ExperimentData data = new ExperimentData(seed, trainPerDepth);
        checkNoLeak(data);
        RcrnConfig cfg = new RcrnConfig();
        cfg.seed = seed;
        RunResult rr = new RunResult();
        rr.variant = variant; rr.seed = seed;
        Map<String, List<TemporalScenario>> tests = tests(data);
        switch (variant) {
            case "C_RCRN", "C0_etat_recurrent", "D_sans_attention_contextuelle" -> runRcrn(variant, cfg, data, tests, rr);
            case "B_graphe_statique" -> runB(cfg, data, tests, rr);
            case "A_transformer_CoT" -> runA(cfg, data, tests, rr, true);
            case "A0_transformer_direct" -> runA(cfg, data, tests, rr, false);
            default -> throw new IllegalArgumentException(variant);
        }
        return rr;
    }

    private void runRcrn(String variant, RcrnConfig cfg, ExperimentData data, Map<String, List<TemporalScenario>> tests, RunResult rr) {
        if (variant.startsWith("D")) { cfg.useRelations = false; cfg.useContext = false; }
        if (variant.startsWith("C0")) cfg.useRecurrentState = true;
        RcrnModel m = new RcrnModel(cfg);
        rr.params = m.parameterCount();
        List<ModelTrainer.Sample> samples = new ArrayList<>(ModelTrainer.temporalSamples(m, data.train));
        samples.addAll(exposureRcrn(m, data.exposure));
        ModelTrainer.History h = ModelTrainer.train(m.ps, samples, epochs, cfg.batchSize, cfg.lr, cfg.clipNorm, cfg.seed,
                ps -> EvaluationMetrics.temporal(m, data.validation).accuracy(), 2, null);
        fill(rr, h);
        double nodes = 0, steps = 0, ms = 0;
        for (Map.Entry<String, List<TemporalScenario>> e : tests.entrySet()) {
            EvaluationMetrics.Temporal t = EvaluationMetrics.temporal(m, e.getValue());
            rr.accuracy.put(e.getKey(), t.accuracy());
            rr.reuse.put(e.getKey(), t.recursiveReuseAccuracy());
            rr.flags.put(e.getKey(), t.correctFlags);
            nodes += t.avgNodes; steps += t.avgSteps; ms += t.inferenceMillis;
        }
        rr.avgNodes = nodes / tests.size(); rr.avgSteps = steps / tests.size(); rr.inferMillis = ms / tests.size();
    }

    /** Exposition au vocabulaire du domaine livraison : pertes d'ancrage uniquement (aucune supervision de raisonnement). */
    private List<ModelTrainer.Sample> exposureRcrn(RcrnModel m, List<TemporalScenario> sc) {
        List<ModelTrainer.Sample> out = new ArrayList<>();
        for (TemporalScenario s : sc) out.add(() -> TemporalExposure.groundingLoss(m, s));
        return out;
    }

    private void runB(RcrnConfig cfg, ExperimentData data, Map<String, List<TemporalScenario>> tests, RunResult rr) {
        RcrnModel ref = new RcrnModel(cfg);                       // budget de référence = RCRN complet
        long target = ref.parameterCount();
        RcrnConfig bc = cfg.copy();
        long bestDiff = Long.MAX_VALUE;
        for (int d : new int[] { 32, 40, 48, 56, 64 })
            for (int hidden : new int[] { 64, 96, 128, 192, 256 }) {
                RcrnConfig c = cfg.copy(); c.d = d; c.hidden = hidden;
                long n = new TemporalBaselines.StaticGraphModel(c).ps.count();
                if (Math.abs(n - target) < bestDiff) { bestDiff = Math.abs(n - target); bc = c; }
            }
        TemporalBaselines.StaticGraphModel b = new TemporalBaselines.StaticGraphModel(bc);
        rr.params = b.ps.count();
        List<ModelTrainer.Sample> samples = new ArrayList<>(b.samples(data.train));
        samples.addAll(b.exposure(data.exposure));
        ModelTrainer.History h = ModelTrainer.train(b.ps, samples, epochs, cfg.batchSize, cfg.lr, cfg.clipNorm, cfg.seed,
                ps -> b.evaluate(data.validation).accuracy(), 2, null);
        fill(rr, h);
        double nodes = 0, ms = 0;
        for (Map.Entry<String, List<TemporalScenario>> e : tests.entrySet()) {
            EvaluationMetrics.Temporal t = b.evaluate(e.getValue());
            rr.accuracy.put(e.getKey(), t.accuracy());
            rr.flags.put(e.getKey(), t.correctFlags);
            nodes += t.avgNodes; ms += t.inferenceMillis;
        }
        rr.avgNodes = nodes / tests.size(); rr.inferMillis = ms / tests.size();
    }

    private void runA(RcrnConfig cfg, ExperimentData data, Map<String, List<TemporalScenario>> tests, RunResult rr, boolean cot) {
        long target = new RcrnModel(cfg).parameterCount();
        TemporalTokens tk = new TemporalTokens();
        int bd = 32, bl = 2, bf = 64;
        long bestDiff = Long.MAX_VALUE;
        for (int d : new int[] { 32, 40, 48, 56, 64 })
            for (int layers : new int[] { 2, 3, 4 })
                for (int dff : new int[] { 64, 96, 128, 192, 256 }) {
                    long n = TemporalBaselines.newA(tk, d, 4, layers, dff, 1).ps.count();
                    if (Math.abs(n - target) < bestDiff) { bestDiff = Math.abs(n - target); bd = d; bl = layers; bf = dff; }
                }
        SequenceTransformer a = TemporalBaselines.newA(tk, bd, 4, bl, bf, cfg.seed);
        rr.params = a.ps.count();
        List<ModelTrainer.Sample> samples = new ArrayList<>(TemporalBaselines.samplesA(a, tk, data.train, cot));
        samples.addAll(TemporalBaselines.exposureA(a, tk, data.exposure));
        ModelTrainer.History h = ModelTrainer.train(a.ps, samples, epochs, cfg.batchSize, cfg.lr, cfg.clipNorm, cfg.seed,
                ps -> TemporalBaselines.evaluateA(a, tk, data.validation, cot).accuracy(), 2, null);
        fill(rr, h);
        double steps = 0, ms = 0;
        for (Map.Entry<String, List<TemporalScenario>> e : tests.entrySet()) {
            EvaluationMetrics.Temporal t = TemporalBaselines.evaluateA(a, tk, e.getValue(), cot);
            rr.accuracy.put(e.getKey(), t.accuracy());
            rr.flags.put(e.getKey(), t.correctFlags);
            steps += t.avgSteps; ms += t.inferenceMillis;
        }
        rr.avgSteps = steps / tests.size(); rr.inferMillis = ms / tests.size();
    }

    private static void fill(RunResult rr, ModelTrainer.History h) {
        rr.trainSeconds = h.millis / 1000.0; rr.validation = h.bestValidation; rr.bestEpoch = h.bestEpoch;
        rr.finite = h.allFinite; rr.maxGradNorm = h.maxGradNorm;
    }

    private static void checkNoLeak(ExperimentData d) {
        Set<String> train = new HashSet<>();
        for (TemporalScenario s : d.train) train.add(ExperimentData.signature(s));
        for (TemporalScenario s : d.validation) train.add(ExperimentData.signature(s));
        for (Map.Entry<String, List<TemporalScenario>> e : tests(d).entrySet())
            for (TemporalScenario s : e.getValue())
                if (train.contains(ExperimentData.signature(s))) throw new IllegalStateException("fuite : scénario de test " + e.getKey() + " présent à l'entraînement");
    }

    private java.io.File cacheFile(String variant, long seed) {
        return new java.io.File("experiments/runs/temporal/" + variant + "_seed" + seed + "_e" + epochs + "_n" + trainPerDepth + ".json");
    }

    private RunResult cachedOrRun(String variant, long seed) throws Exception {
        java.io.File f = cacheFile(variant, seed);
        com.fasterxml.jackson.databind.ObjectMapper om = new com.fasterxml.jackson.databind.ObjectMapper();
        if (f.exists()) return om.readValue(f, RunResult.class);
        RunResult r = run(variant, seed);
        f.getParentFile().mkdirs();
        om.writeValue(f, r);                          // résultat sauvegardé dès la fin de l'entraînement : rien n'est perdu
        return r;
    }

    /** Exécute toutes les variantes sur toutes les graines, en parallèle ; une tâche en échec est signalée sans interrompre les autres. */
    public List<RunResult> runAll(List<String> variants, long[] seeds, int threads) throws Exception {
        ExecutorService ex = Executors.newFixedThreadPool(threads);
        List<Future<RunResult>> fs = new ArrayList<>();
        List<String> names = new ArrayList<>();
        try {
            for (long seed : seeds) for (String v : variants) {
                names.add(v + " graine=" + seed);
                fs.add(ex.submit(() -> {
                    RunResult r = cachedOrRun(v, seed);
                    if (log != null) log.accept(String.format("terminé %s graine=%d : %s (%.0fs)", v, seed, r.accuracy, r.trainSeconds));
                    return r;
                }));
            }
            List<RunResult> out = new ArrayList<>();
            for (int i = 0; i < fs.size(); i++) {
                try { out.add(fs.get(i).get()); }
                catch (ExecutionException e) { System.out.println("ÉCHEC " + names.get(i) + " : " + e.getCause()); }
            }
            return out;
        } finally {
            ex.shutdownNow();
        }
    }
}
