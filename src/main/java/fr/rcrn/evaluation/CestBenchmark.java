package fr.rcrn.evaluation;

import fr.rcrn.neural.*;
import fr.rcrn.world.cest.*;

import com.fasterxml.jackson.databind.ObjectMapper;

import java.io.File;
import java.lang.management.ManagementFactory;
import java.util.*;
import java.util.concurrent.*;
import java.util.function.Consumer;

/**
 * Benchmark CEST : A (RCRN initial), B (routeur à contextes prédéfinis), C (contextes émergents), D (émergents + mémoire).
 * Mêmes données, même budget d'entraînement (epochs, lot, optimiseur) ; budgets de paramètres rapportés (leur écart est une propriété
 * des architectures comparées, pas ajusté). Jeux de test fixes, jamais utilisés pour l'entraînement, la sélection ni la conception.
 */
public final class CestBenchmark {
    public static final List<String> TESTS_MAIN = List.of("IID", "NEW_SURFACE", "CONTROL_COMPUTE", "CONTROL_LOOKUP", "COMPOSITIONAL", "CONVENTION");

    public static final class RunResult {
        public String variant, regime;
        public long seed, params;
        public double trainSeconds, allocatedMB, validation;
        public int bestEpoch;
        public boolean finite = true;
        public final Map<String, Double> m = new LinkedHashMap<>();
        public final Map<String, boolean[]> flags = new LinkedHashMap<>();
    }

    private final int n, epochs;
    private final Consumer<String> log;

    public CestBenchmark(int n, int epochs, Consumer<String> log) { this.n = n; this.epochs = epochs; this.log = log; }

    private static void put(RunResult r, String prefix, CestMetrics.Result x, boolean diag) {
        r.m.put(prefix + ".end_to_end", x.endToEnd());
        r.m.put(prefix + ".context_emergence", x.contextEmergence());
        r.m.put(prefix + ".context_composition", x.contextComposition());
        r.m.put(prefix + ".context_return", x.contextReturn());
        r.m.put(prefix + ".steps", x.steps);
        r.m.put(prefix + ".context_nodes", x.contextNodes);
        r.m.put(prefix + ".graph_nodes", x.graphNodes);
        r.m.put(prefix + ".inference_ms", x.inferMillis);
        r.m.put(prefix + ".exec_errors", (double) x.errors / Math.max(1, x.episodes));
        if (diag) {
            r.m.put(prefix + ".skill_accuracy", x.skillAccuracy());
            r.m.put(prefix + ".operation_accuracy", x.operationAccuracy());
            r.m.put(prefix + ".operand_accuracy", x.operandAccuracy());
            r.m.put(prefix + ".attention_relevance", x.attentionRelevance());
            r.m.put(prefix + ".attention_relevance_no_context", x.attentionRelevanceAblated());
        }
        for (Map.Entry<String, int[]> e : x.byFamily.entrySet()) r.m.put(prefix + ".family." + e.getKey(), (double) e.getValue()[0] / e.getValue()[1]);
        for (Map.Entry<String, int[]> e : x.skillByFamily.entrySet()) r.m.put(prefix + ".skill_family." + e.getKey(), (double) e.getValue()[0] / e.getValue()[1]);
        boolean[] f = new boolean[x.flags.size()];
        for (int i = 0; i < f.length; i++) f[i] = x.flags.get(i);
        r.flags.put(prefix, f);
    }

    public RunResult run(CestConfig.Variant variant, long seed, CestData.Regime regime) throws Exception {
        CestConfig cfg = new CestConfig();
        cfg.variant = variant;
        cfg.seed = seed;
        CestModel model = new CestModel(cfg);
        CestData data = new CestData(seed, n, regime);
        RunResult r = new RunResult();
        r.variant = variant.name();
        r.regime = regime.name();
        r.seed = seed;
        r.params = model.parameterCount();
        com.sun.management.ThreadMXBean tmx = (com.sun.management.ThreadMXBean) ManagementFactory.getThreadMXBean();
        long tid = Thread.currentThread().getId();
        long a0 = tmx.getThreadAllocatedBytes(tid);
        ModelTrainer.History h = CestTraining.train(model, data, epochs, true, null);
        r.allocatedMB = (tmx.getThreadAllocatedBytes(tid) - a0) / 1e6;
        r.trainSeconds = h.millis / 1000.0;
        r.validation = h.bestValidation;
        r.bestEpoch = h.bestEpoch;
        r.finite = h.allFinite;
        if (regime == CestData.Regime.MAIN) {
            for (String t : TESTS_MAIN) put(r, t, CestMetrics.evaluate(model, data.tests.get(t), true, !t.equals("CONVENTION")), !t.equals("CONVENTION"));
            CestMetrics.Result conv = CestMetrics.evaluate(model, data.tests.get("CONVENTION"), true, false);
            r.m.put("CONVENTION.context_reuse", conv.contextReuse());
            r.m.put("CONVENTION.demo_accuracy", conv.family("CONV_DEMO"));
            if (variant == CestConfig.Variant.D_EMERGENT_MEMORY) {                       // ablation : même modèle, mémoire désactivée au test
                CestMetrics.Result nm = CestMetrics.evaluate(model, data.tests.get("CONVENTION"), false, false);
                r.m.put("CONVENTION_NO_MEMORY.context_reuse", nm.contextReuse());
                r.m.put("CONVENTION_NO_MEMORY.end_to_end", nm.endToEnd());
                boolean[] f = new boolean[nm.flags.size()];
                for (int i = 0; i < f.length; i++) f[i] = nm.flags.get(i);
                r.flags.put("CONVENTION_NO_MEMORY", f);
            }
            if (seed == 1) CestModelSerializer.save(model, new File("experiments/models/cest_" + variant.name() + ".json"));
        } else {
            put(r, "TEMPORAL_RELWORDS", CestMetrics.evaluate(model, data.tests.get("TEMPORAL_RELWORDS"), true, true), true);
            put(r, "IID_PHYSICAL", CestMetrics.evaluate(model, filterFamilies(data.tests.get("IID"), Set.of("EXPLICIT", "IMPLICIT_PHYS", "NO_COMPUTE")), true, true), true);
        }
        return r;
    }

    private static List<CestSession> filterFamilies(List<CestSession> in, Set<String> fams) {
        List<CestSession> out = new ArrayList<>();
        for (CestSession s : in) if (fams.contains(s.episodes.get(0).family)) out.add(s);
        return out;
    }

    private File cache(CestConfig.Variant v, long seed, CestData.Regime reg) {
        return new File("experiments/runs/cest/" + reg + "_" + v + "_seed" + seed + "_n" + n + "_e" + epochs + ".json");
    }

    public List<RunResult> runAll(List<CestConfig.Variant> variants, long[] seeds, CestData.Regime regime, int threads) throws Exception {
        ExecutorService ex = Executors.newFixedThreadPool(threads);
        List<Future<RunResult>> fs = new ArrayList<>();
        List<String> names = new ArrayList<>();
        ObjectMapper om = new ObjectMapper();
        try {
            for (long seed : seeds) for (CestConfig.Variant v : variants) {
                names.add(v + " graine=" + seed);
                fs.add(ex.submit(() -> {
                    File f = cache(v, seed, regime);
                    if (f.exists()) return om.readValue(f, RunResult.class);
                    RunResult r = run(v, seed, regime);
                    f.getParentFile().mkdirs();
                    om.writeValue(f, r);
                    if (log != null) log.accept(String.format("terminé %s %s graine=%d (%.0fs) e2e=%s", regime, v, seed, r.trainSeconds, r.m.get("IID.end_to_end")));
                    return r;
                }));
            }
            List<RunResult> out = new ArrayList<>();
            for (int i = 0; i < fs.size(); i++) {
                try { out.add(fs.get(i).get()); }
                catch (ExecutionException e) { System.out.println("ÉCHEC " + names.get(i) + " : " + e.getCause()); e.getCause().printStackTrace(System.out); }
            }
            return out;
        } finally {
            ex.shutdownNow();
        }
    }
}
