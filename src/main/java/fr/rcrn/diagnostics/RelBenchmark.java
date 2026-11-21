package fr.rcrn.diagnostics;

import fr.rcrn.diagnostics.TransferBenchmark.Spec;
import fr.rcrn.evaluation.RelationalTraining;
import fr.rcrn.neural.*;
import fr.rcrn.world.cest.*;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;

import java.io.File;
import java.nio.file.Files;
import java.util.*;
import java.util.concurrent.*;

/**
 * Protocole RELATIONAL_RELIABILITY (experiments/focus/RELATIONAL_RELIABILITY_PREREGISTRATION.md) : 7 bras x 10 graines, même budget (24 epochs ; B2x3 : 72),
 * dernier instantané (aucune sélection). Commandes : train arms= seeds= threads= | eval arms= seeds= threads= | robust arms= seeds= | report.
 */
public final class RelBenchmark {
    private RelBenchmark() { }

    static final double LAMBDA = 1.0;
    static final int EPOCHS = TransferBenchmark.EPOCHS, N = TransferBenchmark.N;

    public record Arm(String key, String label, Spec spec, boolean structural, RelationalTraining.Mode mode, int mult, boolean roles, boolean exempt) {
        public Arm(String key, String label, Spec spec, boolean structural, RelationalTraining.Mode mode, int mult, boolean roles) { this(key, label, spec, structural, mode, mult, roles, false); }
        public Arm(String key, String label, Spec spec, boolean structural, RelationalTraining.Mode mode, int mult) { this(key, label, spec, structural, mode, mult, false); }
    }

    static Spec relabel(Spec s, String label) {
        return new Spec(label, s.factored(), s.mask(), s.zoom(), s.emergence(), s.memory(), s.nameDropout(), s.recursive(), s.activeSet(), s.structure(), s.vector(), s.goalAttention(), s.jointStop(), s.relEps(), s.focusEps(), s.reachCount());
    }

    public static final LinkedHashMap<String, Arm> ARMS = new LinkedHashMap<>();
    static {
        add("A2", "Z0RW-A2", TransferBenchmark.SPEC_A, false, RelationalTraining.Mode.NONE, 1);
        add("B2", "Z0RW-GA-B2", TransferBenchmark.SPEC_B, false, RelationalTraining.Mode.NONE, 1);
        add("C", "Z0RW-GA-C", TransferBenchmark.SPEC_B, false, RelationalTraining.Mode.CONSISTENCY, 1);
        add("D", "Z0RW-GA-D", TransferBenchmark.SPEC_B, true, RelationalTraining.Mode.NONE, 1);
        add("E", "Z0RW-GA-E", TransferBenchmark.SPEC_B, true, RelationalTraining.Mode.CONSISTENCY, 1);
        add("Cp", "Z0RW-GA-Cp", TransferBenchmark.SPEC_B, false, RelationalTraining.Mode.SUPERVISED_AUGMENTATION, 1);
        add("B3", "Z0RW-GA-B3", TransferBenchmark.SPEC_B, false, RelationalTraining.Mode.NONE, 3);
        // intégration (INTEGRATION_PREREGISTRATION.md) : F1 = corpus de D + augmentation supervisée ; F2 = corpus de D + liaison rôle/entité
        add("F1", "Z0RW-GA-F1", TransferBenchmark.SPEC_B, true, RelationalTraining.Mode.SUPERVISED_AUGMENTATION, 1);
        ARMS.put("DX", new Arm("DX", "Z0RW-GA-DX", relabel(TransferBenchmark.SPEC_B, "Z0RW-GA-DX"), true, RelationalTraining.Mode.NONE, 1, false, true));
        ARMS.put("DXT", new Arm("DXT", "Z0RW-GA-DXT", relabel(TransferBenchmark.SPEC_B, "Z0RW-GA-DXT"), true, RelationalTraining.Mode.NONE, 1, false, true));
        ARMS.put("F2", new Arm("F2", "Z0RW-GA-F2", relabel(TransferBenchmark.SPEC_B, "Z0RW-GA-F2"), true, RelationalTraining.Mode.NONE, 1, true));
    }
    static void add(String key, String label, Spec base, boolean structural, RelationalTraining.Mode mode, int mult) { ARMS.put(key, new Arm(key, label, relabel(base, label), structural, mode, mult)); }

    static File modelFile(String label, long seed) { return new File("experiments/models/transfer_" + label + "_physical_seed" + seed + ".json"); }
    static File trainMeta(String label, long seed) { return new File("experiments/runs/rel/train_" + label + "_seed" + seed + ".json"); }
    static File evalFile(String label, long seed) { return new File("experiments/runs/rel/eval_" + label + "_seed" + seed + ".json"); }
    static File robustFile(String label, long seed) { return new File("experiments/runs/rel/robust_" + label + "_seed" + seed + ".json"); }

    /** Sessions d'entraînement d'un bras pour une graine (D, E : 1000 sessions d'origine tirées uniformément + 500 structurelles). */
    public static List<CestSession> sessions(Arm a, CestData data, long seed) {
        fr.rcrn.evaluation.CestTraining.Recipe r = a.key().equals("DXT") ? fr.rcrn.evaluation.CestTraining.Recipe.STRUCTURAL_TEMPORAL
                : a.structural() ? fr.rcrn.evaluation.CestTraining.Recipe.STRUCTURAL_CORPUS : fr.rcrn.evaluation.CestTraining.Recipe.BASELINE;
        return fr.rcrn.evaluation.CestTraining.sessionsFor(r, data, seed);
    }

    static void trainOne(Arm a, long seed) throws Exception {
        File mf = modelFile(a.label(), seed), meta = trainMeta(a.label(), seed);
        if (mf.exists() && meta.exists()) return;
        long t0 = System.nanoTime();
        CestConfig cfg = TransferBenchmark.configOf(a.spec(), seed);
        if (a.roles()) cfg.roleBinding = true;
        if (a.exempt()) cfg.dropoutExemptGoalPred = true;
        CestModel m = new CestModel(cfg);
        CestData data = new CestData(seed, N, CestData.Regime.PHYSICAL_ONLY);
        List<CestSession> ses = sessions(a, data, seed);
        List<ModelTrainer.Sample> samples = RelationalTraining.samples(m, ses, data.exposure, a.mode(), LAMBDA, seed);
        ModelTrainer.History h = ModelTrainer.train(m.ps, samples, EPOCHS * a.mult(), cfg.batchSize, cfg.lr, cfg.clipNorm, cfg.seed, null, 2, null);   // validate = null : dernier instantané
        CestModelSerializer.save(m, mf);
        Map<String, Object> r = new LinkedHashMap<>();
        r.put("arm", a.key()); r.put("seed", seed); r.put("sessions", ses.size()); r.put("epochs", EPOCHS * a.mult()); r.put("params", m.parameterCount());
        r.put("train_seconds", (System.nanoTime() - t0) / 1e9); r.put("final_epoch_loss", h.epochLoss.get(h.epochLoss.size() - 1)); r.put("all_finite", h.allFinite);
        meta.getParentFile().mkdirs();
        new ObjectMapper().writeValue(meta, r);
        System.out.println("terminé " + a.label() + " graine " + seed + " en " + (long) ((System.nanoTime() - t0) / 1e9) + " s ; perte finale " + h.epochLoss.get(h.epochLoss.size() - 1));
    }

    // ---------------------------------------------------------------------------------------------------------------- évaluation
    static void evalOne(Arm a, long seed, Map<String, List<GoalGenerator.GoalEpisode>> g, Map<String, List<GoalGenerator.GoalEpisode>> h, List<CestScenario> val) throws Exception {
        File f = evalFile(a.label(), seed);
        if (f.exists() || !modelFile(a.label(), seed).exists()) return;
        CestModel m = CestModelSerializer.load(modelFile(a.label(), seed));
        GoalBenchmark.Config c = new GoalBenchmark.Config(30, List.of(GoalGenerator.Cond.STD), List.of());
        Map<String, Double> r = new LinkedHashMap<>(GoalBenchmark.evaluate(m, g, c));
        for (Map.Entry<String, Double> e : GoalBenchmark.evaluate(m, h, c).entrySet()) r.put(e.getKey(), e.getValue());
        ChainEval.Agg v = ChainEval.run(m, val, "v");
        r.put("VAL.e2e", v.mean("e2e")); r.put("VAL.stop", v.mean("premature"));
        Map<String, Double> nr = TransferBenchmark.evalPhysical(m, new CestData(seed, N, CestData.Regime.PHYSICAL_ONLY));
        for (String k : List.of("S1.free", "PHYS_IID.free", "NO_COMPUTE.free", "CONTROL_LOOKUP.free")) r.put("NR." + k, nr.getOrDefault(k, Double.NaN));
        f.getParentFile().mkdirs();
        new ObjectMapper().writeValue(f, r);
        System.out.println("évalué " + a.label() + " graine " + seed);
    }

    static void robustOne(Arm a, long seed, Map<String, List<GoalGenerator.GoalEpisode>> t, GoalBenchmark.Config c) throws Exception {
        File f = robustFile(a.label(), seed);
        if (f.exists() || !modelFile(a.label(), seed).exists()) return;
        CestModel m = CestModelSerializer.load(modelFile(a.label(), seed));
        f.getParentFile().mkdirs();
        new ObjectMapper().writeValue(f, GoalBenchmark.evaluate(m, t, c));
        System.out.println("robustesse " + a.label() + " graine " + seed);
    }

    // ---------------------------------------------------------------------------------------------------------------- main
    static List<Arm> arms(Map<String, String> a) {
        List<Arm> l = new ArrayList<>();
        for (String k : a.getOrDefault("arms", String.join(",", ARMS.keySet())).split(",")) l.add(ARMS.get(k.trim()));
        return l;
    }

    static long[] seeds(Map<String, String> a) { return Arrays.stream(a.getOrDefault("seeds", "1,2,3,4,5,6,7,8,9,10").split(",")).mapToLong(x -> Long.parseLong(x.trim())).toArray(); }

    public static void main(String[] argv) throws Exception {
        String cmd = argv[0];
        Map<String, String> a = GoalBenchmark.args(argv);
        int threads = Integer.parseInt(a.getOrDefault("threads", "3"));
        ExecutorService ex = Executors.newFixedThreadPool(threads);
        List<Future<?>> fs = new ArrayList<>();
        if (cmd.equals("train")) {
            System.out.println("TRAIN arms=" + a.getOrDefault("arms", "tous") + " graines=" + Arrays.toString(seeds(a)) + " régime physical, dernier instantané");
            for (Arm arm : arms(a)) for (long s : seeds(a)) fs.add(ex.submit(() -> { trainOne(arm, s); return null; }));
        } else if (cmd.equals("eval")) {
            Map<String, List<GoalGenerator.GoalEpisode>> g = GoalGenerator.build(List.of(GoalGenerator.Cond.STD), 30), h = GoalGenerator.buildH(30);
            List<CestScenario> val = SeedSelection.validationSet(20);
            System.out.println("EVAL jeux G " + g.size() + " cellules, H " + h.size() + " cellules, validation " + val.size());
            for (Arm arm : arms(a)) for (long s : seeds(a)) fs.add(ex.submit(() -> { evalOne(arm, s, g, h, val); return null; }));
        } else if (cmd.equals("robust")) {
            List<GoalGenerator.Cond> conds = List.of(GoalGenerator.Cond.STD, GoalGenerator.Cond.NEWID, GoalGenerator.Cond.TOPO, GoalGenerator.Cond.NEWID_TOPO);
            Map<String, List<GoalGenerator.GoalEpisode>> t = GoalGenerator.build(conds, 30);
            GoalBenchmark.Config c = new GoalBenchmark.Config(30, conds, List.of("G-1", "G-3", "G-8"));
            for (Arm arm : arms(a)) for (long s : seeds(a)) fs.add(ex.submit(() -> { robustOne(arm, s, t, c); return null; }));
        } else if (cmd.equals("report")) {
            RelReport.report(seeds(a));
        }
        for (Future<?> f : fs) f.get();
        ex.shutdown();
    }
}
