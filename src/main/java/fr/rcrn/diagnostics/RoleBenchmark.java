package fr.rcrn.diagnostics;

import fr.rcrn.diagnostics.TransferBenchmark.Spec;
import fr.rcrn.evaluation.RelationalTraining;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.Tape;
import fr.rcrn.reasoning.CestReasoner;
import fr.rcrn.world.cest.*;
import fr.rcrn.world.cest.BindingGenerator.Cell;

import com.fasterxml.jackson.databind.ObjectMapper;

import java.io.File;
import java.util.*;
import java.util.concurrent.*;

/**
 * Protocole « liaison rôle / entité » (experiments/roles/PREREGISTRATION.md). Bras entraînés ici : B2K, RB, RBK, RBd ; références A2 et B2 : modèles existants
 * (copiés dans experiments/roles/models). Commandes : train arms= seeds= threads= | eval arms= seeds= threads= | report.
 * Budget commun : 24 époques, dernier instantané, aucune sélection.
 */
public final class RoleBenchmark {
    private RoleBenchmark() { }

    static final int EPOCHS = TransferBenchmark.EPOCHS, N = TransferBenchmark.N, K_SESSIONS = 500, TEST_N = 100;
    public static final File DIR = new File("experiments/roles");

    public record Arm(String key, String label, boolean binding, boolean raw, boolean kCorpus, boolean trained) { }

    public static final LinkedHashMap<String, Arm> ARMS = new LinkedHashMap<>();
    static {
        ARMS.put("A2", new Arm("A2", "Z0RW-A2", false, true, false, false));
        ARMS.put("B2", new Arm("B2", "Z0RW-GA-B2", false, true, false, false));
        ARMS.put("B2K", new Arm("B2K", "Z0RW-GA-B2K", false, true, true, true));
        ARMS.put("RB", new Arm("RB", "Z0RW-GA-RB", true, true, false, true));
        ARMS.put("RBK", new Arm("RBK", "Z0RW-GA-RBK", true, true, true, true));
        ARMS.put("RBd", new Arm("RBd", "Z0RW-GA-RBd", true, false, false, true));
    }

    static File modelFile(Arm a, long seed) { return new File(DIR, "models/transfer_" + a.label() + "_physical_seed" + seed + ".json"); }
    static File trainMeta(Arm a, long seed) { return new File(DIR, "runs/train_" + a.label() + "_seed" + seed + ".json"); }
    static File evalFile(Arm a, long seed) { return new File(DIR, "runs/eval_" + a.label() + "_seed" + seed + ".json"); }

    static CestConfig configOf(Arm a, long seed) {
        CestConfig cfg = TransferBenchmark.configOf(TransferBenchmark.SPEC_B, seed);
        cfg.roleBinding = a.binding();
        cfg.roleRawTokens = a.raw();
        return cfg;
    }

    /** Sessions d'un bras : corpus d'origine (1500) ; bras K : 1000 sessions d'origine (sous-échantillon uniforme, graine 1000 + s) + 500 sessions de liaison. */
    public static List<CestSession> sessions(Arm a, CestData data, long seed) {
        List<CestSession> s = new ArrayList<>(data.train);
        if (!a.kCorpus()) return s;
        Collections.shuffle(s, new Random(1000 + seed));
        List<CestSession> out = new ArrayList<>(s.subList(0, 1000));
        out.addAll(BindingGenerator.trainSessions(seed, K_SESSIONS));
        return out;
    }

    static void trainOne(Arm a, long seed) throws Exception {
        File mf = modelFile(a, seed), meta = trainMeta(a, seed);
        if (mf.exists() && meta.exists()) return;
        long t0 = System.nanoTime();
        CestConfig cfg = configOf(a, seed);
        CestModel m = new CestModel(cfg);
        CestData data = new CestData(seed, N, CestData.Regime.PHYSICAL_ONLY);
        List<CestSession> ses = sessions(a, data, seed);
        List<ModelTrainer.Sample> samples = RelationalTraining.samples(m, ses, data.exposure, RelationalTraining.Mode.NONE, 1.0, seed);
        ModelTrainer.History h = ModelTrainer.train(m.ps, samples, EPOCHS, cfg.batchSize, cfg.lr, cfg.clipNorm, cfg.seed, null, 2, null);
        CestModelSerializer.save(m, mf);
        Map<String, Object> r = new LinkedHashMap<>();
        r.put("arm", a.key()); r.put("seed", seed); r.put("sessions", ses.size()); r.put("epochs", EPOCHS); r.put("params", m.parameterCount());
        r.put("train_seconds", (System.nanoTime() - t0) / 1e9); r.put("final_epoch_loss", h.epochLoss.get(h.epochLoss.size() - 1)); r.put("all_finite", h.allFinite);
        meta.getParentFile().mkdirs();
        new ObjectMapper().writeValue(meta, r);
        System.out.println("terminé " + a.label() + " graine " + seed + " en " + (long) ((System.nanoTime() - t0) / 1e9) + " s ; perte finale " + h.epochLoss.get(h.epochLoss.size() - 1));
    }

    // ------------------------------------------------------------------------------------------------------------------ évaluation
    record Outcome(boolean correct, int node) { }

    static List<Outcome> run(CestModel m, List<CestScenario> eps) {
        CestReasoner rr = new CestReasoner(m);
        List<Outcome> out = new ArrayList<>();
        for (CestScenario s : eps) {
            Tape.reset();
            CestReasoner.Episode e = rr.run(s, null, CestReasoner.Mode.FREE, false);
            int node = -1;
            if (e.answerNode != null && e.answerNode.startsWith("F")) node = Integer.parseInt(e.answerNode.substring(1));
            out.add(new Outcome(e.finished && !e.executionError && e.correct, node));
        }
        return out;
    }

    static double acc(List<Outcome> o) { int c = 0; for (Outcome x : o) if (x.correct()) c++; return (double) c / o.size(); }

    static final List<Cell> INV_CELLS = List.of(Cell.IID_V, Cell.SEEN_D, Cell.NEWENT_E, Cell.MIXED);

    static Map<String, Double> evalModel(CestModel m, Map<Cell, List<CestScenario>> tests, CestData data) {
        Map<String, Double> r = new LinkedHashMap<>();
        for (Cell c : Cell.values()) {
            List<Outcome> base = run(m, tests.get(c));
            r.put("cell." + c.name(), acc(base));
            if (INV_CELLS.contains(c)) {
                List<Outcome> inv = run(m, BindingGenerator.inverted(tests.get(c)));
                int pair = 0, flip = 0;
                for (int i = 0; i < base.size(); i++) {
                    if (base.get(i).correct() && inv.get(i).correct()) pair++;
                    if (base.get(i).node() != inv.get(i).node()) flip++;
                }
                r.put("inv." + c.name() + ".acc", acc(inv));
                r.put("inv." + c.name() + ".pair", (double) pair / base.size());
                r.put("inv." + c.name() + ".flip", (double) flip / base.size());
            }
        }
        // banc d'essai d'origine : NO_COMPUTE par objectif (libre + pointeur A en forçage)
        List<CestScenario> nc = TransferDiagnostics.only(TransferDiagnostics.scen(data.tests.get("IID")), "NO_COMPUTE");
        for (String goal : List.of("GOAL_LOCATE", "GOAL_IDENTIFY")) {
            List<CestScenario> l = new ArrayList<>();
            for (CestScenario s : nc) if (s.goalConcept.equals(goal)) l.add(s);
            Stages st = Stages.run(m, l, Set.of());
            r.put("nc." + goal.substring(5) + ".argA", st.ptrA());
            r.put("nc." + goal.substring(5) + ".free", st.free());
        }
        Map<String, Double> nr = TransferBenchmark.evalPhysical(m, data);
        for (String k : List.of("S1.free", "PHYS_IID.free", "NO_COMPUTE.free", "CONTROL_LOOKUP.free")) r.put("NR." + k, nr.getOrDefault(k, Double.NaN));
        return r;
    }

    static void evalOne(Arm a, long seed, Map<Cell, List<CestScenario>> tests) throws Exception {
        File f = evalFile(a, seed);
        if (f.exists() || !modelFile(a, seed).exists()) return;
        CestModel m = CestModelSerializer.load(modelFile(a, seed));
        Map<String, Double> r = evalModel(m, tests, new CestData(seed, N, CestData.Regime.PHYSICAL_ONLY));
        f.getParentFile().mkdirs();
        new ObjectMapper().writeValue(f, r);
        System.out.println("évalué " + a.label() + " graine " + seed);
    }

    static List<Arm> arms(Map<String, String> a, String dflt) {
        List<Arm> l = new ArrayList<>();
        for (String k : a.getOrDefault("arms", dflt).split(",")) l.add(ARMS.get(k.trim()));
        return l;
    }

    static long[] seeds(Map<String, String> a) { return Arrays.stream(a.getOrDefault("seeds", "1,2,3,4,5,6,7,8,9,10").split(",")).mapToLong(x -> Long.parseLong(x.trim())).toArray(); }

    static Map<String, String> args(String[] argv) {
        Map<String, String> m = new HashMap<>();
        for (int i = 1; i < argv.length; i++) { int e = argv[i].indexOf('='); if (e > 0) m.put(argv[i].substring(0, e), argv[i].substring(e + 1)); }
        return m;
    }

    public static void main(String[] argv) throws Exception {
        String cmd = argv[0];
        Map<String, String> a = args(argv);
        int threads = Integer.parseInt(a.getOrDefault("threads", "3"));
        ExecutorService ex = Executors.newFixedThreadPool(threads);
        List<Future<?>> fs = new ArrayList<>();
        if (cmd.equals("train")) {
            System.out.println("TRAIN arms=" + a.getOrDefault("arms", "B2K,RB,RBK,RBd") + " graines=" + Arrays.toString(seeds(a)));
            // ordre : graines d'abord (1-5 de tous les bras avant 6-10)
            for (long s : seeds(a)) for (Arm arm : arms(a, "B2K,RB,RBK,RBd")) if (arm.trained() && !(arm.key().equals("RBd") && s > 5)) fs.add(ex.submit(() -> { trainOne(arm, s); return null; }));
        } else if (cmd.equals("eval")) {
            Map<Cell, List<CestScenario>> tests = BindingGenerator.tests(TEST_N);
            System.out.println("EVAL cellules " + tests.keySet());
            for (long s : seeds(a)) for (Arm arm : arms(a, "A2,B2,B2K,RB,RBK,RBd")) fs.add(ex.submit(() -> { evalOne(arm, s, tests); return null; }));
        } else if (cmd.equals("report")) {
            RoleReport.report(seeds(a));
        }
        for (Future<?> f : fs) f.get();
        ex.shutdown();
    }
}
