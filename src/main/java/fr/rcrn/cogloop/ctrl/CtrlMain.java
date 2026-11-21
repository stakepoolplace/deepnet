package fr.rcrn.cogloop.ctrl;

import fr.rcrn.cogloop.env.*;
import fr.rcrn.cogloop.env.agent.*;
import fr.rcrn.cogloop.env.eval.Evaluation;

import java.io.*;
import java.lang.management.ManagementFactory;
import java.nio.file.*;
import java.util.*;
import java.util.concurrent.*;
import java.util.function.Supplier;

/**
 * Pilote MVP 2. Commandes :
 *   train  <arms|ALL> <seedFrom> <seedTo>   : entraine (3 fils max) et ecrit models/<ARM>_s<seed>.bin
 *   eval   <arms|ALL> <seedFrom> <seedTo>   : execution LIBRE sur VAL_ID, VAL_CAL, TEST + controles ; results/ctrl_eval.csv, ctrl_runs.csv
 *   analyze <arms|ALL> <seedFrom> <seedTo>  : contrefactuels de but, retention, hypotheses, temps CPU ; results/ctrl_cf.csv ...
 * A lancer sous : flock -w 43200 /tmp/deepnet-heavy.lock java -Xmx6g -XX:ActiveProcessorCount=3 ...
 */
public final class CtrlMain {
    static String tag = "";
    /** Version : -Dctrl.v=2b (MVP 2b) ; defaut = MVP 2. */
    static final boolean V2B = "2b".equals(System.getProperty("ctrl.v"));
    static final Path OUT = Paths.get("experiments/cogloop/ctrl/results"), MODELS = Paths.get(V2B ? "experiments/cogloop/ctrl/models_2b" : "experiments/cogloop/ctrl/models");

    static List<Arm> arms(String s) { return s.equals("ALL") ? List.of(Arm.values()) : Arrays.stream(s.split(",")).map(Arm::valueOf).toList(); }

    public static void main(String[] a) throws Exception {
        Files.createDirectories(OUT); Files.createDirectories(MODELS);
        String cmd = a[0]; List<Arm> arms = arms(a[1]); int s0 = Integer.parseInt(a[2]), s1 = Integer.parseInt(a[3]);
        tag = (V2B ? "_2b" : "") + "_s" + s0 + "-" + s1;
        switch (cmd) {
            case "train" -> train(arms, s0, s1);
            case "eval" -> eval(arms, s0, s1);
            case "analyze" -> CtrlAnalysis.run(arms, s0, s1);
            default -> throw new IllegalArgumentException(cmd);
        }
    }

    public static Trainer.Config config() { return V2B ? Trainer.Config.v2b() : new Trainer.Config(); }
    public static File modelFile(Arm arm, int seed) { return MODELS.resolve(arm + "_s" + seed + ".bin").toFile(); }

    static void train(List<Arm> arms, int s0, int s1) throws Exception {
        long t0 = System.currentTimeMillis();
        Map<String, List<Instance>> sets = DataSets.all();
        if (V2B) DataSets.addExtra2(sets);
        List<Instance> pool = DataSets.trainPool(sets);
        System.out.printf("jeux construits (%d s) : pool d'entrainement %d instances%n", (System.currentTimeMillis() - t0) / 1000, pool.size());
        Trainer.Config cfg = config();
        Map<Boolean, List<List<Step>>> expert = new HashMap<>();
        for (boolean useGoal : new boolean[]{true, false}) {
            if (arms.stream().noneMatch(x -> x.useGoal == useGoal)) continue;
            long tc = System.currentTimeMillis();
            ExecutorService ex = Executors.newFixedThreadPool(3);
            List<Future<List<Step>>> fs = new ArrayList<>();
            for (Instance in : pool) fs.add(ex.submit(() -> Collector.expert(in, useGoal, cfg.labelBudget)));
            List<List<Step>> l = new ArrayList<>(); int steps = 0;
            for (var f : fs) { List<Step> s = f.get(); l.add(s); steps += s.size(); }
            ex.shutdown();
            expert.put(useGoal, l);
            System.out.printf("donnees expertes (useGoal=%b) : %d episodes, %d pas (%d s)%n", useGoal, l.size(), steps, (System.currentTimeMillis() - tc) / 1000);
        }
        ExecutorService ex = Executors.newFixedThreadPool(3);
        List<Future<?>> fs = new ArrayList<>();
        for (int seed = s0; seed <= s1; seed++) for (Arm arm : arms) {
            final int sd = seed; final Arm ar = arm;
            if (modelFile(ar, sd).exists()) { System.out.printf("[%s s%d] modele deja entraine (pilote) : reutilise%n", ar, sd); continue; }
            fs.add(ex.submit(() -> {
                try {
                    long t = System.currentTimeMillis();
                    PrintStream log = new PrintStream(new FileOutputStream(OUT.resolve("train" + (V2B ? "2b" : "") + "_" + ar + "_s" + sd + ".log").toFile()), true);
                    CtrlNet net = Trainer.train(ar, sd, expert.get(ar.useGoal), pool, cfg, log);
                    Trainer.save(net, modelFile(ar, sd));
                    log.printf("TERMINE en %d s%n", (System.currentTimeMillis() - t) / 1000);
                    System.out.printf("[%s s%d] entraine en %d s%n", ar, sd, (System.currentTimeMillis() - t) / 1000);
                } catch (Exception e) { throw new RuntimeException(e); }
            }));
        }
        for (var f : fs) f.get();
        ex.shutdown();
    }

    public static CtrlNet loadNet(Arm arm, int seed) throws IOException {
        CtrlNet net = Trainer.newNet(arm, seed, config());
        Trainer.load(net, modelFile(arm, seed));
        return net;
    }

    static boolean novelForm(Instance i) { return i.family == Family.LATTICE || i.family == Family.SKIP; }

    static void eval(List<Arm> arms, int s0, int s1) throws Exception {
        Map<String, List<Instance>> sets = EvalMainSets.base();
        StringBuilder csv = new StringBuilder("jeu;groupe;" + Evaluation.header() + ";cpu_ms_episode\n");
        StringBuilder raw = new StringBuilder("jeu;agent;graine;instance;famille;nNeeded;statut;succes;fin;optimum;echeance;actions;passes;rejets;interruption;chgt_but\n");
        Map<String, Supplier<Agent>> controls = new LinkedHashMap<>();
        controls.put("GREEDY_LOCAL", GreedyAgent::new);
        for (int b : new int[]{100, 300, 1000, 5000}) { final int bb = b; controls.put("SEARCH_B" + b, () -> new SearchAgent(bb)); }
        for (String set : (Boolean.getBoolean("ctrl.valonly") ? List.of("VAL_ID", "VAL_CAL") : List.of("VAL_ID", "VAL_CAL", "TEST"))) {
            List<Instance> inst = sets.get(set);
            for (var e : controls.entrySet()) {
                List<Evaluation.Run> runs = Evaluation.run(inst, e.getValue(), 1, 3, Renderer.Paraphrases.TRAIN);
                write(csv, raw, set, e.getKey(), 0, runs, 1, Double.NaN);
            }
            for (int seed = s0; seed <= s1; seed++) for (Arm arm : arms) {
                CtrlNet net = loadNet(arm, seed);
                final String nm = arm + "_s" + seed;
                List<Evaluation.Run> runs = Evaluation.run(inst, () -> Blind.wrap(new CtrlAgent(net, nm)), 1, 3, Renderer.Paraphrases.TRAIN);
                write(csv, raw, set, nm, seed, runs, 1, Double.NaN);
                Evaluation.Agg g = Evaluation.aggregate(nm, runs, 1);
                System.out.printf("%s %-14s succes=%.3f [%.3f,%.3f] passes=%.0f rejets=%.2f contraintes=%.2f interr=%.3f but=%.3f%n", set, nm, g.rate(), g.lo(), g.hi(), g.meanEvals(), g.meanRejected(), g.constraintRate(), g.rateInterr(), g.rateGoal());
            }
        }
        Files.writeString(OUT.resolve("ctrl_eval" + tag + ".csv"), csv.toString());
        Files.writeString(OUT.resolve("ctrl_runs" + tag + ".csv"), raw.toString());
    }

    static void write(StringBuilder csv, StringBuilder raw, String set, String label, int seed, List<Evaluation.Run> runs, int seeds, double cpu) {
        Map<String, List<Evaluation.Run>> groups = new LinkedHashMap<>();
        groups.put("ALL", runs);
        if (set.equals("TEST")) {
            groups.put("TAILLE(formes connues)", runs.stream().filter(r -> !novelForm(r.instance())).toList());
            groups.put("FORME(inedite)", runs.stream().filter(r -> novelForm(r.instance())).toList());
        }
        for (var g : groups.entrySet()) csv.append(set).append(';').append(g.getKey()).append(';').append(Evaluation.csv(Evaluation.aggregate(label, g.getValue(), seeds))).append(";").append(cpu).append('\n');
        for (Evaluation.Run r : runs) {
            EpisodeResult x = r.result();
            raw.append(String.join(";", set, label, "" + seed, r.instance().id, r.instance().family.name(), "" + r.instance().nNeeded, x.status(), "" + x.success(), "" + x.finishTime(),
                    "" + r.instance().optimum, "" + x.deadline(), "" + x.actionCost(), "" + x.evaluations(), "" + x.rejected(), "" + x.hasInterruption(), "" + x.hasGoalChange())).append('\n');
        }
    }

    static double cpuMs() { return ManagementFactory.getThreadMXBean().getCurrentThreadCpuTime() / 1e6; }
}
