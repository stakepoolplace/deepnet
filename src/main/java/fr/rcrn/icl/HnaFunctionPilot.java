package fr.rcrn.icl;

import fr.rcrn.neural.Linear;
import fr.rcrn.neural.ad.Mat;
import fr.rcrn.neural.ad.Ops;
import fr.rcrn.neural.ad.Tape;

import java.io.PrintWriter;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;

public final class HnaFunctionPilot {
    static final int PRIMITIVE = 900, TOTAL = 2400, BATCH = 6;
    enum Mode { PRIMITIVE, LEFT, RIGHT, BALANCED }
    record Program(int[] actions, String signature) {}
    record Instrument(HnaContinuousWorld world, List<Program> seen, List<Program> held, List<Program> deep) {}
    final Hna model;
    final Linear argument;
    int calls;

    HnaFunctionPilot(long seed) {
        model = new Hna(new Hna.Config(3, 2, 24, 48, false, Hna.Exchange.FIXED), seed);
        argument = new Linear(model.params, "function.argument", 3, 24, new Random(seed + 101));
    }

    private Hna.Output invoke(List<Mat> rows, Hna.Intervention patch) {
        calls++;
        return model.forwardUnits(Ops.concatRows(rows), patch);
    }

    private Mat primitive(int action) { return model.tokens.lookup(action); }

    private Mat compose(Mat first, Mat second, int neutralGroup) {
        Hna.Intervention patch = neutralGroup < 0 ? null : new Hna.Intervention(0, neutralGroup, -1, null);
        var result = invoke(List.of(first, second, model.tokens.lookup(HcmtWorld.SEP)), patch);
        Mat sum = result.groups()[0];
        for (int i = 1; i < result.groups().length; i++) sum = Ops.add(sum, result.groups()[i]);
        return Ops.scale(Ops.sliceRows(sum, 2, 3), 1.0 / result.groups().length);
    }

    private Mat build(int[] a, Mode mode, int group) {
        return switch (mode) {
            case PRIMITIVE -> primitive(a[0]);
            case LEFT -> compose(compose(primitive(a[0]), primitive(a[1]), group), primitive(a[2]), group);
            case RIGHT -> compose(primitive(a[0]), compose(primitive(a[1]), primitive(a[2]), group), group);
            case BALANCED -> compose(compose(primitive(a[0]), primitive(a[1]), group),
                    compose(primitive(a[2]), primitive(a[3]), group), group);
        };
    }

    private Mat apply(Mat f, double[] x) {
        return apply(f, Mat.row(x));
    }

    private Mat apply(Mat f, Mat x) {
        Mat scores = invoke(List.of(f, argument.forward(x), model.tokens.lookup(HcmtWorld.Q)), null).logits();
        return Ops.sliceCols(Ops.sliceRows(scores, 2, 3), 0, 3);
    }

    static double[] exact(HnaContinuousWorld w, double[] x, int[] a) {
        for (int action : a) x = w.step(x, action);
        return x;
    }

    private static String signature(HnaContinuousWorld w, int[] actions) {
        var key = new StringBuilder();
        for (int j = 0; j < 3; j++) {
            double[] x = new double[3];
            x[j] = 1;
            for (double y : exact(w, x, actions)) key.append((int)y + 1);
        }
        return key.toString();
    }

    static Instrument instrument(long world) {
        var w = new HnaContinuousWorld(world, HnaContinuousWorld.Regime.SIGNED_PERMUTATIONS);
        var base = new HashSet<String>();
        var triple = new TreeMap<String, List<Program>>();
        var deep = new ArrayList<Program>();
        for (int a = 0; a < 6; a++) {
            base.add(signature(w, new int[]{a}));
            for (int b = 0; b < 6; b++) for (int c = 0; c < 6; c++) {
                int[] sequence = {a,b,c};
                String key = signature(w, sequence);
                triple.computeIfAbsent(key, k -> new ArrayList<>()).add(new Program(sequence, key));
                for (int d = 0; d < 6; d++) {
                    int[] four = {a,b,c,d};
                    deep.add(new Program(four, signature(w, four)));
                }
            }
        }
        var excluded = new ArrayList<String>();
        for (String id : triple.keySet()) if (!base.contains(id)) excluded.add(id);
        if (excluded.size() < 3) throw new IllegalStateException("Insufficient held function classes");
        Set<String> held = new HashSet<>(excluded.subList(0, 3));
        List<Program> visible = new ArrayList<>(), absent = new ArrayList<>();
        triple.forEach((key, programs) -> (held.contains(key) ? absent : visible).addAll(programs));
        return new Instrument(w, visible, absent, deep);
    }

    private static double[] sample(Random r, boolean outer) {
        double[] x = r.doubles(3, -1, 1).toArray();
        double radii = Math.sqrt(HnaContinuousWorld.squared(x));
        while (radii == 0 || radii > 1) {
            x = r.doubles(3, -1, 1).toArray();
            radii = Math.sqrt(HnaContinuousWorld.squared(x));
        }
        double norm = outer ? r.nextDouble(.85, 1) : r.nextDouble(.15, .70);
        for (int j = 0; j < 3; j++) x[j] *= norm / radii;
        return x;
    }

    private void update(Instrument data, long seed, int t) {
        Random random = new Random(seed * 1583 + t * 19991L);
        model.params.zeroGrad();
        for (int i = 0; i < BATCH; i++) {
            Tape.reset();
            int[] p = {random.nextInt(6)};
            double[] x = sample(random, false);
            var loss = Ops.mse(apply(primitive(p[0]), x), Mat.row(exact(data.world, x, p)));
            if (t >= PRIMITIVE) {
                var a = data.seen.get(random.nextInt(data.seen.size())).actions;
                var code = build(a, random.nextBoolean() ? Mode.LEFT : Mode.RIGHT, -1);
                for (int j = 0; j < 2; j++) {
                    double[] argument = sample(random, false);
                    loss = Ops.add(loss, Ops.scale(Ops.mse(apply(code, argument), Mat.row(exact(data.world, argument, a))), .5));
                }
            }
            Tape.backward(loss);
        }
        model.params.scaleGrad(1.0 / BATCH);
        model.params.clipGlobalNorm(1);
        model.params.adamStep(.001 * Math.min(1, (t + 1) / 100.0));
        if (!model.params.allFinite()) throw new ArithmeticException("Nonfinite parameters");
        Tape.reset();
    }

    private static double mse(double[] a, double[] b) {
        double sum = 0;
        for (int j = 0; j < 3; j++) sum += (a[j]-b[j])*(a[j]-b[j]);
        return sum / 3;
    }

    private double[] sequential(int[] actions, double[] x) {
        for (int a : actions) {
            Tape.reset();
            x = apply(primitive(a), x).v;
        }
        return x;
    }

    private void primitives(Instrument data, PrintWriter out, int step) {
        Random random = new Random(19042);
        double error = 0;
        for (int a = 0; a < 6; a++) for (int i = 0; i < 32; i++) {
            Tape.reset();
            double[] x = sample(random, false);
            error += mse(apply(primitive(a), x).v, data.world.step(x, a));
        }
        out.printf(Locale.ROOT, "%d,%d,%.8f%n", step, 192, Math.sqrt(error / 192));
    }

    private record Case(int[] actions, double[][] arguments, double[] exemplar, int[] reversed, int[] equivalent) {}
    private static List<Case> panel(Instrument data, List<Program> programs, boolean outer, int length) {
        Random r = new Random(88221 + length);
        List<Case> cases = new ArrayList<>();
        Map<String, List<Program>> byFunction = new HashMap<>();
        for (Program p : programs) byFunction.computeIfAbsent(p.signature, k -> new ArrayList<>()).add(p);
        for (int i = 0; cases.size() < 64 && i < 10000; i++) {
            Program p = programs.get(r.nextInt(programs.size()));
            int[] a = p.actions, reversed = a.clone();
            for (int j = 0; j < a.length; j++) reversed[j] = a[a.length-j-1];
            if (p.signature.equals(signature(data.world, reversed)) ||
                    p.signature.equals(signature(data.world, new int[]{a[0]}))) continue;
            var alternatives = byFunction.get(p.signature);
            var equivalent = alternatives.stream().filter(q -> !Arrays.equals(q.actions, a)).findFirst().orElseThrow().actions;
            double[] exemplar = sample(r, false);
            double[][] xs = new double[4][];
            for (int j = 0; j < xs.length; j++) xs[j] = sample(r, outer);
            cases.add(new Case(a, xs, exemplar, reversed, equivalent));
        }
        if (cases.size() != 64) throw new IllegalStateException("Insufficient shared discriminating cases");
        return cases;
    }

    private void score(Instrument data, String panel, List<Case> cases, Mode mode, PrintWriter out) {
        List<String> arms = List.of("F0", "F1_COPY", "F2_SAVED_SEQUENCE", "F3",
                "F5_EXACT", "REVERSE", "CONSTITUENT", "RANDOM", "G0_NEUTRAL", "G1_NEUTRAL", "G2_NEUTRAL", "EQUIVALENT");
        Random random = new Random(71041);
        var cpu = java.lang.management.ManagementFactory.getThreadMXBean();
        for (String arm : arms) {
            double squared = 0, equivalent = 0;
            int n = 0, good = 0, pairGood = 0, buildCalls = 0, runCalls = 0;
            long buildTime = 0, runTime = 0;
            for (Case c : cases) {
                Tape.reset();
                calls = 0;
                long start = cpu.getCurrentThreadCpuTime();
                Mat stored = switch (arm) {
                    case "F3" -> build(c.actions, mode, -1).detach();
                    case "REVERSE" -> build(c.reversed, mode, -1).detach();
                    case "CONSTITUENT" -> primitive(c.actions[0]).detach();
                    case "RANDOM" -> {
                        Mat real = build(c.actions, mode, -1);
                        double[] row = random.doubles(real.c, -1, 1).toArray();
                        double scale = Math.sqrt(HnaContinuousWorld.squared(real.v) / HnaContinuousWorld.squared(row));
                        for (int i = 0; i < row.length; i++) row[i] *= scale;
                        yield Mat.row(row);
                    }
                    case "G0_NEUTRAL", "G1_NEUTRAL", "G2_NEUTRAL" -> build(c.actions, mode, arm.charAt(1)-'0').detach();
                    case "EQUIVALENT" -> build(c.equivalent, mode, -1).detach();
                    default -> null;
                };
                int[] replay = arm.equals("F2_SAVED_SEQUENCE") ? c.actions.clone() : c.actions;
                double[] memorized = arm.equals("F1_COPY") ? exact(data.world, c.exemplar, c.actions) : null;
                buildTime += cpu.getCurrentThreadCpuTime() - start;
                buildCalls += calls;
                Tape.reset();
                boolean all = true;
                for (double[] x : c.arguments) {
                    calls = 0;
                    start = cpu.getCurrentThreadCpuTime();
                    double[] prediction = switch (arm) {
                        case "F0", "F2_SAVED_SEQUENCE" -> sequential(replay, x);
                        case "F1_COPY" -> memorized;
                        case "F5_EXACT" -> exact(data.world, x, c.actions);
                        default -> apply(stored, x).v;
                    };
                    runTime += cpu.getCurrentThreadCpuTime() - start;
                    runCalls += calls;
                    Tape.reset();
                    double err = mse(prediction, exact(data.world, x, c.actions));
                    squared += err;
                    if (Math.sqrt(err) <= .075) good++;
                    else all = false;
                    if (arm.equals("EQUIVALENT")) {
                        equivalent += mse(prediction, apply(build(c.actions, mode, -1), x).v);
                        Tape.reset();
                    }
                    n++;
                }
                if (all) pairGood++;
            }
            int bytes = switch (arm) {
                case "F1_COPY" -> 24;
                case "F2_SAVED_SEQUENCE" -> 4 * cases.getFirst().actions.length;
                case "F0", "F5_EXACT" -> 0;
                default -> 8 * model.config.width();
            };
            out.printf(Locale.ROOT, "%s,%s,%s,%d,%d,%d,%d,%.8f,%.8f,%d,%d,%d,%d,%d%n", panel, mode, arm,
                    n, good, cases.size(), pairGood, Math.sqrt(squared/n), Math.sqrt(equivalent/n), buildCalls, runCalls, buildTime, runTime, bytes);
        }
    }

    public static void main(String[] args) throws Exception {
        if (args.length == 1 && args[0].equals("test")) {
            for (int seed : new int[]{37101,37102}) {
                var data = instrument(seed);
                var seen = data.seen.stream().map(Program::signature).collect(java.util.stream.Collectors.toSet());
                if (data.held.stream().anyMatch(a -> seen.contains(a.signature))) throw new AssertionError("Function split");
                var net = new HnaFunctionPilot(29);
                for (Mode mode : List.of(Mode.LEFT, Mode.RIGHT, Mode.BALANCED)) {
                    var cases = panel(data, mode == Mode.BALANCED ? data.deep : data.held, false, mode == Mode.BALANCED ? 4 : 3);
                    for (Case c : cases) {
                        Tape.reset();
                        Mat code = net.build(c.actions, mode, -1);
                        double[] prediction = net.apply(code, c.arguments[0]).v;
                        Tape.reset();
                        if (!Arrays.equals(prediction, net.apply(code.detach(), c.arguments[0]).v)) throw new AssertionError("Persisted function changed");
                    }
                }
            }
            System.out.println("FUNCTION: held function classes, discriminant common panels and persistent-code parity passed");
            return;
        }
        if (args.length != 4) throw new IllegalArgumentException("world seed output classpath-signature");
        long world = Long.parseLong(args[0]), seed = Long.parseLong(args[1]);
        var net = new HnaFunctionPilot(seed);
        var data = instrument(world);
        Path output = Path.of(args[2]);
        Files.createDirectories(output);
        String signature = String.join("/", "FUNCTION", args[0], args[1], args[3]);
        int start = 0;
        for (int step : new int[]{TOTAL, PRIMITIVE}) {
            Path file = output.resolve("state-" + step + ".bin");
            if (Files.exists(file)) {
                if (HnaReinjectState.load(file, signature, net.model.params) != step) throw new IllegalStateException("Bad checkpoint");
                start = step;
                break;
            }
        }
        Path before = output.resolve("primitive-before.csv");
        if (start == PRIMITIVE && !Files.exists(before))
            try (var writer = new PrintWriter(Files.newBufferedWriter(before))) { net.primitives(data, writer, PRIMITIVE); }
        for (int step = start; step < TOTAL; step++) {
            net.update(data, seed, step);
            if (step + 1 == PRIMITIVE || step + 1 == TOTAL) {
                int count = step + 1;
                if (count == PRIMITIVE) try (var writer = new PrintWriter(Files.newBufferedWriter(before))) {
                    net.primitives(data, writer, PRIMITIVE);
                }
                HnaReinjectState.save(output.resolve("state-" + count + ".bin"), signature, net.model.params);
            }
        }
        try (var out = new PrintWriter(Files.newBufferedWriter(output.resolve("function.csv")));
             var primitives = new PrintWriter(Files.newBufferedWriter(output.resolve("primitive-after.csv")))) {
            out.println("panel,tree,arm,n,correct,codes,all_four,rmse,code_equivalence_rmse,build_calls,run_calls,build_cpu_ns,run_cpu_ns,code_bytes");
            net.primitives(data, primitives, TOTAL);
            var seen = panel(data, data.seen, false, 3);
            var held = panel(data, data.held, false, 3);
            net.score(data, "seen_new_arguments", seen, Mode.LEFT, out);
            net.score(data, "seen_new_arguments", seen, Mode.RIGHT, out);
            net.score(data, "held_functions", held, Mode.LEFT, out);
            net.score(data, "held_functions", held, Mode.RIGHT, out);
            net.score(data, "held_radius", panel(data, data.seen, true, 3), Mode.LEFT, out);
            net.score(data, "two_composed", panel(data, data.deep, false, 4), Mode.BALANCED, out);
            if (out.checkError() || primitives.checkError()) throw new java.io.IOException("Could not write FUNCTION metrics");
        }
    }
}
