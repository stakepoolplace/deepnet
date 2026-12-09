package fr.rcrn.icl;

import fr.rcrn.neural.ad.Mat;
import fr.rcrn.neural.ad.Tape;

import java.io.IOException;
import java.io.PrintWriter;
import java.lang.management.ManagementFactory;
import java.nio.file.*;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Random;

public final class HnaReinjectPilot {
    static final int UPDATES = 2400, BATCH = 8;
    static final int[] LO = {2, 5, 10, 21, 51}, HI = {4, 9, 20, 50, 100};
    private static final int PANEL = 64, ORDER = 32;
    static final java.lang.management.ThreadMXBean CPU = ManagementFactory.getThreadMXBean();

    private HnaReinjectPilot() {}

    static void update(HnaReinject net, HcmtWorld world, long seed, int step) {
        Random examples = new Random(198361L * world.seed + 15313L * seed + step * 23311L);
        Random probes = new Random(917031L * world.seed + 971L * seed + step * 443L);
        net.model.params.zeroGrad();
        for (int i = 0; i < BATCH; i++) {
            var e = HnaReinject.fromEpisode(HnaUnitPilot.sample(world, examples, HcmtWorld.Split.TRAIN));
            Tape.reset();
            Tape.backward(net.loss(e, world, probes));
        }
        net.model.params.scaleGrad(1.0 / BATCH);
        net.model.params.clipGlobalNorm(1);
        net.model.params.adamStep(.001 * Math.min(1, (step + 1) / 100.0));
        if (!net.model.params.allFinite()) throw new ArithmeticException("Nonfinite parameters");
        Tape.reset();
    }

    private static int[] predict(HnaReinject net, HnaReinject.Example e, HnaReinject.Run run) {
        return switch (run) {
            case NATIVE, R2, R2_PERTURB -> net.autonomous(e.input(), run);
            case R4, R4_SHUFFLED -> net.teacher(e, run);
        };
    }

    private static class Counts {
        int n, finalHits, allHits, correct, total, firstErrorSum, errors, badBefore, recovery, goodBefore, newError;
        void add(int[] prediction, int[] truth) {
            n++;
            boolean prefix = true, previous = true;
            for (int i = 0; i < truth.length; i++) {
                boolean right = prediction[i] == truth[i];
                total++;
                if (right) correct++;
                if (previous) { goodBefore++; if (!right) newError++; }
                else { badBefore++; if (right) recovery++; }
                if (!right && prefix) { prefix = false; errors++; firstErrorSum += i + 1; }
                previous = right;
            }
            if (previous) finalHits++;
            if (prefix) allHits++;
        }
    }

    private static void evaluate(HnaReinject net, HcmtWorld world, long seed, PrintWriter out, PrintWriter positions) {
        List<HnaReinject.Run> runs = net.arm == HnaReinject.Train.R0
                ? List.of(HnaReinject.Run.values()) : List.of(HnaReinject.Run.NATIVE);
        int transitions = net.transitionHits(world);
        for (var run : runs) {
            for (int band = -1; band < LO.length; band++) {
                var count = new Counts();
                int orderHits = 0;
                long cpuNanos = 0, orderNanos = 0, probeCalls = 0;
                int lo = band < 0 ? 2 : LO[band], hi = band < 0 ? 2 : HI[band];
                Random sample = new Random(57109L + band + world.seed * 607L);
                Random pairs = new Random(67013L + band + world.seed * 113L);
                int[] eligible = new int[hi], right = new int[hi], atRisk = new int[hi], first = new int[hi];
                for (int i = 0; i < PANEL; i++) {
                    var e = band < 0
                            ? HnaReinject.fromEpisode(HnaUnitPilot.sample(world, sample, HcmtWorld.Split.TEST_COMBOS))
                            : HnaReinject.example(world, sample, sample.nextInt(lo, hi + 1));
                    long start = CPU.getCurrentThreadCpuTime();
                    int[] prediction = predict(net, e, run);
                    cpuNanos += CPU.getCurrentThreadCpuTime() - start;
                    count.add(prediction, e.truth());
                    boolean prefix = true;
                    for (int j = 0; j < prediction.length; j++) {
                        eligible[j]++;
                        if (prediction[j] == e.truth()[j]) right[j]++;
                        if (prefix) {
                            atRisk[j]++;
                            if (prediction[j] != e.truth()[j]) { prefix = false; first[j]++; }
                        }
                    }
                }
                int pairCount = band < 0 ? 0 : ORDER;
                for (int i = 0; i < pairCount; i++) {
                    int length = pairs.nextInt(lo, hi + 1);
                    var p = HnaReinject.orderPair(world, pairs, length);
                    long start = CPU.getCurrentThreadCpuTime();
                    int a = predict(net, p.original(), run)[length - 1];
                    int b = predict(net, p.swapped(), run)[length - 1];
                    orderNanos += CPU.getCurrentThreadCpuTime() - start;
                    probeCalls += 2L * length;
                    if (a == p.original().truth()[length - 1] && b == p.swapped().truth()[length - 1]) orderHits++;
                }
                String name = band < 0 ? "held_bigram" : lo + "-" + hi;
                out.printf("%d,%d,%s,%s,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d%n",
                        world.seed, seed, net.arm, run, name, count.n, count.finalHits, count.allHits,
                        count.correct, count.total, count.errors, count.firstErrorSum, count.badBefore, count.recovery,
                        count.goodBefore, count.newError, orderHits, pairCount, transitions, cpuNanos, orderNanos, probeCalls);
                for (int j = 0; j < hi; j++) positions.printf("%d,%d,%s,%s,%s,%d,%d,%d,%d,%d%n",
                        world.seed, seed, net.arm, run, name, j + 1, eligible[j], right[j], atRisk[j], first[j]);
            }
        }
    }

    private static void representationProbe(HnaReinject net, HcmtWorld world, long seed, PrintWriter out) {
        Random random = new Random(world.seed + 82541);
        for (int i = 0; i < PANEL; i++) {
            var e = HnaReinject.example(world, random, 2);
            Tape.reset();
            var step = HnaStateScan.transition(net.model, net.model.tokens.lookup(e.input().initialToken()), e.input().words().getFirst());
            var targetCode = net.code(e.truth()[0]);
            var sites = new ArrayList<Mat>();
            sites.add(targetCode);
            sites.add(step.latent());
            sites.add(net.next(step, net.arm == HnaReinject.Train.R3 ? HnaStateScan.stateCodes(net.model) : null));
            for (Mat g : step.groups()) sites.add(Mat.row(g.copyOfRow(g.r - 1)));
            var names = new ArrayList<>(List.of("oracle_code", "pool", "native", "group0", "group1", "group2"));
            for (int coordinate = 0; coordinate < targetCode.c; coordinate++) {
                double[] patch = targetCode.v.clone();
                patch[coordinate] = step.latent().v[coordinate];
                sites.add(Mat.row(patch));
                names.add("coordinate" + coordinate);
            }
            for (int j = 0; j < sites.size(); j++) {
                Tape.reset();
                var input = sites.get(j).detach();
                var second = HnaStateScan.transition(net.model, input, e.input().words().getLast());
                double squared = 0;
                for (int c = 0; c < input.c; c++) squared += Math.pow(input.v[c] - targetCode.v[c], 2);
                out.printf(Locale.ROOT, "%d,%d,%s,%d,%s,%d,%d,%d,%.8f%n", world.seed, seed, net.arm, i,
                        names.get(j), e.truth()[0], e.truth()[1], HnaReinject.argmax(second.logits()), Math.sqrt(squared / input.c));
            }
        }
        Tape.reset();
    }

    public static void main(String[] args) throws IOException {
        if (args.length != 5) throw new IllegalArgumentException("ARM world seed output-dir classpath-signature");
        Locale.setDefault(Locale.ROOT);
        var arm = HnaReinject.Train.valueOf(args[0]);
        var world = new HcmtWorld(Long.parseLong(args[1]));
        long seed = Long.parseLong(args[2]);
        Path output = Path.of(args[3]);
        String signature = String.join("/", "E0", arm.name(), args[1], args[2], args[4], HnaReinject.N3.toString());
        var net = new HnaReinject(arm, seed);
        Files.createDirectories(output);
        int start = 0;
        for (int step = UPDATES; step >= 600; step -= 600) {
            Path file = output.resolve("state-" + step + ".bin");
            if (Files.exists(file)) {
                start = HnaReinjectState.load(file, signature, net.model.params);
                if (start != step) throw new IOException("Unexpected step in " + file);
                break;
            }
        }
        long totalTrainCpu = 0;
        for (int step = start; step < UPDATES; step++) {
            long trainStart = CPU.getCurrentThreadCpuTime();
            update(net, world, seed, step);
            totalTrainCpu += CPU.getCurrentThreadCpuTime() - trainStart;
            if ((step + 1) % 600 == 0) {
                HnaReinjectState.save(output.resolve("state-" + (step + 1) + ".bin"), signature, net.model.params);
                System.err.printf("step=%d parameters=%d segment_train_thread_ns=%d%n", step + 1, net.model.params.count(), totalTrainCpu);
                totalTrainCpu = 0;
            }
        }
        try (var depth = new PrintWriter(Files.newBufferedWriter(output.resolve("depth.csv")));
             var positions = new PrintWriter(Files.newBufferedWriter(output.resolve("positions.csv")));
             var sites = new PrintWriter(Files.newBufferedWriter(output.resolve("sites.csv")))) {
            depth.println("world,seed,train,run,band,n,final,all,correct,steps,error_episodes,first_error_sum,prev_wrong,recovered,prev_right,new_error,order_correct,order_pairs,transition_correct,panel_cpu_ns,order_cpu_ns,order_calls");
            positions.println("world,seed,train,run,band,position,n,correct,prior_all_correct,first_error");
            sites.println("world,seed,train,episode,site,true_state,true_next,predicted_next,coordinate_rms");
            evaluate(net, world, seed, depth, positions);
            representationProbe(net, world, seed, sites);
            if (depth.checkError() || positions.checkError() || sites.checkError()) throw new IOException("Could not write evaluation");
        }
    }
}
