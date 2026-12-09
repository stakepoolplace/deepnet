package fr.rcrn.icl;

import fr.rcrn.neural.ad.Mat;
import fr.rcrn.neural.ad.Tape;

import java.io.PrintWriter;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

/** Separates boundary recovery from state reinjection by evaluating one frozen COMP consumer. */
public final class HnaBoundaryPilot {
    enum Arm { PROVIDED, BIGRAM, ENTROPY_CAUSAL, LEARNED_SUFFIX }
    private static final int PANEL = 96, CORPUS = 1000, CALIBRATION = 192;
    private static final int ALPHABET = HcmtWorld.NL;
    record Observation(int initial, int[] letters) {}
    record Diagnostic(Observation input, boolean[] boundaries, int target) {}

    static final class Boundaries {
        private final Map<Integer, int[]> transitions = new HashMap<>();
        private final Map<Integer, int[]> labels = new HashMap<>();

        private static int suffix(int[] raw, int end, int length) {
            int key = 1;
            for (int i = end - length + 1; i <= end; i++) key = key * ALPHABET + raw[i];
            return key;
        }

        void seeRaw(int[] raw) {
            for (int i = 0; i + 1 < raw.length; i++) for (int k = 1; k <= Math.min(3, i + 1); k++)
                transitions.computeIfAbsent(suffix(raw, i, k), x -> new int[ALPHABET])[raw[i + 1]]++;
        }

        void seeLabels(int[] raw, boolean[] ends) {
            for (int i = 0; i + 1 < raw.length; i++) for (int k = 1; k <= Math.min(3, i + 1); k++)
                labels.computeIfAbsent(suffix(raw, i, k), x -> new int[2])[ends[i] ? 1 : 0]++;
        }

        double score(int[] raw, int i, Arm arm) {
            if (arm == Arm.BIGRAM) {
                int[] counts = transitions.get(suffix(raw, i, 1));
                return counts == null ? Math.log(ALPHABET)
                        : -Math.log((1.0 + counts[raw[i + 1]]) / (ALPHABET + sum(counts)));
            }
            boolean supervised = arm == Arm.LEARNED_SUFFIX;
            Map<Integer, int[]> table = supervised ? labels : transitions;
            int[] counts = null;
            for (int k = Math.min(3, i + 1); k >= 1; k--) {
                int[] local = table.get(suffix(raw, i, k));
                if (local != null && sum(local) >= 5) { counts = local; break; }
            }
            if (supervised) return counts == null ? .5 : (counts[1] + 1.0) / (sum(counts) + 2.0);
            if (counts == null) return Math.log(ALPHABET);
            double result = 0;
            double norm = sum(counts) + ALPHABET;
            for (int n : counts) {
                double probability = (n + 1.0) / norm;
                result -= probability * Math.log(probability);
            }
            return result;
        }

        boolean[] predict(Observation observed, Arm arm, double threshold) {
            if (arm == Arm.PROVIDED) throw new IllegalArgumentException("Provided boundaries are an intervention");
            int[] raw = observed.letters;
            boolean[] out = new boolean[raw.length];
            for (int i = 0; i + 1 < raw.length; i++) out[i] = score(raw, i, arm) >= threshold;
            out[out.length - 1] = true; // Observed end delimiter, excluded from boundary scoring.
            return out;
        }
    }

    private static int sum(int[] values) {
        int n = 0;
        for (int x : values) n += x;
        return n;
    }

    private static Diagnostic observe(HcmtWorld.Episode e) {
        int[] letters = Arrays.copyOfRange(e.tokens, 2, e.tokens.length - 1);
        boolean[] ends = new boolean[letters.length];
        for (int j = 0; j < letters.length; j++) ends[j] = e.unitEnds[j + 2] == 1;
        return new Diagnostic(new Observation(e.tokens[1], letters), ends, e.answer);
    }

    private static HnaStateScan.Input segment(Observation obs, boolean[] boundary) {
        List<int[]> units = new ArrayList<>();
        int start = 0;
        for (int j = 0; j < obs.letters.length; j++) {
            if (boundary[j]) {
                units.add(Arrays.copyOfRange(obs.letters, start, j + 1));
                start = j + 1;
            }
        }
        if (start != obs.letters.length) throw new IllegalStateException("Remainder");
        return new HnaStateScan.Input(obs.initial, units);
    }

    private static double quantile(Boundaries predictor, List<Observation> calibration, Arm arm) {
        var scores = new ArrayList<Double>();
        for (Observation obs : calibration) for (int j = 0; j + 1 < obs.letters.length; j++)
            scores.add(predictor.score(obs.letters, j, arm));
        scores.sort(Double::compare);
        return scores.get((int)(scores.size() * .70));
    }

    private static void evaluate(HnaReinject net, List<Diagnostic> panel, Arm arm, double threshold, Boundaries model,
                                 PrintWriter csv, String name) {
        int exact = 0, trueCuts = 0, proposed = 0, matched = 0, right = 0, rightExact = 0, rightWrong = 0;
        for (Diagnostic item : panel) {
            boolean[] cuts = arm == Arm.PROVIDED ? item.boundaries : model.predict(item.input, arm, threshold);
            boolean same = Arrays.equals(cuts, item.boundaries);
            if (same) exact++;
            for (int j = 0; j + 1 < cuts.length; j++) {
                if (cuts[j]) proposed++;
                if (item.boundaries[j]) trueCuts++;
                if (cuts[j] && item.boundaries[j]) matched++;
            }
            int[] prediction = net.autonomous(segment(item.input, cuts), HnaReinject.Run.NATIVE);
            if (prediction[prediction.length - 1] == item.target) {
                right++;
                if (same) rightExact++;
                else rightWrong++;
            }
        }
        csv.printf(java.util.Locale.ROOT, "%s,%s,%d,%d,%d,%d,%d,%d,%d,%d,%.8f%n",
                name, arm, panel.size(), exact, trueCuts, proposed, matched, right, rightExact, rightWrong, threshold);
    }

    /** Substitute each producer pool/individual group into the downstream HNA call, then read each recipient. */
    private static void groups(HnaReinject net, HcmtWorld world, PrintWriter csv) {
        Random random = new Random(world.seed + 92219);
        for (int i = 0; i < PANEL; i++) {
            var e = HnaReinject.example(world, random, 2);
            Tape.reset();
            var first = HnaStateScan.transition(net.model, net.model.tokens.lookup(e.input().initialToken()), e.input().words().getFirst());
            var sources = new ArrayList<Mat>(List.of(net.code(e.truth()[0]), first.latent(),
                    net.next(first, HnaStateScan.stateCodes(net.model))));
            for (Mat g : first.groups()) sources.add(Mat.row(g.copyOfRow(g.r - 1)));
            for (int source = 0; source < sources.size(); source++) {
                Tape.reset();
                var second = HnaStateScan.transition(net.model, sources.get(source).detach(), e.input().words().getLast());
                // Shared readout. Its agreement with the pool is evaluated, not assumed.
                for (int recipient = 0; recipient < second.groups().length; recipient++) {
                    Mat group = second.groups()[recipient];
                    Mat single = Mat.row(group.copyOfRow(group.r - 1));
                    Mat logits = net.model.answer.forward(net.model.readNorm.forward(single));
                    csv.printf("%d,%d,%d,%d,%d,%d%n", world.seed, i, source, recipient,
                            e.truth()[1], HnaReinject.argmax(logits));
                }
            }
        }
        Tape.reset();
    }

    public static void main(String[] args) throws Exception {
        if (args.length == 1 && args[0].equals("test")) {
            var tested = new Boundaries();
            int[] x = {1, 2, 1, 3, 5, 6};
            int[] y = x.clone();
            y[4] = 9;
            for (int i = 0; i < 10; i++) tested.seeRaw(x);
            for (int i = 0; i < 4; i++) if (tested.score(x, i, Arm.ENTROPY_CAUSAL) != tested.score(y, i, Arm.ENTROPY_CAUSAL))
                throw new AssertionError("Future input affected entropy");
            if (tested.score(x, 3, Arm.BIGRAM) == tested.score(y, 3, Arm.BIGRAM))
                throw new AssertionError("Lookahead control failed");
            System.out.println("HNA boundary: strict entropy under suffix change and offline lookahead checked");
            return;
        }
        if (args.length != 5) throw new IllegalArgumentException("world seed E0-checkpoint E0-class-signature output");
        HcmtWorld world = new HcmtWorld(Long.parseLong(args[0]));
        long seed = Long.parseLong(args[1]);
        var net = new HnaReinject(HnaReinject.Train.R3, seed);
        String signature = String.join("/", "E0", "R3", args[0], args[1], args[3], HnaReinject.N3.toString());
        if (HnaReinjectState.load(Path.of(args[2]), signature, net.model.params) != HnaReinjectPilot.UPDATES)
            throw new IllegalStateException("Expected final E0 checkpoint");
        var predictor = new Boundaries();
        Random train = new Random(81021 + world.seed);
        for (int i = 0; i < CORPUS; i++) {
            Diagnostic e = observe(world.gen(train, HcmtWorld.Split.TRAIN, HcmtWorld.COMP));
            predictor.seeRaw(e.input.letters);
            predictor.seeLabels(e.input.letters, e.boundaries);
        }
        Random calibration = new Random(82029 + world.seed);
        var texts = new ArrayList<Observation>();
        for (int i = 0; i < CALIBRATION; i++) texts.add(observe(world.gen(calibration, HcmtWorld.Split.VAL, HcmtWorld.COMP)).input);
        double bigramThreshold = quantile(predictor, texts, Arm.BIGRAM);
        double entropyThreshold = quantile(predictor, texts, Arm.ENTROPY_CAUSAL);
        Path output = Path.of(args[4]);
        Files.createDirectories(output);
        try (var csv = new PrintWriter(Files.newBufferedWriter(output.resolve("boundaries.csv")));
             var site = new PrintWriter(Files.newBufferedWriter(output.resolve("groups.csv")))) {
            csv.println("panel,arm,n,exact_segments,true_cuts,predicted_cuts,matched_cuts,final,final_if_exact,final_if_wrong,threshold");
            for (var split : new HcmtWorld.Split[]{HcmtWorld.Split.VAL, HcmtWorld.Split.TEST_STRUCT}) {
                Random random = new Random(83003 + split.ordinal());
                var panel = new ArrayList<Diagnostic>();
                for (int i = 0; i < PANEL; i++) panel.add(observe(HnaUnitPilot.sample(world, random, split)));
                evaluate(net, panel, Arm.PROVIDED, 1, predictor, csv, split.name());
                evaluate(net, panel, Arm.BIGRAM, bigramThreshold, predictor, csv, split.name());
                evaluate(net, panel, Arm.ENTROPY_CAUSAL, entropyThreshold, predictor, csv, split.name());
                evaluate(net, panel, Arm.LEARNED_SUFFIX, .5, predictor, csv, split.name());
            }
            site.println("world,episode,source,consumer,target,predicted");
            groups(net, world, site);
            if (csv.checkError() || site.checkError()) throw new java.io.IOException("Could not write boundary/group evaluation");
        }
    }
}
