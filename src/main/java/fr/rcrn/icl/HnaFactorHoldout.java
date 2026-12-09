package fr.rcrn.icl;

import fr.rcrn.neural.ad.Mat;
import fr.rcrn.neural.ad.Ops;
import fr.rcrn.neural.ad.Tape;

import java.io.PrintWriter;
import fr.rcrn.icl.HnaFactorPilot.Bridge;
import fr.rcrn.icl.HnaFactorPilot.World;
import static fr.rcrn.icl.HnaFactorPilot.*;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

/** E2 uses the frozen E1 transition graph with distinct, support-controlled training data. */
public final class HnaFactorHoldout {
    enum Arm { FULL, INPUT_ONLY, STRICT, STRICT_LATENT }
    private final Hna model;
    private static final int PANEL = 64;
    HnaFactorHoldout(long seed) { model = new Hna(HnaReinject.N3, seed); }

    private record Step(Mat logits, Mat latent) {}

    private Mat encode(int state) {
        int[] tokens = bits(state);
        for (int i = 0; i < FACTORS; i++) tokens[i] += HcmtWorld.TOK_STATE;
        return model.tokens.lookup(tokens);
    }

    private Step step(Mat state, int action) {
        Mat sequence = Ops.concatRows(List.of(state, model.tokens.lookup(action), model.tokens.lookup(QUERIES)));
        var pass = model.forwardUnits(sequence, null);
        int start = sequence.r - FACTORS;
        Mat latent = pass.groups()[0];
        for (int j = 1; j < pass.groups().length; j++) latent = Ops.add(latent, pass.groups()[j]);
        Mat logits = Ops.sliceCols(Ops.sliceRows(pass.logits(), start, sequence.r), 0, 2);
        return new Step(logits, Ops.scale(Ops.sliceRows(latent, start, sequence.r), 1.0 / pass.groups().length));
    }

    private Mat next(Step step, Bridge bridge) {
        return switch (bridge) {
            case LATENT -> step.latent;
            case SOFT_FACTORS -> Ops.matmul(Ops.softmaxRows(step.logits),
                    Ops.sliceRows(model.tokens.E, HcmtWorld.TOK_STATE, HcmtWorld.TOK_STATE + 2));
            case HARD_FACTORS -> encode(decode(step.logits));
        };
    }

    private static int[] bits(int state) {
        int[] b = new int[FACTORS];
        for (int i = 0; i < b.length; i++) b[i] = (state >> i) & 1;
        return b;
    }

    private static int decode(Mat logits) {
        int value = 0;
        for (int i = 0; i < FACTORS; i++) if (logits.get(i, 1) > logits.get(i, 0)) value |= 1 << i;
        return value;
    }

    int[] predict(int initial, int[] actions, Bridge bridge) {
        Tape.reset();
        Mat state = encode(initial).detach();
        int[] out = new int[actions.length];
        for (int i = 0; i < actions.length; i++) {
            Tape.reset();
            Step step = step(state, actions[i]);
            out[i] = decode(step.logits);
            if (i + 1 < actions.length) state = next(step, bridge).detach();
        }
        Tape.reset();
        return out;
    }

    record Trial(int input, int a, int b, int middle, int end) {}

    static boolean held(int worldIndex, int state) {
        int second = worldIndex == 0 ? 5 : 3;
        return state == 0 || state == second;
    }

    private static Trial[] support(World world, int index, Arm arm) {
        var all = new java.util.ArrayList<Trial>();
        for (int x = 0; x < STATES; x++) for (int a = 0; a < ACTIONS; a++) for (int b = 0; b < ACTIONS; b++) {
            int y = world.apply(x, a), z = world.apply(y, b);
            if (arm != Arm.FULL && (held(index, x) || held(index, y))) continue;
            if ((arm == Arm.STRICT || arm == Arm.STRICT_LATENT) && held(index, z)) continue;
            all.add(new Trial(x, a, b, y, z));
        }
        return all.toArray(Trial[]::new);
    }

    private static void validate(World environment, int index) {
        for (Arm arm : Arm.values()) {
            var data = support(environment, index, arm);
            int[][] seen = new int[ACTIONS][STATES];
            for (int[] row : seen) Arrays.fill(row, -1);
            for (Trial e : data) {
                seen[e.a][e.input] = e.middle;
                seen[e.b][e.middle] = e.end;
                if (arm != Arm.FULL && (held(index, e.input) || held(index, e.middle)))
                    throw new AssertionError("Held combination in an argument");
                if (arm == Arm.STRICT && held(index, e.end)) throw new AssertionError("Held label");
            }
            boolean unseenTerminal = Arrays.stream(data).anyMatch(e -> held(index, e.end));
            if ((arm == Arm.INPUT_ONLY || arm == Arm.FULL) != unseenTerminal) throw new AssertionError("Terminal exposure");
            // Recover each signed permutation from observed transitions without access to World.apply.
            for (int action = 0; action < ACTIONS; action++) for (int bit = 0; bit < FACTORS; bit++) {
                int alternatives = 0;
                for (int from = 0; from < FACTORS; from++) for (int flip = 0; flip < 2; flip++) {
                    boolean matches = true;
                    for (int x = 0; x < STATES; x++) {
                        int y = seen[action][x];
                        if (y != -1 && (((y >> bit) & 1) != (((x >> from) & 1) ^ flip))) matches = false;
                    }
                    if (matches) alternatives++;
                }
                if (alternatives != 1) throw new AssertionError("Non-identifiable supported transitions");
            }
        }
        int[] values = new int[FACTORS];
        for (int x = 0; x < STATES; x++) if (!held(index, x))
            for (int j = 0; j < FACTORS; j++) values[j] |= 1 << ((x >> j) & 1);
        for (int mask : values) if (mask != 3) throw new AssertionError("A factor value is absent");
    }

    private void update(Trial[] data, long seed, int t, Bridge bridge) {
        Random random = new Random(seed * 7211 + t * 8177);
        model.params.zeroGrad();
        for (int i = 0; i < BATCH; i++) {
            Trial e = data[random.nextInt(data.length)];
            Tape.reset();
            Step first = step(encode(e.input), e.a);
            Step second = step(next(first, bridge), e.b);
            Tape.backward(Ops.add(Ops.crossEntropyRows(first.logits, bits(e.middle)),
                    Ops.crossEntropyRows(second.logits, bits(e.end))));
        }
        model.params.scaleGrad(1.0 / BATCH);
        model.params.clipGlobalNorm(1);
        model.params.adamStep(.001 * Math.min(1, (t + 1) / 100.0));
        if (!model.params.allFinite()) throw new ArithmeticException("Nonfinite parameters");
        Tape.reset();
    }

    private static int[] targets(World world, int x, int[] actions) {
        int[] truth = new int[actions.length];
        for (int j = 0; j < actions.length; j++) truth[j] = x = world.apply(x, actions[j]);
        return truth;
    }

    private void report(World world, long seed, int index, Arm arm, Bridge nativeBridge, PrintWriter out) {
        out.println("world_index,seed,arm,bridge,panel,length,n,final,all,positions,correct_states,correct_bits,order_hits,order_n,first_held_correct,first_held_n");
        for (Bridge bridge : List.of(nativeBridge, Bridge.HARD_FACTORS)) {
            int[][] total = new int[2][2], correct = new int[2][2], nBits = new int[2][2];
            for (int x = 0; x < STATES; x++) for (int action = 0; action < ACTIONS; action++) {
                int y = world.apply(x, action);
                int i = held(index, x) ? 1 : 0, j = held(index, y) ? 1 : 0;
                int p = predict(x, new int[] {action}, bridge)[0];
                total[i][j]++;
                if (p == y) correct[i][j]++;
                nBits[i][j] += FACTORS - Integer.bitCount(p ^ y);
            }
            for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++)
                out.printf("%d,%d,%s,%s,one_%d_%d,1,%d,%d,%d,%d,%d,%d,0,0,0,0%n",
                        index, seed, arm, bridge, i, j, total[i][j], correct[i][j], correct[i][j], total[i][j], correct[i][j], nBits[i][j]);
            for (int length : new int[]{2, 8, 20, 50}) for (boolean novel : new boolean[]{false, true}) {
                int fin = 0, exact = 0, right = 0, bits = 0, pairs = 0, nCross = 0, rightCross = 0, nPairs = 0;
                Random random = new Random(71041 + length + index * 100L + (novel ? 1000 : 0));
                for (int i = 0; i < PANEL; i++) {
                    int x;
                    do x = random.nextInt(STATES); while (held(index, x) != novel);
                    int[] actions = random.ints(length, 0, ACTIONS).toArray();
                    int[] truth = targets(world, x, actions), pred = predict(x, actions, bridge);
                    if (truth[length - 1] == pred[length - 1]) fin++;
                    if (Arrays.equals(truth, pred)) exact++;
                    boolean crossed = false;
                    for (int j = 0; j < length; j++) {
                        int wrong = Integer.bitCount(truth[j] ^ pred[j]);
                        if (wrong == 0) right++;
                        bits += FACTORS - wrong;
                        if (!crossed && held(index, truth[j])) {
                            crossed = true;
                            nCross++;
                            if (wrong == 0) rightCross++;
                        }
                    }
                    int at = random.nextInt(length - 1);
                    int tmp = actions[at];
                    actions[at] = actions[at + 1];
                    actions[at + 1] = tmp;
                    int alternative = targets(world, x, actions)[length - 1];
                    if (alternative != truth[length - 1]) {
                        nPairs++;
                        if (truth[length - 1] == pred[length - 1] && predict(x, actions, bridge)[length - 1] == alternative) pairs++;
                    }
                }
                out.printf("%d,%d,%s,%s,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d%n",
                        index, seed, arm, bridge, novel ? "start_held" : "start_seen", length, PANEL, fin, exact,
                        PANEL * length, right, bits, pairs, nPairs, rightCross, nCross);
            }
        }
    }

    public static void main(String[] args) throws Exception {
        if (args.length == 1 && args[0].equals("test")) {
            for (int index = 0; index < 2; index++) validate(new World(34101 + index), index);
            var net = new HnaFactorHoldout(17);
            var original = new HnaFactorPilot(17);
            for (Bridge bridge : Bridge.values()) for (int x = 0; x < STATES; x++)
                if (!Arrays.equals(net.predict(x, new int[]{0, 7, 3}, bridge), original.predict(x, new int[]{0, 7, 3}, bridge)))
                    throw new AssertionError("Changed E1 transition graph");
            System.out.println("E2: support, bit coverage, signed-permutation identifiability and E1 parity passed");
            return;
        }
        if (args.length != 4) throw new IllegalArgumentException("arm world-index output classpath-signature");
        Arm arm = Arm.valueOf(args[0]);
        int index = Integer.parseInt(args[1]);
        if (index < 0 || index > 1) throw new IllegalArgumentException("Unexpected world");
        long seed = 17 + index;
        var world = new World(34101 + index);
        validate(world, index);
        var net = new HnaFactorHoldout(seed);
        Bridge bridge = arm == Arm.STRICT_LATENT ? Bridge.LATENT : Bridge.SOFT_FACTORS;
        Trial[] data = support(world, index, arm);
        Path output = Path.of(args[2]);
        Files.createDirectories(output);
        String signature = String.join("/", "E2", args[0], args[1], args[3], HnaReinject.N3.toString());
        int start = 0;
        for (int step = UPDATES; step >= 600; step -= 600) {
            Path file = output.resolve("state-" + step + ".bin");
            if (Files.exists(file)) {
                if (HnaReinjectState.load(file, signature, net.model.params) != step) throw new IllegalStateException("Bad checkpoint step");
                start = step;
                break;
            }
        }
        for (int step = start; step < UPDATES; step++) {
            net.update(data, (34101 + index) * 351L + seed, step, bridge);
            if ((step + 1) % 600 == 0) HnaReinjectState.save(output.resolve("state-" + (step + 1) + ".bin"), signature, net.model.params);
        }
        System.err.println("support_triples=" + data.length);
        try (var out = new PrintWriter(Files.newBufferedWriter(output.resolve("e2.csv")))) {
            net.report(world, seed, index, arm, bridge, out);
            if (out.checkError()) throw new java.io.IOException("Could not write E2 evaluation");
        }
    }
}
