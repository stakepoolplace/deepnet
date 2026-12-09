package fr.rcrn.icl;

import fr.rcrn.neural.ad.Mat;
import fr.rcrn.neural.ad.Ops;
import fr.rcrn.neural.ad.Tape;

import java.io.PrintWriter;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/** E1: each input and output component is an observed bit; there is no complete-state ID in the network. */
public final class HnaFactorPilot {
    enum Bridge { LATENT, SOFT_FACTORS, HARD_FACTORS }
    static final int FACTORS = 3, STATES = 1 << FACTORS, ACTIONS = 8, UPDATES = 1200, BATCH = 8;
    static final int[] QUERIES = {HcmtWorld.BOS, HcmtWorld.Q, HcmtWorld.SEP};
    private final Hna model;

    HnaFactorPilot(long seed) { model = new Hna(HnaReinject.N3, seed); }

    static final class World {
        final int[][] perm = new int[ACTIONS][FACTORS];
        final int[] mask = new int[ACTIONS];
        World(long seed) {
            Random random = new Random(seed);
            for (int action = 0; action < ACTIONS; action++) {
                int shift = random.nextInt(FACTORS);
                for (int j = 0; j < FACTORS; j++) perm[action][j] = (j + shift) % FACTORS;
                mask[action] = (action + (int)(seed % ACTIONS)) % ACTIONS;
            }
        }

        int apply(int state, int action) {
            int result = mask[action];
            for (int j = 0; j < FACTORS; j++) result ^= ((state >> perm[action][j]) & 1) << j;
            return result;
        }
    }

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

    private void update(World world, long seed, int t, Bridge bridge) {
        Random random = new Random(seed * 7211 + t * 8177);
        model.params.zeroGrad();
        for (int i = 0; i < BATCH; i++) {
            int initial = random.nextInt(STATES), a = random.nextInt(ACTIONS), b = random.nextInt(ACTIONS);
            int consequence = world.apply(initial, a), terminal = world.apply(consequence, b);
            Tape.reset();
            Step first = step(encode(initial), a);
            Step second = step(next(first, bridge), b);
            Tape.backward(Ops.add(Ops.crossEntropyRows(first.logits, bits(consequence)),
                    Ops.crossEntropyRows(second.logits, bits(terminal))));
        }
        model.params.scaleGrad(1.0 / BATCH);
        model.params.clipGlobalNorm(1);
        model.params.adamStep(.001 * Math.min(1, (t + 1) / 100.0));
        if (!model.params.allFinite()) throw new ArithmeticException("Nonfinite parameters");
        Tape.reset();
    }

    private void report(World world, long worldSeed, long seed, Bridge arm, PrintWriter out) {
        int one = 0;
        for (int x = 0; x < STATES; x++) for (int action = 0; action < ACTIONS; action++)
            if (predict(x, new int[] {action}, arm)[0] == world.apply(x, action)) one++;
        var bridges = new ArrayList<>(List.of(arm, Bridge.HARD_FACTORS));
        for (Bridge bridge : bridges) for (int length : new int[]{2, 8, 20, 50}) {
            int finals = 0, all = 0, correct = 0, positions = 0, correctBits = 0;
            Random random = new Random(71041 + length + worldSeed);
            for (int i = 0; i < 64; i++) {
                int state = random.nextInt(STATES);
                int[] actions = random.ints(length, 0, ACTIONS).toArray();
                int[] pred = predict(state, actions, bridge);
                boolean exact = true;
                for (int j = 0; j < length; j++) {
                    state = world.apply(state, actions[j]);
                    int wrongBits = Integer.bitCount(state ^ pred[j]);
                    correctBits += FACTORS - wrongBits;
                    positions++;
                    if (wrongBits == 0) correct++;
                    else exact = false;
                }
                if (pred[length - 1] == state) finals++;
                if (exact) all++;
            }
            out.printf("%d,%d,%s,%s,%d,64,%d,%d,%d,%d,%d,%d,%d%n", worldSeed, seed, arm, bridge,
                    length, finals, all, positions, correct, correctBits, one, STATES * ACTIONS);
        }
    }

    public static void main(String[] args) throws Exception {
        if (args.length != 5) throw new IllegalArgumentException("bridge world seed output classpath-signature");
        var arm = Bridge.valueOf(args[0]);
        if (arm == Bridge.HARD_FACTORS) throw new IllegalArgumentException("Hard bridge is an inference intervention");
        long world = Long.parseLong(args[1]), seed = Long.parseLong(args[2]);
        Path output = Path.of(args[3]);
        Files.createDirectories(output);
        var net = new HnaFactorPilot(seed);
        var environment = new World(world);
        String signature = String.join("/", "E1", args[0], args[1], args[2], args[4], HnaReinject.N3.toString());
        int start = 0;
        for (int t = UPDATES; t >= 600; t -= 600) {
            Path file = output.resolve("state-" + t + ".bin");
            if (Files.exists(file)) {
                start = HnaReinjectState.load(file, signature, net.model.params);
                if (start != t) throw new java.io.IOException("Unexpected step in " + file);
                break;
            }
        }
        for (int t = start; t < UPDATES; t++) {
            net.update(environment, world * 351L + seed, t, arm);
            if ((t + 1) % 600 == 0) HnaReinjectState.save(output.resolve("state-" + (t + 1) + ".bin"), signature, net.model.params);
        }
        try (var report = new PrintWriter(Files.newBufferedWriter(output.resolve("factor.csv")))) {
            report.println("world,seed,train,inference,length,n,final,all,positions,correct_states,correct_bits,transitions,transition_n");
            net.report(environment, world, seed, arm, report);
            if (report.checkError()) throw new java.io.IOException("Could not write E1 evaluation");
        }
    }
}
