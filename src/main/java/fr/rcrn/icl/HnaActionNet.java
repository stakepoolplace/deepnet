package fr.rcrn.icl;

import fr.rcrn.neural.Embedding;
import fr.rcrn.neural.ad.Mat;
import fr.rcrn.neural.ad.Ops;
import fr.rcrn.neural.ad.Tape;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

/** HNA transition over observable ActWorld factors. Feasibility is predicted separately. */
final class HnaActionNet {
    enum Bridge { LATENT, SOFT_FACTORS }
    private static final int FIELDS = 1 + ActWorld.NOBJ * (ActWorld.NF + 1);
    private record Step(Mat logits, Mat latent) {}

    final Hna model;
    private final Embedding observations;
    private final int[] queries;

    HnaActionNet(int seed) {
        model = new Hna(HnaReinject.N3, seed);
        observations = new Embedding(model.params, "action.observations", ActWorld.VOCAB + FIELDS + 1,
                model.config.width(), new Random(seed * 71L + 19));
        queries = java.util.stream.IntStream.range(ActWorld.VOCAB, ActWorld.VOCAB + FIELDS + 1).toArray();
    }

    private static int classes(int field) {
        if (field == 0) return ActWorld.NOBJ + 1;
        return feature(field) < ActWorld.NF ? 2 : ActWorld.LMAX + 1;
    }

    private static int feature(int field) { return (field - 1) % (ActWorld.NF + 1); }
    private static int object(int field) { return (field - 1) / (ActWorld.NF + 1); }

    private static int firstToken(int field) {
        if (field == 0) return ActWorld.TOK_HELD;
        int feature = feature(field);
        return feature < ActWorld.NF ? ActWorld.TOK_FV + 2 * feature : ActWorld.TOK_LVL;
    }

    private static int value(int field, int[] state) {
        if (field == 0) return state[0] + 1;
        int feature = feature(field), object = object(field);
        return feature < ActWorld.NF ? (state[object + 1] >> feature) & 1 : state[ActWorld.NOBJ + object + 1];
    }

    private Mat encode(int[] state) {
        int[] tokens = new int[FIELDS];
        for (int j = 0; j < tokens.length; j++) tokens[j] = firstToken(j) + value(j, state);
        return observations.lookup(tokens);
    }

    private Step step(Mat state, int[] scene, int[] action) {
        int[] kinds = Arrays.stream(scene).map(t -> ActWorld.TOK_KIND + t).toArray();
        Mat input = Ops.concatRows(List.of(observations.lookup(kinds), state, observations.lookup(action), observations.lookup(queries)));
        var pass = model.forwardUnits(input, null);
        int start = input.r - queries.length;
        Mat latent = pass.groups()[0];
        for (int j = 1; j < pass.groups().length; j++) latent = Ops.add(latent, pass.groups()[j]);
        return new Step(Ops.sliceRows(pass.logits(), start, input.r),
                Ops.scale(Ops.sliceRows(latent, start, start + FIELDS), 1.0 / pass.groups().length));
    }

    private static Mat field(Mat logits, int row, int width) {
        return Ops.sliceCols(Ops.sliceRows(logits, row, row + 1), 0, width);
    }

    private Mat carry(Step step, Bridge bridge) {
        if (bridge == Bridge.LATENT) return step.latent;
        var rows = new ArrayList<Mat>(FIELDS);
        for (int j = 0; j < FIELDS; j++) {
            int from = firstToken(j), n = classes(j);
            rows.add(HnaStateScan.softState(field(step.logits, j, n), Ops.sliceRows(observations.E, from, from + n)));
        }
        return Ops.concatRows(rows);
    }

    private static HnaActionRollout.Prediction read(Step step) {
        int[] s = ActWorld.blank();
        for (int j = 0; j < FIELDS; j++) {
            int v = HnaStateScan.argmax(field(step.logits, j, classes(j)), classes(j));
            if (j == 0) s[0] = v - 1;
            else if (feature(j) < ActWorld.NF) s[1 + object(j)] |= v << feature(j);
            else s[1 + ActWorld.NOBJ + object(j)] = v;
        }
        return new HnaActionRollout.Prediction(HnaStateScan.argmax(field(step.logits, FIELDS, 2), 2) == 1, s);
    }

    List<HnaActionRollout.Prediction> predict(HnaActionRollout.Observation e, Bridge bridge) {
        var trace = new ArrayList<HnaActionRollout.Prediction>();
        Tape.reset();
        Mat state = encode(e.initial()).detach();
        for (int i = 0; i < e.actions().size(); i++) {
            Tape.reset();
            Step step = step(state, e.scene(), e.actions().get(i));
            trace.add(read(step));
            if (i + 1 < e.actions().size()) state = carry(step, bridge).detach();
        }
        Tape.reset();
        return List.copyOf(trace);
    }

    Mat loss(HnaActionRollout.Episode episode, Bridge bridge) {
        var visible = episode.observations();
        Mat state = encode(visible.initial());
        Mat total = new Mat(1, 1);
        for (int i = 0; i < visible.actions().size(); i++) {
            Step step = step(state, visible.scene(), visible.actions().get(i));
            var observed = episode.truth().get(i);
            Mat factors = new Mat(1, 1);
            for (int j = 0; j < FIELDS; j++)
                factors = Ops.add(factors, Ops.crossEntropy(field(step.logits, j, classes(j)), value(j, observed.state())));
            Mat feasible = Ops.crossEntropy(field(step.logits, FIELDS, 2), observed.feasible() ? 1 : 0);
            total = Ops.add(total, Ops.add(feasible, Ops.scale(factors, 1.0 / FIELDS)));
            if (i + 1 < visible.actions().size()) state = carry(step, bridge);
        }
        return Ops.scale(total, 1.0 / visible.actions().size());
    }

    HnaActionRollout.Prediction oneStep(int[] scene, int[] state, int[] action) {
        Tape.reset();
        try { return read(step(encode(state), scene, action)); }
        finally { Tape.reset(); }
    }
}
