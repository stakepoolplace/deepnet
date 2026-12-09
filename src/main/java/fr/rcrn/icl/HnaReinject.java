package fr.rcrn.icl;

import fr.rcrn.neural.ad.Mat;
import fr.rcrn.neural.ad.Ops;
import fr.rcrn.neural.ad.Param;
import fr.rcrn.neural.ad.Tape;

import java.util.Arrays;
import java.util.Random;

/** E0. The learning modes select an interface, and the scoring modes select interventions. */
final class HnaReinject {
    static final Hna.Config N3 = new Hna.Config(3, 2, 16, 32, false, Hna.Exchange.FIXED);
    enum Train { R0, R1, R3, R5, R0P }
    enum Run { NATIVE, R2, R2_PERTURB, R4, R4_SHUFFLED }
    record Example(HnaStateScan.Input input, int[] truth, int firstFunction) {}
    record Pair(Example original, Example swapped) {}

    final Hna model;
    final Train arm;
    final Param alignment;

    HnaReinject(Train arm, long seed) {
        this.arm = arm;
        model = new Hna(N3, seed);
        alignment = arm == Train.R1 ? model.params.add(new Param("reinject.alignment", N3.width(), N3.width())) : null;
        if (alignment != null) for (int i = 0; i < alignment.r; i++) alignment.set(i, i, 1);
    }

    Mat next(HnaStateScan.Step step, Mat codes) {
        return switch (arm) {
            case R1 -> Ops.matmul(step.latent(), alignment);
            case R3 -> HnaStateScan.softState(step.logits(), codes);
            default -> step.latent();
        };
    }

    Mat loss(Example e, HcmtWorld w, Random probeRandom) {
        var words = e.input.words();
        var first = HnaStateScan.transition(model, model.tokens.lookup(e.input.initialToken()), words.getFirst());
        Mat carried = next(first, arm == Train.R3 ? HnaStateScan.stateCodes(model) : null);
        var second = HnaStateScan.transition(model, carried, words.getLast());
        Mat loss = Ops.add(Ops.crossEntropy(first.logits(), e.truth[0]), Ops.crossEntropy(second.logits(), e.truth[1]));
        if (arm == Train.R5 || arm == Train.R0P) {
            int alternative;
            do {
                alternative = probeRandom.nextInt(w.words.length);
            } while (w.heldBi[e.firstFunction][w.wordF[alternative]] ||
                    w.wordF[alternative] == functionOf(w, words.getLast()));
            Mat input = arm == Train.R5 ? carried : code(e.truth[0]);
            Mat queried = HnaStateScan.transition(model, input, w.words[alternative]).logits();
            loss = Ops.add(loss, Ops.crossEntropy(queried, w.apply(w.wordF[alternative], e.truth[0])));
        }
        return loss;
    }

    private static int functionOf(HcmtWorld w, int[] letters) {
        for (int i = 0; i < w.words.length; i++) if (Arrays.equals(w.words[i], letters)) return w.wordF[i];
        throw new IllegalArgumentException("Expected words from this world");
    }

    Mat code(int id) { return model.tokens.lookup(HcmtWorld.TOK_STATE + id); }

    int[] autonomous(HnaStateScan.Input input, Run run) {
        if (run != Run.NATIVE && run != Run.R2 && run != Run.R2_PERTURB) throw new IllegalArgumentException("Oracle is a separate scoring path");
        int[] predictions = new int[input.words().size()];
        Tape.reset();
        Mat state = model.tokens.lookup(input.initialToken()).detach();
        Mat codes = arm == Train.R3 && run == Run.NATIVE ? HnaStateScan.stateCodes(model).detach() : null;
        for (int i = 0; i < predictions.length; i++) {
            Tape.reset();
            var step = HnaStateScan.transition(model, state, input.words().get(i));
            predictions[i] = argmax(step.logits());
            if (i + 1 < predictions.length) {
                if (run == Run.NATIVE) state = next(step, codes).detach();
                else {
                    int chosen = HnaStateScan.argmax(step.logits(), HcmtWorld.NS);
                    if (run == Run.R2_PERTURB && i == predictions.length / 2 - 1) chosen = (chosen + 1) % HcmtWorld.NS;
                    state = code(chosen).detach();
                }
            }
        }
        Tape.reset();
        return predictions;
    }

    int[] teacher(Example e, Run run) {
        if (run != Run.R4 && run != Run.R4_SHUFFLED) throw new IllegalArgumentException("Oracle intervention required");
        int[] predictions = new int[e.truth.length];
        int state = e.input.initialToken() - HcmtWorld.TOK_STATE;
        for (int i = 0; i < predictions.length; i++) {
            Tape.reset();
            predictions[i] = argmax(HnaStateScan.transition(model, code(state), e.input.words().get(i)).logits());
            state = run == Run.R4 ? e.truth[i] : (e.truth[i] + 1) % HcmtWorld.NS;
        }
        Tape.reset();
        return predictions;
    }

    int transitionHits(HcmtWorld w) {
        int hits = 0;
        for (int j = 0; j < HcmtWorld.NS; j++) for (int word = 0; word < w.words.length; word++) {
            Tape.reset();
            if (argmax(HnaStateScan.single(model, j, w.words[word])) == w.apply(w.wordF[word], j)) hits++;
        }
        return hits;
    }

    static int argmax(Mat mat) { return HnaStateScan.argmax(mat, mat.c); }

    static Example fromEpisode(HcmtWorld.Episode e) {
        return new Example(HnaStateScan.input(e, HnaStateScan.Words.LETTERS), HnaFeedbackPilot.consequences(e), e.fseq[0]);
    }

    static Example example(HcmtWorld w, int initial, int[] ids) {
        var words = Arrays.stream(ids).mapToObj(id -> w.words[id].clone()).toList();
        int[] truth = new int[ids.length];
        int state = initial;
        for (int i = 0; i < ids.length; i++) truth[i] = state = w.apply(w.wordF[ids[i]], state);
        return new Example(new HnaStateScan.Input(HcmtWorld.TOK_STATE + initial, words), truth, w.wordF[ids[0]]);
    }

    static Example example(HcmtWorld w, Random r, int length) {
        return example(w, r.nextInt(HcmtWorld.NS), r.ints(length, 0, w.words.length).toArray());
    }

    static Pair orderPair(HcmtWorld w, Random r, int length) {
        for (int attempt = 0; attempt < 1000; attempt++) {
            int x = r.nextInt(HcmtWorld.NS);
            int[] ids = r.ints(length, 0, w.words.length).toArray();
            int i = r.nextInt(length - 1);
            Example a = example(w, x, ids);
            int tmp = ids[i];
            ids[i] = ids[i + 1];
            ids[i + 1] = tmp;
            Example b = example(w, x, ids);
            if (a.truth[length - 1] != b.truth[length - 1]) return new Pair(a, b);
        }
        throw new IllegalStateException("Insufficient order pairs");
    }
}
