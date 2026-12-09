package fr.rcrn.icl;

import fr.rcrn.neural.ad.Mat;
import fr.rcrn.neural.ad.Ops;

import java.util.ArrayList;
import java.util.List;

/** A generic recurrent HNA transition with an optional observable-state interface. */
final class HnaStateScan {
    enum Interface { LATENT, SOFT_STATE, HARD_STATE }
    enum Words { ID, LETTERS }
    record Input(int initialToken, List<int[]> words) {
        Input {
            if (initialToken < HcmtWorld.TOK_STATE || initialToken >= HcmtWorld.TOK_STATE + HcmtWorld.NS
                    || words.isEmpty()) throw new IllegalArgumentException("Invalid COMP observation");
            words = words.stream().map(word -> {
                if (word.length == 0) throw new IllegalArgumentException("Empty word");
                for (int token : word)
                    if (token < 0 || token >= HcmtWorld.NL) throw new IllegalArgumentException("Non-letter token inside word");
                return word.clone();
            }).toList();
        }
    }

    private HnaStateScan() {}

    static Input input(HcmtWorld.Episode e, Words words) {
        if (e.tokens.length < 5 || e.tokens[0] != HcmtWorld.BOS ||
                e.tokens[e.tokens.length - 1] != HcmtWorld.Q ||
                e.tokens[1] < HcmtWorld.TOK_STATE || e.tokens[1] >= HcmtWorld.TOK_STATE + HcmtWorld.NS ||
                e.unitEnds.length != e.tokens.length)
            throw new IllegalArgumentException("Expected a COMP token stream with boundaries");
        List<int[]> units = new ArrayList<>();
        int start = 2;
        for (int end = start; end < e.tokens.length - 1; end++) {
            if (e.unitEnds[end] != 1) continue;
            if (words == Words.ID) {
                int id = e.wordIds[end];
                if (id < 0 || id >= HcmtWorld.NW) throw new IllegalArgumentException("Invalid word ID");
                units.add(new int[]{id});
            } else {
                units.add(java.util.Arrays.copyOfRange(e.tokens, start, end + 1));
            }
            start = end + 1;
        }
        if (start != e.tokens.length - 1 || units.isEmpty()) throw new IllegalArgumentException("Incomplete units");
        return new Input(e.tokens[1], List.copyOf(units));
    }

    static Mat stateCodes(Hna model) {
        return Ops.sliceRows(model.tokens.E, HcmtWorld.TOK_STATE, HcmtWorld.TOK_STATE + HcmtWorld.NS);
    }

    static Mat softState(Mat logits, Mat codes) {
        if (logits.r != 1 || logits.c < codes.r || codes.r == 0)
            throw new IllegalArgumentException("Incompatible state scores and codes");
        return Ops.matmul(Ops.softmaxRows(Ops.sliceCols(logits, 0, codes.r)), codes);
    }

    static List<Mat> forward(Hna model, Input input, Interface bridge) {
        Mat state = model.tokens.lookup(input.initialToken);
        Mat codes = bridge == Interface.SOFT_STATE && input.words.size() > 1 ? stateCodes(model) : null;
        List<Mat> outputs = new ArrayList<>(input.words.size());
        for (int i = 0; i < input.words.size(); i++) {
            var step = transition(model, state, input.words.get(i));
            outputs.add(step.logits);
            if (i + 1 == input.words.size()) break;
            state = switch (bridge) {
                case LATENT -> pooledLast(step.groups);
                case SOFT_STATE -> softState(step.logits, codes);
                case HARD_STATE -> model.tokens.lookup(HcmtWorld.TOK_STATE + argmax(step.logits, HcmtWorld.NS));
            };
        }
        return outputs;
    }

    static Mat single(Hna model, int state, int[] word) {
        if (state < 0 || state >= HcmtWorld.NS) throw new IllegalArgumentException("Invalid state");
        return transition(model, model.tokens.lookup(HcmtWorld.TOK_STATE + state), word).logits;
    }

    record Step(Mat logits, Mat[] groups) {
        Mat latent() { return pooledLast(groups); }
    }

    static Step transition(Hna model, Mat state, int[] word) {
        var step = model.forwardUnits(Ops.concatRows(List.of(state, model.tokens.lookup(word))), null);
        return new Step(last(step.logits()), step.groups());
    }

    private static Mat pooledLast(Mat[] groups) {
        Mat sum = last(groups[0]);
        for (int i = 1; i < groups.length; i++) sum = Ops.add(sum, last(groups[i]));
        return Ops.scale(sum, 1.0 / groups.length);
    }

    private static Mat last(Mat matrix) {
        return Ops.sliceRows(matrix, matrix.r - 1, matrix.r);
    }

    static int argmax(Mat row, int width) {
        if (row.r != 1 || width < 1 || width > row.c) throw new IllegalArgumentException("Invalid score row");
        int best = 0;
        for (int j = 1; j < width; j++) if (row.v[j] > row.v[best]) best = j;
        return best;
    }
}
