package fr.rcrn.icl;

import fr.rcrn.attention.ContextualAttention;
import fr.rcrn.neural.Embedding;
import fr.rcrn.neural.LayerNormLayer;
import fr.rcrn.neural.Linear;
import fr.rcrn.neural.Mlp;
import fr.rcrn.neural.ad.Mat;
import fr.rcrn.neural.ad.Ops;
import fr.rcrn.neural.ad.ParamStore;
import fr.rcrn.neural.ad.Tape;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/** HNA-01. All groups use the same operations. Tasks enter only through the observable tokens. */
final class Hna {
    enum Exchange { NONE, FIXED, LEARNED }
    record Config(int groups, int rounds, int width, int hidden, boolean shared, Exchange exchange) {
        Config {
            if (groups < 1 || rounds < 1 || width < 2 || width % 2 != 0 || hidden < 1
                    || exchange == null || (groups == 1 && exchange != Exchange.NONE))
                throw new IllegalArgumentException("Invalid group configuration");
        }
    }

    /** Replacement is at the output of one round, before that round's group exchange. */
    record Intervention(int round, int group, int position, double[] donor) {}
    record Output(Mat logits, Mat[] groups, List<List<Mat>> productions) {}

    private static final class Group {
        final ContextualAttention attention;
        final LayerNormLayer norm;
        final Mlp transform;
        final Mlp gate;

        Group(ParamStore ps, String name, Config c, Random random) {
            attention = new ContextualAttention(ps, name + ".att", c.width, 2, Hcmt.NB, true, false, random);
            norm = new LayerNormLayer(ps, name + ".ln", c.width);
            transform = new Mlp(ps, name + ".ff", 2 * c.width, c.hidden, c.width, random);
            gate = c.exchange == Exchange.LEARNED ? new Mlp(ps, name + ".gate", 2 * c.width, c.width, 1, random) : null;
        }

        Mat propose(Mat state, double[][] mask, double[][][] rel) {
            Mat query = norm.forward(state);
            return Ops.add(state, attention.forward(query, query, rel, null, null, null, mask).out);
        }

        Mat advance(Mat proposal, Mat message) {
            return Ops.add(proposal, transform.forward(Ops.concatCols(List.of(proposal, message))));
        }
    }

    final Config config;
    final ParamStore params = new ParamStore();
    final Embedding tokens, groupIds;
    final LayerNormLayer readNorm;
    final Linear answer;
    private final Group[] groups;

    Hna(Config config, long seed) {
        this.config = config;
        Random random = new Random(seed);
        tokens = new Embedding(params, "tokens", HcmtWorld.VOCAB, config.width, random);
        groupIds = new Embedding(params, "groups", config.groups, config.width, random);
        groups = new Group[config.groups];
        for (int i = 0; i < groups.length; i++) {
            groups[i] = config.shared && i > 0 ? groups[0] : new Group(params, "g" + i, config, random);
        }
        readNorm = new LayerNormLayer(params, "read.ln", config.width);
        answer = new Linear(params, "read.answer", config.width, HcmtWorld.NF, random);
    }

    Output forward(int[] input, Intervention patch) {
        return forwardUnits(tokens.lookup(input), patch);
    }

    /** The caller supplies complete units in chronological order. Each row becomes one causal position. */
    Output forwardUnits(Mat embedded, Intervention patch) {
        if (embedded.r == 0 || embedded.c != config.width)
            throw new IllegalArgumentException("Expected a nonempty sequence at model width");
        if (patch != null && (patch.round < 0 || patch.round >= config.rounds ||
                patch.group < 0 || patch.group >= groups.length ||
                patch.position < -1 || patch.position >= embedded.r ||
                (patch.donor != null && (patch.position < 0 || patch.donor.length != config.width))))
            throw new IllegalArgumentException("Invalid intervention site or dimensions");
        Mat[] states = new Mat[groups.length];
        for (int i = 0; i < groups.length; i++) states[i] = Ops.addRow(embedded, groupIds.lookup(i));

        double[][] mask = Hcmt.causal(embedded.r);
        double[][][] relative = Hcmt.RelPos.causal(embedded.r);
        List<List<Mat>> trace = new ArrayList<>();
        for (int round = 0; round < config.rounds; round++) {
            List<Mat> proposals = new ArrayList<>();
            for (int i = 0; i < groups.length; i++) {
                Mat proposal = groups[i].propose(states[i], mask, relative);
                if (patch != null && patch.group == i && patch.round == round) proposal = replace(proposal, patch);
                proposals.add(proposal);
            }
            trace.add(List.copyOf(proposals));
            // Synchronous exchange. Every message uses the proposals from this same round.
            for (int i = 0; i < groups.length; i++) states[i] = groups[i].advance(proposals.get(i), mix(i, proposals));
        }
        Mat pooled = states[0];
        for (int i = 1; i < states.length; i++) pooled = Ops.add(pooled, states[i]);
        return new Output(answer.forward(readNorm.forward(Ops.scale(pooled, 1.0 / states.length))),
                states, List.copyOf(trace));
    }

    private Mat mix(int receiver, List<Mat> proposals) {
        Mat self = proposals.get(receiver);
        if (config.exchange == Exchange.NONE) return self;
        if (config.exchange == Exchange.FIXED) {
            Mat sum = proposals.get(0);
            for (int j = 1; j < proposals.size(); j++) sum = Ops.add(sum, proposals.get(j));
            return Ops.scale(sum, 1.0 / proposals.size());
        }
        List<Mat> scores = new ArrayList<>();
        for (Mat sender : proposals) scores.add(groups[receiver].gate.forward(Ops.concatCols(List.of(self, sender))));
        Mat weights = Ops.softmaxRows(Ops.concatCols(scores));
        Mat sum = new Mat(self.r, self.c);
        for (int j = 0; j < proposals.size(); j++) {
            Mat broadcast = Ops.matmul(Ops.sliceCols(weights, j, j + 1), Hcmt.ones(1, self.c));
            sum = Ops.add(sum, Ops.mul(proposals.get(j), broadcast));
        }
        return sum;
    }

    private Mat replace(Mat proposal, Intervention patch) {
        if (patch.position == -1) return new Mat(proposal.r, proposal.c);
        List<Mat> rows = new ArrayList<>();
        int p = patch.position;
        if (p > 0) rows.add(Ops.sliceRows(proposal, 0, p));
        rows.add(patch.donor == null ? new Mat(1, proposal.c) : Mat.row(patch.donor));
        if (p + 1 < proposal.r) rows.add(Ops.sliceRows(proposal, p + 1, proposal.r));
        return Ops.concatRows(rows);
    }

    Mat loss(HcmtWorld.Episode e) {
        Mat logits = forward(e.tokens, null).logits;
        return Ops.crossEntropy(Ops.sliceRows(logits, logits.r - 1, logits.r), e.answer);
    }

    void step(List<HcmtWorld.Episode> batch, double lr) {
        if (batch.isEmpty()) throw new IllegalArgumentException("Empty batch");
        params.zeroGrad();
        for (var episode : batch) {
            Tape.reset();
            Tape.backward(loss(episode));
        }
        params.scaleGrad(1.0 / batch.size());
        params.clipGlobalNorm(1);
        params.adamStep(lr);
        Tape.reset();
    }
}
