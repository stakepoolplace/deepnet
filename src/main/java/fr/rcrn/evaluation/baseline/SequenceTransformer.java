package fr.rcrn.evaluation.baseline;

import fr.rcrn.attention.ContextualAttention;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * Baseline A : petit Transformer séquentiel (décodeur causal, pré-LayerNorm) prédisant le jeton suivant. Aucun graphe
 * conceptuel dynamique : les faits sont sérialisés en jetons. Construit avec le MÊME autodiff que RCRN.
 */
public final class SequenceTransformer {
    public final ParamStore ps = new ParamStore();
    private final int vocab, d, maxLen;
    private final Embedding tok, pos;
    private final ContextualAttention[] att;
    private final LayerNormLayer[] ln1, ln2;
    private final Mlp[] ff;
    private final LayerNormLayer lnf;
    private final Linear out;

    public SequenceTransformer(int vocab, int d, int heads, int layers, int dff, int maxLen, long seed) {
        Random rnd = new Random(seed);
        this.vocab = vocab; this.d = d; this.maxLen = maxLen;
        tok = new Embedding(ps, "a.tok", vocab, d, rnd);
        pos = new Embedding(ps, "a.pos", maxLen, d, rnd);
        att = new ContextualAttention[layers]; ln1 = new LayerNormLayer[layers]; ln2 = new LayerNormLayer[layers]; ff = new Mlp[layers];
        for (int l = 0; l < layers; l++) {
            att[l] = new ContextualAttention(ps, "a.att" + l, d, heads, 0, false, false, rnd);
            ln1[l] = new LayerNormLayer(ps, "a.ln1_" + l, d);
            ln2[l] = new LayerNormLayer(ps, "a.ln2_" + l, d);
            ff[l] = new Mlp(ps, "a.ff" + l, d, dff, d, rnd);
        }
        lnf = new LayerNormLayer(ps, "a.lnf", d);
        out = new Linear(ps, "a.out", d, vocab, rnd);
    }

    /** Logits [T × vocab] pour chaque position. */
    public Mat forward(int[] tokens) {
        int t = tokens.length;
        if (t > maxLen) throw new IllegalArgumentException("séquence trop longue : " + t + " > " + maxLen);
        int[] p = new int[t];
        for (int i = 0; i < t; i++) p[i] = i;
        Mat x = Ops.add(tok.lookup(tokens), pos.lookup(p));
        double[][] causal = new double[t][t];
        for (int i = 0; i < t; i++) for (int j = i + 1; j < t; j++) causal[i][j] = -1e9;
        for (int l = 0; l < att.length; l++) {
            Mat h = ln1[l].forward(x);
            x = Ops.add(x, att[l].forward(h, h, null, null, null, null, causal).out);
            x = Ops.add(x, ff[l].forward(ln2[l].forward(x)));
        }
        return out.forward(lnf.forward(x));
    }

    /** Entropie croisée sur les positions pos in [from, T-2] : prédire tokens[pos+1]. */
    public Mat lossFrom(int[] tokens, int from) {
        Mat logits = forward(tokens);
        int n = tokens.length - 1 - from;
        int[] targets = new int[n];
        for (int i = 0; i < n; i++) targets[i] = tokens[from + 1 + i];
        return Ops.crossEntropyRows(Ops.sliceRows(logits, from, from + n), targets);
    }

    /** Génération gloutonne à partir d'un préfixe jusqu'à `end` ou maxNew jetons. Retourne les jetons générés. */
    public List<Integer> generate(int[] prefix, int maxNew, int end) {
        List<Integer> seq = new ArrayList<>();
        for (int t : prefix) seq.add(t);
        List<Integer> gen = new ArrayList<>();
        for (int i = 0; i < maxNew && seq.size() < maxLen; i++) {
            Tape.reset();
            int[] cur = seq.stream().mapToInt(Integer::intValue).toArray();
            Mat lg = forward(cur);
            int best = 0;
            int last = cur.length - 1;
            for (int j = 1; j < vocab; j++) if (lg.get(last, j) > lg.get(last, best)) best = j;
            seq.add(best);
            gen.add(best);
            if (best == end) break;
        }
        return gen;
    }
}
