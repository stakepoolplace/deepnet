package fr.rcrn.icl;

import fr.rcrn.attention.ContextualAttention;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.Random;

/**
 * V20 LAT-01 (préparation, NON entraîné) : copie instrumentée de `fr.rcrn.evaluation.baseline.SequenceTransformer` (mêmes paramètres, mêmes noms, même ordre d'enregistrement : les poids d'un SequenceTransformer se
 * rechargent tels quels). Modifications minimales : (1) `forwardEmb` prend directement une matrice d'entrées continues [T × d] (aucune table de jetons) ; (2) retourne les logits ET les états cachés (après LayerNorm finale) ;
 * (3) construction des entrées : `embedTokens` (jeton + position) et `positionRow(p)` pour les étapes latentes (la position de chaque nouvelle étape est T, T+1, …) ; (4) `softEmbed` = Σ_k p_k·E[k] avec p = softmax(logits/τ)
 * tronquée aux n meilleurs puis renormalisée (Soft Thinking) — distincte des logits bruts et de l'état caché ; (5) réinjection de l'état caché (COCONUT) : la ligne cachée h_t devient l'entrée de l'étape suivante (+ position).
 * Le masque causal est conservé ; les gradients se propagent à travers les étapes latentes par l'autodiff (le ruban enregistre toute la chaîne).
 */
public final class LatTransformer {
    public final ParamStore ps = new ParamStore();
    public final int vocab, d, maxLen;
    private final Embedding tok, pos;
    private final ContextualAttention[] att;
    private final LayerNormLayer[] ln1, ln2;
    private final Mlp[] ff;
    private final LayerNormLayer lnf;
    private final Linear out;

    public LatTransformer(int vocab, int d, int heads, int layers, int dff, int maxLen, long seed) {
        Random rnd = new Random(seed); this.vocab = vocab; this.d = d; this.maxLen = maxLen;
        tok = new Embedding(ps, "a.tok", vocab, d, rnd); pos = new Embedding(ps, "a.pos", maxLen, d, rnd);
        att = new ContextualAttention[layers]; ln1 = new LayerNormLayer[layers]; ln2 = new LayerNormLayer[layers]; ff = new Mlp[layers];
        for (int l = 0; l < layers; l++) { att[l] = new ContextualAttention(ps, "a.att" + l, d, heads, 0, false, false, rnd); ln1[l] = new LayerNormLayer(ps, "a.ln1_" + l, d); ln2[l] = new LayerNormLayer(ps, "a.ln2_" + l, d); ff[l] = new Mlp(ps, "a.ff" + l, d, dff, d, rnd); }
        lnf = new LayerNormLayer(ps, "a.lnf", d); out = new Linear(ps, "a.out", d, vocab, rnd);
    }
    public Mat positionRow(int p) { return pos.lookup(p); }
    public Mat tokenRows(int... ids) { return tok.lookup(ids); }
    public Mat embedTokens(int[] tokens) { int[] p = new int[tokens.length]; for (int i = 0; i < p.length; i++) p[i] = i; return Ops.add(tok.lookup(tokens), pos.lookup(p)); }
    public static final class Out { public Mat logits, hidden; }
    /** x : entrées continues [T × d] (position déjà incluse). Masque causal. */
    public Out forwardEmb(Mat x) {
        int t = x.r; if (t > maxLen) throw new IllegalArgumentException("séquence trop longue"); double[][] causal = new double[t][t];
        for (int i = 0; i < t; i++) for (int j = i + 1; j < t; j++) causal[i][j] = -1e9;
        for (int l = 0; l < att.length; l++) { Mat h = ln1[l].forward(x); x = Ops.add(x, att[l].forward(h, h, null, null, null, null, causal).out); x = Ops.add(x, ff[l].forward(ln2[l].forward(x))); }
        Out o = new Out(); o.hidden = lnf.forward(x); o.logits = out.forward(o.hidden); return o;
    }
    public Mat forwardTokens(int[] tokens) { return forwardEmb(embedTokens(tokens)).logits; }
    /** Soft Thinking : Σ_k p_k E[k], p = softmax(logits/τ) tronquée aux n meilleurs et renormalisée. Les probabilités sont traitées comme des poids différentiables (aucune sélection discrète). */
    public Mat softEmbed(Mat logitsRow, int topN, double temp) {
        int v = logitsRow.c; Mat scaled = Ops.scale(logitsRow, 1.0 / temp); double[] raw = scaled.v.clone(); Integer[] idx = new Integer[v]; for (int i = 0; i < v; i++) idx[i] = i; java.util.Arrays.sort(idx, (a, b) -> Double.compare(raw[b], raw[a]));
        double[][] mask = new double[1][v]; for (int i = 0; i < v; i++) mask[0][i] = -1e9; for (int i = 0; i < Math.min(topN, v); i++) mask[0][idx[i]] = 0.0;
        Mat p = Ops.softmaxRows(Ops.add(scaled, Mat.of(mask)));        // softmax sur le sous-ensemble des n meilleurs (équivaut à tronquer puis renormaliser)
        return Ops.matmul(p, tok.E);
    }
    /** Probabilités (softmax tronquée) seules, pour inspection : ligne [1 × V] de somme 1. */
    public double[] probs(Mat logitsRow, int topN, double temp) {
        Mat scaled = Ops.scale(logitsRow, 1.0 / temp); int v = logitsRow.c; double[] raw = scaled.v.clone(); Integer[] idx = new Integer[v]; for (int i = 0; i < v; i++) idx[i] = i; java.util.Arrays.sort(idx, (a, b) -> Double.compare(raw[b], raw[a]));
        double[] p = new double[v]; double mx = raw[idx[0]], s = 0; for (int i = 0; i < Math.min(topN, v); i++) { p[idx[i]] = Math.exp(raw[idx[i]] - mx); s += p[idx[i]]; } for (int i = 0; i < v; i++) p[i] /= s; return p;
    }
    /** Étapes latentes de type COCONUT : réinjecte l'état caché de la dernière position comme entrée suivante (+ position), n fois ; retourne les logits finaux et la liste des états. */
    public Out coconut(int[] prefix, int nLatent) {
        Mat x = embedTokens(prefix); Out o = forwardEmb(x);
        for (int s = 0; s < nLatent; s++) { Mat h = Ops.sliceRows(o.hidden, o.hidden.r - 1, o.hidden.r); Mat nx = Ops.add(h, positionRow(x.r)); x = Ops.concatRows(java.util.List.of(x, nx)); o = forwardEmb(x); }
        return o;
    }
    /** Étapes latentes de type Soft Thinking : l'entrée suivante est le mélange pondéré des embeddings de jetons (+ position). */
    public Out softThinking(int[] prefix, int nLatent, int topN, double temp) {
        Mat x = embedTokens(prefix); Out o = forwardEmb(x);
        for (int s = 0; s < nLatent; s++) { Mat lr = Ops.sliceRows(o.logits, o.logits.r - 1, o.logits.r); Mat nx = Ops.add(softEmbed(lr, topN, temp), positionRow(x.r)); x = Ops.concatRows(java.util.List.of(x, nx)); o = forwardEmb(x); }
        return o;
    }
}
