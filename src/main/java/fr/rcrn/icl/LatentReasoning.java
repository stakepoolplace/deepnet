package fr.rcrn.icl;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — Raisonnement continu générique (addendum « raisonnement continu »). Réutilise LatTransformer (V20 : copie instrumentée du SequenceTransformer avec accès aux logits, aux états cachés, Soft Thinking et COCONUT sur le Transformer plat)
 * et le généralise à une interface indépendante de l'architecture :
 *  - Cfg : mode {OFF, COCONUT, SOFT, PAUSE}, nombre d'étapes (0, 1, 2, 4, …), top-n, température ;
 *  - softMixRows : logits → probabilités tronquées/renormalisées → embedding pondéré Σ p_k E[k] (Soft Thinking), version matricielle (une distribution par ligne) ;
 *  - Codebook : adaptation CONTINUE aux unités conceptuelles (aucun vocabulaire discret imposé) : prototypes appris C (M×d), distribution sur prototypes calculée par l'état lui-même, état ← Σ p_j C_j (distinct de l'algorithme original, qui opère sur le vocabulaire de jetons) ;
 *  - refine : récurrence latente sur un état matriciel quelconque (COCONUT : réinjection directe de l'état ; SOFT : réinjection du mélange de prototypes ; PAUSE : emplacements supplémentaires non réinjectés = calcul supplémentaire sans réinjection) ;
 *  - rollout : séquence [LATENT | TOKEN] sur un LatTransformer (pour le Transformer plat, avec jetons discrets intermédiaires supervisés, étapes latentes COCONUT/SOFT et pause) ;
 *  - CNet3Lat : CNet v3 (tableau latent) avec tours supplémentaires de regroupement réutilisant les poids du dernier tour.
 * Désactivé (steps = 0 ou mode OFF) : AUCUN paramètre supplémentaire n'est créé et les sorties sont identiques au modèle de référence.
 */
public final class LatentReasoning {
    public enum Mode { OFF, COCONUT, SOFT, PAUSE }
    public static final class Cfg { public Mode mode = Mode.OFF; public int steps = 0, topN = 8; public double tau = 1.0; public boolean on() { return mode != Mode.OFF && steps > 0; }
        public static Cfg of(Mode m, int n) { Cfg c = new Cfg(); c.mode = m; c.steps = n; return c; } public String toString() { return mode + "/" + steps; } }
    public interface Step { Mat apply(Mat state); }
    /** Soft Thinking matriciel : pour chaque ligne de `logits` (r×V), softmax(logits/τ) restreinte aux n meilleurs, renormalisée ; retourne P·table (r×d). Les probabilités sont différentiables ; le choix des n meilleurs est un indice discret (gradient du mélange seulement). */
    public static Mat softMixRows(Mat logits, Mat table, int topN, double tau) {
        int r = logits.r, v = logits.c; Mat scaled = Ops.scale(logits, 1.0 / tau); double[][] mask = new double[r][v];
        for (int i = 0; i < r; i++) { Integer[] idx = new Integer[v]; for (int j = 0; j < v; j++) idx[j] = j; final int ii = i; Arrays.sort(idx, (a, b) -> Double.compare(scaled.get(ii, b), scaled.get(ii, a))); Arrays.fill(mask[i], -1e9); for (int k = 0; k < Math.min(topN, v); k++) mask[i][idx[k]] = 0.0; }
        return Ops.matmul(Ops.softmaxRows(Ops.add(scaled, Mat.of(mask))), table);
    }
    /** Prototypes conceptuels continus appris (adaptation des unités conceptuelles ; aucun vocabulaire discret). */
    public static final class Codebook { public final Param C; public final Linear score; final int topN; final double tau;
        public Codebook(ParamStore ps, String name, int d, int M, int topN, double tau, Random rnd) { C = ps.add(Param.normal(name + ".C", M, d, 0.5, rnd)); score = new Linear(ps, name + ".score", d, M, rnd); this.topN = Math.min(topN, M); this.tau = tau; }
        public Mat mix(Mat state) { return softMixRows(score.forward(state), C, topN, tau); } }
    /** Récurrence latente. COCONUT : état ← step(état). SOFT : état ← step(codebook.mix(état)). PAUSE : `pause` (n×d, appris) est ajouté aux lignes, une seule passe, les lignes de pause sont retirées (calcul supplémentaire sans réinjection). */
    public static Mat refine(Mat state, Step step, Cfg c, Codebook cb, Mat pause) {
        if (!c.on()) return state; int rows = state.r;
        switch (c.mode) {
            case COCONUT: for (int k = 0; k < c.steps; k++) state = step.apply(state); return state;
            case SOFT: for (int k = 0; k < c.steps; k++) state = step.apply(cb.mix(state)); return state;
            case PAUSE: return Ops.sliceRows(step.apply(Ops.concatRows(Arrays.asList(state, Ops.sliceRows(pause, 0, c.steps)))), 0, rows);
            default: return state;
        }
    }
    // ---------- Transformer plat : séquences [LATENT | TOKEN] ----------
    public static final class Item { final boolean latent; final int token; final boolean supervised; Item(boolean l, int t, boolean s) { latent = l; token = t; supervised = s; }
        public static Item latent() { return new Item(true, -1, false); } public static Item token(int t, boolean supervised) { return new Item(false, t, supervised); } }
    public static final class Roll { public Mat answer; public List<Mat> losses = new ArrayList<>(); public List<Mat> latentStates = new ArrayList<>(); }
    /** Déroule prefix puis plan sur un LatTransformer. LATENT : COCONUT = état caché de la dernière position, SOFT = mélange des embeddings de jetons (logits de la dernière position). TOKEN supervisé : entropie croisée de ce jeton sur les logits de la dernière position (forçage de l'enseignant). Retourne les logits de la dernière position. */
    public static Roll rollout(LatTransformer net, int[] prefix, List<Item> plan, Mode mode, int topN, double tau, int[] answerTarget) { return rollout(net, prefix, plan, mode, topN, tau, (List<Mat>) null); }
    /** override : états latents imposés (intervention causale : états d'un autre exemple), dans l'ordre des étapes latentes ; null = calcul normal. */
    public static Roll rollout(LatTransformer net, int[] prefix, List<Item> plan, Mode mode, int topN, double tau, List<Mat> override) {
        Roll R = new Roll(); int li = 0; Mat x = net.embedTokens(prefix); LatTransformer.Out o = net.forwardEmb(x); Mat table = null;
        for (Item it : plan) {
            Mat lastLog = Ops.sliceRows(o.logits, o.logits.r - 1, o.logits.r), nx;
            if (it.latent) { if (mode == Mode.COCONUT) nx = Ops.sliceRows(o.hidden, o.hidden.r - 1, o.hidden.r); else if (mode == Mode.SOFT) nx = net.softEmbed(lastLog, topN, tau); else throw new IllegalArgumentException("latent sans mode"); if (override != null) nx = override.get(li); li++; R.latentStates.add(nx); nx = Ops.add(nx, net.positionRow(x.r)); }
            else { if (it.supervised) R.losses.add(Ops.crossEntropyRows(lastLog, new int[] { it.token })); nx = Ops.add(net.tokenRows(it.token), net.positionRow(x.r)); }
            x = Ops.concatRows(Arrays.asList(x, nx)); o = net.forwardEmb(x);
        }
        R.answer = Ops.sliceRows(o.logits, o.logits.r - 1, o.logits.r); return R;
    }
    /** Génération discrète autorégressive (étapes intermédiaires discrètes, argmax) : n jetons puis réponse. Retourne {jetons intermédiaires..., réponse}. */
    public static int[] generateDiscrete(LatTransformer net, int[] prefix, int n) {
        int[] out = new int[n + 1]; int[] cur = prefix; for (int s = 0; s <= n; s++) { Tape.reset(); Mat l = net.forwardTokens(cur); Mat last = Ops.sliceRows(l, l.r - 1, l.r); int b = 0; for (int j = 1; j < last.c; j++) if (last.get(0, j) > last.get(0, b)) b = j; out[s] = b; cur = Arrays.copyOf(cur, cur.length + 1); cur[cur.length - 1] = b; } return out;
    }
    /** Soft Thinking à l'inférence sur un modèle entraîné à la chaîne discrète (variante fidèle à l'algorithme original : les jetons intermédiaires sont remplacés par le mélange des embeddings, sans réentraînement). */
    public static Mat softInference(LatTransformer net, int[] prefix, int n, int topN, double tau) { return net.softThinking(prefix, n, topN, tau).logits; }
    // ---------- CNet v3 avec tours latents supplémentaires ----------
    public static final class CNet3Lat extends RelComp4.CNet3 {
        final Cfg cfg; final Codebook cb; final Param pause;
        public CNet3Lat(int d, int K, int R, int dff, boolean back, long seed, Cfg cfg) {
            super(d, K, R, dff, back, seed); this.cfg = cfg; Random q = new Random(seed + 991);
            cb = cfg.on() && cfg.mode == Mode.SOFT ? new Codebook(ps, "lat.cb", d, 8, cfg.topN, cfg.tau, q) : null; pause = cfg.on() && cfg.mode == Mode.PAUSE ? ps.add(Param.normal("lat.pause", Math.max(1, cfg.steps), d, 0.3, q)) : null;
        }
        Mat logits(int[] tokens) {
            int t = tokens.length; Mat x = Ops.add(tok.lookup(tokens), pos.lookup(RelComp2.range(t))); double[][] zt = new double[t][t]; Mat h = encL1.forward(x); x = Ops.add(x, enc.forward(h, h, null, null, null, null, zt).out); x = Ops.add(x, encFf.forward(encL2.forward(x)));
            Mat u = Ops.concatRows(Arrays.asList(lat0, ans0)); final Mat xf = x;
            for (int r = 0; r < R; r++) { final int rr = r; u = round(u, x, r, K); if (back && r < R - 1) { Mat hx2 = lt[r].forward(x), hu2 = l3[r].forward(u); x = Ops.add(x, ta[r].forward(hx2, hu2, null, null, null, null, null).out); x = Ops.add(x, tff[r].forward(l2[r].forward(x))); } }
            if (cfg.on()) { final Mat xx = x; final int last = R - 1; u = refine(u, s -> round(s, xx, last, K), cfg, cb, pause); }
            return head.forward(lnf.forward(Ops.sliceRows(u, K, K + 1)));
        }
        /** Un tour : unités ← jetons (cross-attention), auto-attention des unités + FF ; les lignes au-delà de K+1 (emplacements de pause) sont traitées comme des unités supplémentaires. */
        Mat round(Mat u, Mat x, int r, int K) { int n = u.r; double[][] zu = new double[n][n]; Mat hu = l1[r].forward(u), hx = l2[r].forward(x); u = Ops.add(u, xa[r].forward(hu, hx, null, null, null, null, null).out); Mat h2 = l3[r].forward(u); u = Ops.add(u, sa[r].forward(h2, h2, null, null, null, null, zu).out); return Ops.add(u, ff[r].forward(l1[r].forward(u))); }
    }
}
