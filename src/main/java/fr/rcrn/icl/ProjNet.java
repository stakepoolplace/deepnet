package fr.rcrn.icl;

import fr.rcrn.attention.ContextualAttention;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — PROJ-01 : modèles comparés sur {@link ProjWorld} (directive §8), à nombre de paramètres apparié.
 * <ul>
 *  <li>EMB  — embedding unique : vue = identité, aucune dépendance au contexte (plancher structurel).</li>
 *  <li>CONCAT — conditionnement générique : vue = lnc(MLP([identité ; contexte])) (même structure de score symétrique que CPROJ).</li>
 *  <li>MHA  — attention multi-têtes classique : Transformer causal (2 blocs, 4 têtes, sans position, plongements de rôle) sur
 *            [contexte] sonde SEP candidats Q ; pointeur sur les sorties des candidats.</li>
 *  <li>CPROJ — projections contextuelles apprises (copie de {@code Hcmt.ContextProj}, avec crochets d'intervention) : vue = lnc(Σ_m α_m(ctx)·e·W_m),
 *            α = softmax(G·ctx) ; M = 8 projections ≠ K = 3 propriétés (aucune dimension programmée).</li>
 *  <li>CPROJ_PRIV — référence PRIVILÉGIÉE : M = K et α fixé = indicatrice des propriétés du contexte (dimensions programmées).</li>
 * </ul>
 * Score (modèles à vues) : logit_i = ⟨v(p, C), v(c_i, C)⟩ / (D·τ). Contexte = somme des plongements des jetons de propriété (anonymes).
 * usage : ProjNet <EMB|CONCAT|MHA|CPROJ|CPROJ_PRIV> <monde> <graine> <maj> [evalEvery]
 */
public final class ProjNet {
    static final int D = 64, M = 8; static final double TAU = 0.1;
    // copies locales (indépendantes des évolutions de Hcmt) : normalisation sans paramètre, matrice de 1, bloc Transformer causal sans position
    static final Mat ONE = Ops.constant(new double[][] { fill(D, 1) }), ZERO = Ops.constant(new double[][] { fill(D, 0) });
    static double[] fill(int n, double x) { double[] a = new double[n]; Arrays.fill(a, x); return a; }
    static Mat lnc(Mat x) { return Ops.layerNorm(x, ONE, ZERO); }
    static Mat ones(int r, int c) { double[][] a = new double[r][c]; for (double[] x : a) Arrays.fill(x, 1); return Ops.constant(a); }
    static double[][] causal(int n) { double[][] m = new double[n][n]; for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) m[i][j] = -1e9; return m; }
    static final class Stack { final LayerNormLayer[] l1, l2; final ContextualAttention[] at; final Mlp[] ff; final LayerNormLayer ln;
        Stack(ParamStore ps, String n, int nb, int dff, Random r) { l1 = new LayerNormLayer[nb]; l2 = new LayerNormLayer[nb]; at = new ContextualAttention[nb]; ff = new Mlp[nb];
            for (int i = 0; i < nb; i++) { l1[i] = new LayerNormLayer(ps, n + ".b" + i + ".l1", D); l2[i] = new LayerNormLayer(ps, n + ".b" + i + ".l2", D); at[i] = new ContextualAttention(ps, n + ".b" + i + ".at", D, 4, 1, false, false, r); ff[i] = new Mlp(ps, n + ".b" + i + ".ff", D, dff, D, r); } ln = new LayerNormLayer(ps, n + ".ln", D); }
        Mat fwd(Mat x) { double[][] mk = causal(x.r); for (int i = 0; i < at.length; i++) { Mat h = l1[i].forward(x); x = Ops.add(x, at[i].forward(h, h, null, null, null, null, mk).out); x = Ops.add(x, ff[i].forward(l2[i].forward(x))); } return ln.forward(x); } }
    enum Kind { EMB, CONCAT, MHA, CPROJ, CPROJ_PRIV }
    final Kind kind; final ProjWorld w; final ParamStore ps = new ParamStore(); final Embedding tok, role; final Mlp mlp; final Stack st; final Linear ptr;
    final Param[] W; final Linear gate; final int nProj;
    /** interventions (CPROJ) : α imposé, projections neutralisées ; contexte transplanté (tous) */
    double[] alphaOverride; boolean[] projOff; int[] ctxOverride;

    ProjNet(Kind k, ProjWorld w, long seed, int width) { this.kind = k; this.w = w; Random r = new Random(seed * 7919 + 3);
        tok = new Embedding(ps, "tok", ProjWorld.VOCAB, D, r);
        role = k == Kind.MHA ? new Embedding(ps, "role", 5, D, r) : null; st = k == Kind.MHA ? new Stack(ps, "st", 2, width, r) : null; ptr = k == Kind.MHA ? new Linear(ps, "ptr", D, 1, r) : null;
        mlp = k == Kind.CONCAT ? new Mlp(ps, "mlp", 2 * D, width, D, r) : null;
        nProj = k == Kind.CPROJ ? M : k == Kind.CPROJ_PRIV ? ProjWorld.K : 0;
        W = new Param[nProj]; for (int m = 0; m < nProj; m++) W[m] = ps.add(Param.xavier("cp.W" + m, D, D, r)); gate = k == Kind.CPROJ ? new Linear(ps, "cp.g", D, nProj, r) : null; }

    static ProjNet make(Kind k, ProjWorld w, long seed) { if (k != Kind.CONCAT && k != Kind.MHA) return new ProjNet(k, w, seed, 0);
        long target = new ProjNet(Kind.CPROJ, w, seed, 0).ps.count(); ProjNet best = null; for (int h = 8; h <= 512; h += 4) { ProjNet m = new ProjNet(k, w, seed, h); if (best == null || Math.abs(m.ps.count() - target) < Math.abs(best.ps.count() - target)) best = m; } return best; }

    Mat ctxVec(int[] ctx) { int[] c = ctxOverride != null ? ctxOverride : ctx; int[] t = new int[c.length]; for (int i = 0; i < c.length; i++) t[i] = w.propTok[c[i]]; return Ops.matmul(ones(1, c.length), tok.lookup(t)); }
    double[] alpha(int[] ctx) { if (alphaOverride != null) return alphaOverride.clone(); if (kind == Kind.CPROJ_PRIV) { int[] c = ctxOverride != null ? ctxOverride : ctx; double[] a = new double[nProj]; for (int k : c) a[k] = 1.0 / c.length; return a; }
        Mat a = Ops.softmaxRows(gate.forward(ctxVec(ctx))); return a.copyOfRow(0); }

    /** vues [n × D] des entités es dans le contexte ctx (modèles à vues ; pour MHA : sortie à la position de la sonde de la suite [ctx] e). */
    Mat views(int[] es, int[] ctx) { int[] t = new int[es.length]; for (int i = 0; i < es.length; i++) t[i] = w.entTok[es[i]]; Mat e = tok.lookup(t);
        switch (kind) {
            case EMB: return lnc(e);
            case CONCAT: return lnc(mlp.forward(Ops.concatCols(Arrays.asList(e, Ops.matmul(ones(es.length, 1), ctxVec(ctx))))));
            case MHA: { List<Mat> rows = new ArrayList<>(); for (int x : es) { int[] c = ctxOverride != null ? ctxOverride : ctx; int[] s = new int[c.length + 1]; int[] ro = new int[s.length]; for (int i = 0; i < c.length; i++) s[i] = w.propTok[c[i]]; s[c.length] = w.entTok[x]; ro[c.length] = 1;
                Mat h = st.fwd(Ops.add(tok.lookup(s), role.lookup(ro))); rows.add(Ops.sliceRows(h, s.length - 1, s.length)); } return Ops.concatRows(rows); }
            default: { Mat a; if (kind == Kind.CPROJ && alphaOverride == null) { a = Ops.softmaxRows(gate.forward(ctxVec(ctx))); } else a = Ops.constant(new double[][] { alpha(ctx) });
                Mat s = null; Mat oJ = ones(es.length, 1), oD = ones(1, D);
                for (int m = 0; m < nProj; m++) { if (projOff != null && projOff[m]) continue; Mat am = Ops.matmul(oJ, Ops.matmul(Ops.sliceCols(a, m, m + 1), oD)); Mat t2 = Ops.mul(Ops.matmul(e, W[m]), am); s = s == null ? t2 : Ops.add(s, t2); }
                return s == null ? Ops.constant(new double[es.length][D]) : lnc(s); } } }

    Mat logits(ProjWorld.Episode ep) {
        if (kind == Kind.MHA) { int[] c = ctxOverride != null ? ctxOverride : ep.ctx; int n = c.length + 3 + ep.cands.length; int[] s = new int[n], ro = new int[n]; int i = 0;
            for (int k : c) { s[i] = w.propTok[k]; ro[i++] = 0; } s[i] = w.entTok[ep.probe]; ro[i++] = 1; s[i] = ProjWorld.SEP; ro[i++] = 2; int c0 = i; for (int x : ep.cands) { s[i] = w.entTok[x]; ro[i++] = 3; } s[i] = ProjWorld.Q; ro[i] = 4;
            Mat h = st.fwd(Ops.add(tok.lookup(s), role.lookup(ro))); return Ops.transpose(ptr.forward(Ops.sliceRows(h, c0, c0 + ep.cands.length))); }
        int[] es = new int[ep.cands.length + 1]; es[0] = ep.probe; System.arraycopy(ep.cands, 0, es, 1, ep.cands.length); Mat v = views(es, ep.ctx);
        return Ops.scale(Ops.matmul(Ops.sliceRows(v, 0, 1), Ops.transpose(Ops.sliceRows(v, 1, es.length))), 1.0 / (D * TAU)); }

    int predict(ProjWorld.Episode e) { Tape.reset(); Mat l = logits(e); int b = 0; for (int j = 1; j < l.c; j++) if (l.get(0, j) > l.get(0, b)) b = j; return b; }
    double step(List<ProjWorld.Episode> batch, double lr) { ps.zeroGrad(); double L = 0; for (ProjWorld.Episode e : batch) { Tape.reset(); Mat l = Ops.crossEntropy(logits(e), e.answer); L += l.scalar(); Tape.backward(l); }
        ps.scaleGrad(1.0 / batch.size()); ps.clipGlobalNorm(1.0); ps.adamStep(lr); return L / batch.size(); }

    // ------------------------------------------------------------------ mesures
    double acc(ProjWorld.Split s, int n, long seed) { Random r = new Random(seed); int ok = 0; for (int i = 0; i < n; i++) { ProjWorld.Episode e = w.gen(r, s); if (predict(e) == e.answer) ok++; } return ok / (double) n; }
    double accCtx(int[] ctx, ProjWorld.Split s, int n, long seed) { Random r = new Random(seed); int ok = 0, c = 0; while (c < n) { ProjWorld.Episode e = w.gen(r, s); if (!Arrays.equals(e.ctx, ctx)) continue; c++; if (predict(e) == e.answer) ok++; } return ok / (double) n; }
    /** cohérence contrefactuelle : les deux membres de la paire corrects */
    double cfCoherence(ProjWorld.Split s, int n, long seed) { Random r = new Random(seed); int ok = 0; for (int i = 0; i < n; i++) { ProjWorld.Episode[] p = w.contextPair(r, s); if (predict(p[0]) == p[0].answer && predict(p[1]) == p[1].answer) ok++; } return ok / (double) n; }
    /** transplantation du contexte : contexte de b imposé à a → part des réponses qui SUIVENT b (même sonde, mêmes candidats) */
    double cfTransplant(ProjWorld.Split s, int n, long seed) { Random r = new Random(seed); int ok = 0; for (int i = 0; i < n; i++) { ProjWorld.Episode[] p = w.contextPair(r, s); ctxOverride = p[1].ctx; int y = predict(p[0]); ctxOverride = null; if (y == p[1].answer) ok++; } return ok / (double) n; }

    double[][] allViews(int[] ctx) { Tape.reset(); int[] es = new int[ProjWorld.NE]; for (int e = 0; e < es.length; e++) es[e] = e; Mat v = views(es, ctx); double[][] o = new double[ProjWorld.NE][]; for (int e = 0; e < o.length; e++) o[e] = v.copyOfRow(e); return o; }
    static double cos(double[] a, double[] b) { double ab = 0, aa = 0, bb = 0; for (int i = 0; i < a.length; i++) { ab += a[i] * b[i]; aa += a[i] * a[i]; bb += b[i] * b[i]; } return ab / Math.sqrt(aa * bb + 1e-12); }
    /** sélectivité de la propriété-ensemble P sur des vues : cos moyen (même valeur sur P) − cos moyen (valeur différente sur P) */
    double selectivity(double[][] v, int[] P) { double s1 = 0, s0 = 0; int n1 = 0, n0 = 0; for (int a = 0; a < v.length; a++) for (int b = a + 1; b < v.length; b++) { double c = cos(v[a], v[b]); if (w.match(a, b, P)) { s1 += c; n1++; } else { s0 += c; n0++; } } return s1 / n1 - s0 / n0; }
    /** identité inter-contextes : part des entités dont la vue en C1 a pour plus proche voisin (cos) sa propre vue en C2 (hasard 1/27) */
    static double identity(double[][] v1, double[][] v2) { int ok = 0; for (int a = 0; a < v1.length; a++) { int best = -1; double bc = -9; for (int b = 0; b < v2.length; b++) { double c = cos(v1[a], v2[b]); if (c > bc) { bc = c; best = b; } } if (best == a) ok++; } return ok / (double) v1.length; }
    /** décodage d'identité par la vue (même contexte) : nombre d'entités distinctes (vues non confondues : cos < 0,999 avec toutes les autres) / NE */
    static double distinct(double[][] v) { int ok = 0; for (int a = 0; a < v.length; a++) { boolean u = true; for (int b = 0; b < v.length; b++) if (b != a && cos(v[a], v[b]) > 0.999) { u = false; break; } if (u) ok++; } return ok / (double) v.length; }

    static String f3(double x) { return String.format(Locale.ROOT, "%.3f", x); }
    static final int[][] ALLCTX = { { 0 }, { 1 }, { 2 }, { 0, 1 }, { 0, 2 }, { 1, 2 } };
    static String cs(int[] c) { StringBuilder b = new StringBuilder("{"); for (int i = 0; i < c.length; i++) b.append(i > 0 ? "," : "").append(c[i]); return b.append("}").toString(); }

    void report() {
        StringBuilder b = new StringBuilder("ACC_PAR_CONTEXTE"); for (int[] c : ProjWorld.TRAIN_CTX) b.append(" VAL").append(cs(c)).append("=").append(f3(accCtx(c, ProjWorld.Split.VAL, 300, 41)));
        for (int k = 0; k < ProjWorld.K; k++) b.append(" TEST_PAIR{").append(k).append("}=").append(f3(accCtx(new int[] { k }, ProjWorld.Split.TEST_PAIR, 300, 43))); b.append(" TEST_CTX{1,2}=").append(f3(acc(ProjWorld.Split.TEST_CTX, 300, 47))); System.out.println(b);
        System.out.println("CONTREFACTUEL coherence_VAL=" + f3(cfCoherence(ProjWorld.Split.VAL, 300, 51)) + " coherence_TEST_PAIR=" + f3(cfCoherence(ProjWorld.Split.TEST_PAIR, 300, 53)) + " transplant_suit_VAL=" + f3(cfTransplant(ProjWorld.Split.VAL, 300, 57)) + " (hasard ~0,25)");
        if (kind == Kind.MHA) { System.out.println("VUES (MHA : sortie à la position de la sonde de la suite [ctx] e)"); }
        double[][][] V = new double[ALLCTX.length][][]; for (int i = 0; i < ALLCTX.length; i++) V[i] = allViews(ALLCTX[i]);
        b = new StringBuilder("SELECTIVITE (ligne = contexte des vues ; colonnes = propriété mesurée P0 P1 P2)"); for (int i = 0; i < ALLCTX.length; i++) { b.append("\n  vues").append(cs(ALLCTX[i])).append(":"); for (int k = 0; k < ProjWorld.K; k++) b.append(" P").append(k).append("=").append(f3(selectivity(V[i], new int[] { k }))); b.append(" conj").append(cs(ALLCTX[i])).append("=").append(f3(selectivity(V[i], ALLCTX[i]))); } System.out.println(b);
        double dsel = 0; for (int k = 0; k < 3; k++) { double own = selectivity(V[k], new int[] { k }), oth = 0; for (int k2 = 0; k2 < 3; k2++) if (k2 != k) oth += selectivity(V[k2], new int[] { k }) / 2; dsel += (own - oth) / 3; }
        double id = 0; int np = 0; for (int i = 0; i < ALLCTX.length; i++) for (int j = 0; j < ALLCTX.length; j++) if (i != j) { id += identity(V[i], V[j]); np++; } id /= np;
        double ds = 0; for (double[][] v : V) ds += distinct(v) / V.length;
        System.out.println("SYNTHESE dSel_contexte=" + f3(dsel) + " identite_inter_contextes=" + f3(id) + " (hasard 0,037) vues_distinctes=" + f3(ds));
        if (kind == Kind.CPROJ || kind == Kind.CPROJ_PRIV) {
            b = new StringBuilder("ALPHA par contexte :"); for (int[] c : ALLCTX) { double[] a = alpha(c); b.append(" ").append(cs(c)).append("=["); for (int m = 0; m < a.length; m++) b.append(m > 0 ? " " : "").append(String.format(Locale.ROOT, "%.2f", a[m])); b.append("]"); } System.out.println(b);
            b = new StringBuilder("ALPHA_FORCE (α = indicatrice de la projection m ; sélectivité P0 P1 P2 des vues)"); for (int m = 0; m < nProj; m++) { alphaOverride = new double[nProj]; alphaOverride[m] = 1; double[][] v = allViews(new int[] { 0 }); b.append("\n  m").append(m).append(":"); for (int k = 0; k < 3; k++) b.append(" P").append(k).append("=").append(f3(selectivity(v, new int[] { k }))); } alphaOverride = null; System.out.println(b);
            b = new StringBuilder("NEUTRALISATION (projection m retirée → exactitude VAL par contexte simple {0},{1},{2})"); for (int m = 0; m < nProj; m++) { projOff = new boolean[nProj]; projOff[m] = true; b.append("\n  sans m").append(m).append(":"); for (int k = 0; k < 3; k++) b.append(" ").append(f3(accCtx(new int[] { k }, ProjWorld.Split.VAL, 150, 61))); } projOff = null; System.out.println(b); }
    }

    public static void main(String[] a) { Kind k = Kind.valueOf(a[0]); long world = Long.parseLong(a[1]), seed = Long.parseLong(a[2]); int upd = Integer.parseInt(a[3]), every = a.length > 4 ? Integer.parseInt(a[4]) : 500; long t0 = System.currentTimeMillis();
        ProjWorld w = new ProjWorld(world); ProjNet m = make(k, w, seed);
        System.out.println("PROJNET modele=" + k + " monde=" + world + " graine=" + seed + " maj=" + upd + " params=" + m.ps.count() + " lot=32 lr=1e-3");
        Random r = new Random(seed * 1000 + world); double L = 0;
        for (int s = 0; s < upd; s++) { List<ProjWorld.Episode> b = new ArrayList<>(); for (int i = 0; i < 32; i++) b.add(w.gen(r, ProjWorld.Split.TRAIN)); L += m.step(b, 1e-3 * Math.min(1, (s + 1) / 100.0));
            if ((s + 1) % every == 0 || s + 1 == upd) { System.out.println("EVAL maj=" + (s + 1) + " perte=" + f3(L / every) + " VAL=" + f3(m.acc(ProjWorld.Split.VAL, 300, 7)) + " TEST_PAIR=" + f3(m.acc(ProjWorld.Split.TEST_PAIR, 300, 9)) + " TEST_CTX=" + f3(m.acc(ProjWorld.Split.TEST_CTX, 300, 11)) + " TEST_N6=" + f3(m.acc(ProjWorld.Split.TEST_N6, 300, 13)) + " cf_VAL=" + f3(m.cfCoherence(ProjWorld.Split.VAL, 200, 15)) + " secs=" + (System.currentTimeMillis() - t0) / 1000); L = 0; } }
        m.report(); System.out.println("TOTAL_SECS " + (System.currentTimeMillis() - t0) / 1000); }
}
