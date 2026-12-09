package fr.rcrn.icl;

import fr.rcrn.attention.ContextualAttention;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — HCMT-01 : Hierarchical Conceptual Multidimensional Transformer, premier prototype intégré (directive « Convergence architecturale », §5–§17 ;
 * document fondateur : experiments/benchmarks/cog-20261202/v20/ARCHITECTURE_HCMT01.md). PROTOTYPE TECHNIQUE : disponibilité ≠ validation scientifique.
 *
 * Niveau 0 : jetons → plongements propres, attention causale (position ABS | REL | NOPE), prédiction du jeton suivant (+ conséquences élémentaires, option).
 * Niveau k ≥ 1 ({@link Level}, même classe pour tous les niveaux, paramètres propres ou partagés) : regroupe les unités du niveau k−1 en segments
 * (PROVIDED privilégié | LEARNED différentiable | FIXED | SURPRISAL = N2 générique | POLICY = N3 générique), construit ses propres vecteurs conceptuels
 * (regroupement MEAN, comme HLevel, ou TREE : composition récursive à parenthésage diversifié), projection contextuelle multidimensionnelle (option),
 * attention causale propre (ABS | REL | NOPE, distances en positions de concepts), récupération associative REL propre (option), prédictions propres
 * (concept suivant contrastif/EMA, conséquence fonctionnelle).
 * Communication descendante (option) : chaque jeton du segment j consulte, par attention croisée, les PRÉDICTIONS conceptuelles faites à la fin des segments
 * strictement antérieurs (jamais d'information future) ; elle peut aussi influencer la segmentation apprise (second passage, causal).
 * Réponse : depuis le niveau supérieur seulement (dernier état, ou composition TREE des concepts) — aucun contournement direct par le niveau 0.
 * Le regroupement MEAN, la frontière LEARNED (straight-through) et l'encodeur cible EMA + InfoNCE reprennent la conception d'{@link AbsNet.HLevel}
 * (copiés et généralisés ici pour ajouter les positions REL/NOPE par niveau, sans modifier AbsNet utilisé par des expériences figées).
 */
public final class Hcmt {
    enum Pos { ABS, REL, NOPE }
    enum Seg { PROVIDED, LEARNED, FIXED, SURPRISAL, POLICY, ENTROPY }
    enum Pool { MEAN, TREE }
    static final int D = 64, NB = 10, MAXPOS = 256, NS = 6;
    static final double TAU = 0.1, KAPPA = 2.0;
    static final Mat ONE = Ops.constant(new double[][] { filled(D, 1) }), ZERO = Ops.constant(new double[][] { filled(D, 0) });
    static double[] filled(int n, double x) { double[] a = new double[n]; Arrays.fill(a, x); return a; }
    static Mat lnc(Mat x) { return Ops.layerNorm(x, ONE, ZERO); }
    static double[][] causal(int n) { double[][] m = new double[n][n]; for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) m[i][j] = -1e9; return m; }
    static int[] range(int from, int n) { int[] a = new int[n]; for (int i = 0; i < n; i++) a[i] = from + i; return a; }
    static String f3(double x) { return String.format(Locale.ROOT, "%.3f", x); }
    /** masque « soi seulement » : l'élément i n'attend que lui-même. */
    static double[][] selfMask(int n) { double[][] m = new double[n][n]; for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) if (j != i) m[i][j] = -1e9; return m; }
    static Mat ones(int r, int c) { double[][] a = new double[r][c]; for (double[] x : a) Arrays.fill(x, 1); return Ops.constant(a); }

    // ================================================================ REL générique (MLC-GEN2) : biais d'attention appris par tête sur classes de distance
    static final class RelPos {
        static int bucket(int d) { return d < 8 ? d : d < 16 ? 8 : 9; }
        /** auto-attention causale sur une suite de n éléments du même niveau. */
        static double[][][] causal(int n) { double[][][] f = new double[NB][n][n]; for (int i = 0; i < n; i++) for (int j = 0; j <= i; j++) f[bucket(i - j)][i][j] = 1; return f; }
        /** attention croisée : requêtes aux positions qp, clés aux positions kp (même axe) ; seules les clés kp ≤ qp reçoivent une classe. */
        static double[][][] cross(int[] qp, int[] kp) { double[][][] f = new double[NB][qp.length][kp.length]; for (int i = 0; i < qp.length; i++) for (int j = 0; j < kp.length; j++) if (kp[j] <= qp[i]) f[bucket(qp[i] - kp[j])][i][j] = 1; return f; }
    }

    static final class Blk { final LayerNormLayer l1, l2; final ContextualAttention at; final Mlp ff; final boolean rel;
        Blk(ParamStore ps, String n, boolean rel, int dff, Random r) { this.rel = rel; l1 = new LayerNormLayer(ps, n + ".l1", D); l2 = new LayerNormLayer(ps, n + ".l2", D); at = new ContextualAttention(ps, n + ".at", D, 4, NB, rel, false, r); ff = new Mlp(ps, n + ".ff", D, dff, D, r); }
        Mat fwd(Mat x, double[][] mask, double[][][] rf) { Mat h = l1.forward(x); x = Ops.add(x, at.forward(h, h, rel ? rf : null, null, null, null, mask).out); return Ops.add(x, ff.forward(l2.forward(x))); } }

    /** Pile causale d'un niveau, avec son propre encodage positionnel (offset : décalage absolu, ignoré par REL et NOPE). */
    static final class Stack { final Pos pos; final Embedding abs; final Blk[] b; final LayerNormLayer ln; int loops = 1; /* témoin plat apparié en calcul : passes répétées à poids partagés (1 = comportement historique) */
        Stack(ParamStore ps, String n, Pos pos, int nb, int dff, Random r) { this.pos = pos; abs = pos == Pos.ABS ? new Embedding(ps, n + ".pos", MAXPOS, D, r) : null; b = new Blk[nb]; for (int i = 0; i < nb; i++) b[i] = new Blk(ps, n + ".b" + i, pos == Pos.REL, dff, r); ln = new LayerNormLayer(ps, n + ".ln", D); }
        Mat fwd(Mat x, int offset) { return fwd(x, offset, causal(x.r)); }
        Mat fwd(Mat x, int offset, double[][] mk) { int n = x.r; if (abs != null) x = Ops.add(x, abs.lookup(range(Math.min(offset, MAXPOS - n), n))); double[][][] rf = pos == Pos.REL ? RelPos.causal(n) : null; for (int l = 0; l < loops; l++) for (Blk bb : b) x = bb.fwd(x, mk, rf); return ln.forward(x); } }

    /** Projections conceptuelles contextualisées (§11) : l'identité c est conservée ; la vue contextuelle est v = lnc(Σ_m α_m(ctx) · c·W_m), α = softmax(G·ctx).
     *  Les M projections ne sont pas des dimensions sémantiques programmées et ne sont pas des têtes d'attention. */
    static final class ContextProj { final Param[] W; final Linear gate; final int M;
        ContextProj(ParamStore ps, String n, int M, Random r) { this.M = M; W = new Param[M]; for (int m = 0; m < M; m++) W[m] = ps.add(Param.xavier(n + ".W" + m, D, D, r)); gate = new Linear(ps, n + ".g", D, M, r); }
        Mat alpha(Mat ctx) { return Ops.softmaxRows(gate.forward(ctx)); }
        Mat view(Mat c, Mat ctx) { Mat a = alpha(ctx); Mat s = null; Mat oJ = ones(c.r, 1), oD = ones(1, D);
            for (int m = 0; m < M; m++) { Mat am = Ops.matmul(oJ, Ops.matmul(Ops.sliceCols(a, m, m + 1), oD)); Mat t = Ops.mul(Ops.matmul(c, W[m]), am); s = s == null ? t : Ops.add(s, t); } return lnc(s); } }

    /** Opérateur de composition TREE (TREE-01) : clos, binaire, appliqué selon un parenthésage aléatoire (diversité des formes) ou équilibré (r = null). */
    static final class Tree { final Mlp cmp; long compose = 0; Tree(ParamStore ps, String n, Random r) { cmp = new Mlp(ps, n + ".cmp", 2 * D, 128, D, r); }
        Mat comp(Mat a, Mat b) { compose++; return lnc(cmp.forward(Ops.concatCols(Arrays.asList(a, b)))); }
        Mat tree(List<Mat> xs, int lo, int hi, Random r) { if (hi - lo == 1) return xs.get(lo); int k = r == null ? (lo + hi) / 2 : lo + 1 + r.nextInt(hi - lo - 1); return comp(tree(xs, lo, k, r), tree(xs, k, hi, r)); } }

    // ================================================================ niveau conceptuel générique
    static final class Level { final String name; final Pos pos; final Linear bnd, proj, cons; final LayerNormLayer lnz; final Stack st; final Mlp pred; final Tree tree; final Embedding lvEmb;
        final ContextualAttention assoc; final Linear assocOut; final ContextProj cp; final Mlp policy; final boolean selfOnly; final double fold; Linear mixC, sHead, kHead; Linear skOut;
        Level(ParamStore ps, String n, Cfg c, Random r) { name = n; pos = c.posL; bnd = new Linear(ps, n + ".bnd", D, 1, r); proj = new Linear(ps, n + ".proj", D, D, r); lnz = new LayerNormLayer(ps, n + ".lnz", D); st = new Stack(ps, n + ".st", c.posL, c.nbL, c.dff, r);
            pred = new Mlp(ps, n + ".pred", D, c.dff, D, r); cons = new Linear(ps, n + ".cons", D, c.nState, r); tree = new Tree(ps, n + ".tree", r); lvEmb = new Embedding(ps, n + ".lv", 8, D, r);
            assoc = c.assoc ? new ContextualAttention(ps, n + ".assoc", D, 4, NB, true, false, r) : null; assocOut = c.assoc ? new Linear(ps, n + ".assocOut", D, D, r) : null;
            cp = c.ctxProj ? new ContextProj(ps, n + ".cp", c.nProj, r) : null; policy = new Mlp(ps, n + ".policy", 7, 16, 1, r); selfOnly = c.selfConcept; fold = c.fold;
            if (c.treeIn.equals("EC")) mixC = new Linear(ps, n + ".mixC", D, D, r);
            if (c.treeIn.equals("SK") || c.treeIn.equals("SE")) { sHead = new Linear(ps, n + ".sHead", D, D, r); kHead = new Linear(ps, n + ".kHead", D, D, r); skOut = new Linear(ps, n + ".skOut", 2 * D, D, r); } }
        /** vecteurs reçus par TREE (une ligne par unité), selon cfg.treeIn ; renseigne o.S (noyau stable) en SK. */
        Mat treeInput(Out o, String mode) { int J = o.J;
            if (mode.equals("E")) { List<Mat> xs = new ArrayList<>(); for (int j = 0; j < J; j++) xs.add(lnc(Ops.sliceRows(o.Ev, j, j + 1))); return Ops.concatRows(xs); }
            if (mode.equals("C")) return lnc(o.C);
            if (mode.equals("EC")) return lnc(Ops.add(o.Ev, mixC.forward(o.C)));
            if (mode.equals("SE")) { o.S = lnc(sHead.forward(o.Ev)); Mat K = kHead.forward(o.C); return lnc(skOut.forward(Ops.concatCols(Arrays.asList(o.S, K)))); } // STAB-01 : noyau S appris depuis les UNITÉS (E/Ev), composante contextuelle K depuis C
            o.S = lnc(sHead.forward(o.C)); Mat K = kHead.forward(o.C); return lnc(skOut.forward(Ops.concatCols(Arrays.asList(o.S, K)))); }
        static final class Out { Mat E, Ev, C, Pred, P, assocR, T, S; boolean[] ends; int[] slot; int J; int folded = -1; }
        /** U : unités du niveau inférieur [m × D] ; forced : frontières imposées (sinon LEARNED via bnd) ; k : indice du niveau (plongement de niveau, utile si partagé). */
        Out fwd(Mat U, boolean[] forced, Pool pool, int k, Mat ctx, int offset, Interv iv, int lvIdx, Random rnd) {
            int m = U.r; Out o = new Out(); o.ends = new boolean[m]; Mat p = null;
            if (forced == null) { p = Ops.sigmoid(bnd.forward(U)); for (int t = 0; t < m; t++) o.ends[t] = p.v[t] > 0.5; } else System.arraycopy(forced, 0, o.ends, 0, m);
            o.ends[m - 1] = true; o.slot = new int[m]; int s = 0; for (int t = 0; t < m; t++) { o.slot[t] = s; if (o.ends[t]) s++; } int J = s; o.J = J; o.P = p;
            double[][] H = new double[m][J], N = new double[m][J]; int[] cnt = new int[J]; for (int t = 0; t < m; t++) cnt[o.slot[t]]++; for (int t = 0; t < m; t++) { H[t][o.slot[t]] = 1; N[t][o.slot[t]] = 1.0 / cnt[o.slot[t]]; }
            Mat st0 = null; // terme straight-through (valeur nulle, gradient vers les frontières apprises)
            if (p != null) { double[][] L = new double[m][m]; for (int t = 0; t < m; t++) for (int u = 0; u < t; u++) L[t][u] = 1; Mat c = Ops.matmul(Ops.constant(L), p); Mat Cm = Ops.matmul(c, Ops.constant(new double[][] { filled(J, 1) }));
                double[][] Jm = new double[m][J]; for (int t = 0; t < m; t++) for (int j = 0; j < J; j++) Jm[t][j] = j; Mat d = Ops.sub(Cm, Ops.constant(Jm)); Mat S = Ops.softmaxRows(Ops.scale(Ops.mul(d, d), -KAPPA));
                st0 = Ops.matmul(Ops.transpose(Ops.mul(Ops.sub(S, S.detach()), Ops.constant(N))), U); }
            Mat Z;
            if (pool == Pool.TREE) { List<Mat> rows = new ArrayList<>(); int a = 0; for (int j = 0; j < J; j++) { int b = a; while (b < m && o.slot[b] == j) b++; List<Mat> xs = new ArrayList<>(); for (int t = a; t < b; t++) xs.add(lnc(Ops.sliceRows(U, t, t + 1))); rows.add(tree.tree(xs, 0, xs.size(), rnd)); a = b; } Z = Ops.concatRows(rows); }
            else Z = Ops.matmul(Ops.transpose(Ops.mul(Ops.constant(H), Ops.constant(N))), U);
            if (st0 != null) Z = Ops.add(Z, st0);
            Mat E = lnz.forward(proj.forward(Z));
            if (iv != null && iv.neutral != null && iv.neutral[lvIdx]) E = Ops.constant(new double[J][D]);
            if (iv != null && iv.keepOnlyLast && lvIdx == 0 && J > 1) E = Ops.concatRows(Arrays.asList(Ops.constant(new double[J - 1][D]), Ops.sliceRows(E, J - 1, J)));
            if (iv != null && iv.ovLevel == lvIdx && iv.ovIdx >= 0 && iv.ovIdx < J) { List<Mat> parts = new ArrayList<>(); if (iv.ovIdx > 0) parts.add(Ops.sliceRows(E, 0, iv.ovIdx)); parts.add(iv.ovRow); if (iv.ovIdx + 1 < J) parts.add(Ops.sliceRows(E, iv.ovIdx + 1, J)); E = Ops.concatRows(parts); }
            if (fold > 0 && rnd != null && (iv == null || iv.routeOnly) && J >= 3 && rnd.nextDouble() < fold) { int kf = rnd.nextInt(J - 1); // CLOSURE-01 « +fold » : deux unités adjacentes remplacées par leur composé TREE, consommé comme une unité (réponse inchangée par associativité)
                List<Mat> parts = new ArrayList<>(); if (kf > 0) parts.add(Ops.sliceRows(E, 0, kf)); parts.add(tree.comp(lnc(Ops.sliceRows(E, kf, kf + 1)), lnc(Ops.sliceRows(E, kf + 1, kf + 2)))); if (kf + 2 < J) parts.add(Ops.sliceRows(E, kf + 2, J)); E = Ops.concatRows(parts); J = J - 1; o.J = J; o.folded = kf; }
            Mat Ev = (cp != null && ctx != null) ? cp.view(E, ctx) : E;
            Mat x = Ops.add(Ev, Ops.matmul(ones(J, 1), lvEmb.lookup(k)));
            Mat C = selfOnly ? st.fwd(x, offset, selfMask(J)) : st.fwd(x, offset); // selfConcept (FLATCTL) : chaque unité ne voit qu'elle-même (aucune attention entre unités ; paramètres et opérations identiques)
            if (assoc != null && (iv == null || !iv.noAssoc)) { o.assocR = assoc.forward(C, Ev, RelPos.causal(J), null, null, null, causal(J)).out; Mat aT = assocOut.forward(o.assocR); if (iv != null && iv.gateA != 1) aT = iv.gateGradOnly ? aT.detach() : Ops.scale(aT, iv.gateA); C = Ops.add(C, aT); }
            o.E = E; o.Ev = Ev; o.C = C; o.Pred = pred.forward(C); return o; } }

    // ================================================================ configuration, interventions, entrée
    static final class Cfg { /** ROUTE-01 : 0 = somme systématique (historique) ; 1 = routage oracle par type (portes du forward) ; 2 = contrôle « gradient seul » (forward complet, gradient de la tâche coupé vers les mécanismes non routés). */ int route = 0; int V = 16, nAns = 6, nState = 6, levels = 1, nb0 = 2, nbL = 2, dff = 128, fixedW = 2, nProj = 4, nCtx = 4; Pos pos0 = Pos.REL, posL = Pos.REL; Seg seg1 = Seg.PROVIDED, segUp = Seg.FIXED; Pool pool = Pool.MEAN;
        boolean flat = false, flatBnd = false, share = false, legacyHLevel = false, localUnits = false, td = false, tdSeg = false, assoc = false, ctxProj = false, treeAns = false, emaTarget = false, flatPool = false, selfConcept = false, isolatePolicy = false; int flatLoops = 1; double fold = 0, emaMom = 0.99, surprZ = 0.5;
        double wTok = 1, wCons0 = 0, wConcept = 0, wConsL = 0, wAns = 1, wComp = 0, wVar = 0, targetRate = 0.35, wStab = 0;
        /** entrée de TREE (diagnostic des représentations, directive §2/§8) : E (unités, L0 si locales), C (états conceptuels contextualisés, L1), EC (E + projection apprise de C, L2), SK (noyau stable S et composante contextuelle K séparés, L3). */
        String treeIn = "E";
        Cfg copy() { Cfg c = new Cfg(); c.flatLoops = flatLoops; c.V = V; c.nAns = nAns; c.nState = nState; c.levels = levels; c.nb0 = nb0; c.nbL = nbL; c.dff = dff; c.fixedW = fixedW; c.nProj = nProj; c.nCtx = nCtx; c.pos0 = pos0; c.posL = posL; c.seg1 = seg1; c.segUp = segUp; c.pool = pool; c.flat = flat; c.flatBnd = flatBnd; c.share = share; c.legacyHLevel = legacyHLevel; c.localUnits = localUnits; c.td = td; c.tdSeg = tdSeg; c.assoc = assoc; c.ctxProj = ctxProj; c.treeAns = treeAns; c.emaTarget = emaTarget; c.emaMom = emaMom; c.surprZ = surprZ; c.wTok = wTok; c.wCons0 = wCons0; c.wConcept = wConcept; c.wConsL = wConsL; c.wAns = wAns; c.wComp = wComp; c.wVar = wVar; c.targetRate = targetRate; c.wStab = wStab; c.treeIn = treeIn; c.flatPool = flatPool; c.selfConcept = selfConcept; c.isolatePolicy = isolatePolicy; c.fold = fold; return c; } }
    /** Interventions causales : neutralisation par niveau (vecteurs conceptuels mis à zéro), transplantation (niveau, indice, vecteur), suppression du descendant, frontières imposées au niveau 1. */
    static final class Interv { boolean[] neutral; int ovLevel = -1, ovIdx = -1; Mat ovRow; int ovTIdx = -1; Mat ovTRow; /* ovT* : remplacement d'une ligne de l'ENTRÉE de TREE (niveau du haut), addendum CLOSURE */ boolean noTd; boolean[] forceEnds1; boolean keepOnlyLast; boolean noAssoc; boolean noTree; int ctxOverride = -2; /* ROUTE-01 */ double gateT = 1, gateA = 1; boolean gateGradOnly, routeSet, routeOnly; int routeAs = -1; }
    /** Épisode : tok ; from = début du contenu (le dernier jeton est la position de réponse) ; ends[i] = frontière vraie après le jeton de contenu i (PRIVILÉGIÉ) ;
     *  state[t] = conséquence fonctionnelle observée après le jeton t (−1 sinon) ; answer ; ctx (−1 = aucun) ; offset (décalage absolu). */
    static final class In implements java.io.Serializable { private static final long serialVersionUID = 1L; int[] tok; int from; boolean[] ends; boolean[] ends2; int[] state; int answer; int ctx = -1; int offset; int kind = -1; /* indice dans HcmtWorld.KINDS (ROUTE-01) */ int n() { return tok.length; } int m() { return tok.length - 1 - from; } }

    final Cfg cfg; final long seed; final ParamStore ps = new ParamStore(); final Embedding tok, ctxEmb; final Stack s0; final Linear head0, cons0, ansHead, tdOut; final ContextualAttention tdAt; final Param tdStart; final Level[] lv; final AbsNet.HLevel legacy; final Embedding bndEmb; final Mlp predF; final Tree treeF; final Linear projF; final LayerNormLayer lnzF;
    long upFallback = 0; Hcmt ema; final ArrayDeque<double[]> bank = new ArrayDeque<>(); static final int BANK = 128;
    Hcmt(Cfg c, long seed) { if (c.fold > 0 && (c.flat || c.levels > 1 || c.td || c.wConcept > 0 || c.wConsL > 0 || c.wStab > 0 || !c.treeAns)) throw new IllegalArgumentException("fold : supporté seulement pour un niveau, TREE de réponse, sans descendant ni objectifs par unité (concept, consL, stab)");
        this.cfg = c; this.seed = seed; Random r = new Random(seed * 7919 + 101);
        tok = new Embedding(ps, "tok", c.V, D, r); ctxEmb = new Embedding(ps, "ctx", Math.max(1, c.nCtx), D, r); s0 = new Stack(ps, "s0", c.pos0, c.flat ? c.nb0 + 2 : c.nb0, c.dff, r); head0 = new Linear(ps, "head0", D, c.V, r); cons0 = new Linear(ps, "cons0", D, c.nState, r); ansHead = new Linear(ps, "ans", D, c.nAns, r);
        legacy = (!c.flat && c.legacyHLevel) ? new AbsNet.HLevel(ps, "hl1", c.seg1 == Seg.LEARNED ? AbsNet.Group.LEARNED : AbsNet.Group.EXACT, c.nbL, c.dff, r) : null;
        bndEmb = c.flat && c.flatBnd ? new Embedding(ps, "bnd", 2, D, r) : null; predF = c.flat && c.wConcept > 0 ? new Mlp(ps, "predF", D, c.dff, D, r) : null; treeF = c.flat && c.treeAns ? new Tree(ps, "treeF", r) : null;
        projF = c.flat && c.treeAns && c.flatPool ? new Linear(ps, "projF", D, D, r) : null; lnzF = projF != null ? new LayerNormLayer(ps, "lnzF", D) : null; // créés en dernier : ordre des tirages de T0 inchangé
        if (c.flat) { lv = new Level[0]; tdAt = null; tdOut = null; tdStart = null; s0.loops = Math.max(1, c.flatLoops); }
        else if (c.flatLoops != 1) throw new IllegalArgumentException("flatLoops : réservé au témoin plat");
        else { lv = new Level[c.levels]; for (int h = 0; h < c.levels; h++) lv[h] = (c.share && h >= 1) ? lv[0] : new Level(ps, "lv" + (h + 1), c, r); // partagé : tous les niveaux conceptuels = une seule instance (plongement de niveau distinct)
            tdAt = c.td ? new ContextualAttention(ps, "td.at", D, 4, NB, false, false, r) : null; tdOut = c.td ? new Linear(ps, "td.out", D, D, r) : null; tdStart = c.td ? ps.add(Param.normal("td.start", 1, D, 0.5, r)) : null; } }

    // ================================================================ segmentation (niveau 1 : jetons ; niveaux ≥ 2 : concepts)
    /** surprise du niveau 0 : s[t] = −log p(tok[t+1] | ≤ t), détachée (signal pour N2/N3 génériques). */
    static double[] surprisal(Mat logits, int[] tok) { int n = logits.r; double[] s = new double[n]; for (int t = 0; t < n; t++) { double mx = -1e18; for (int v = 0; v < logits.c; v++) mx = Math.max(mx, logits.get(t, v)); double z = 0; for (int v = 0; v < logits.c; v++) z += Math.exp(logits.get(t, v) - mx); s[t] = -(logits.get(t, tok[t + 1]) - mx - Math.log(z)); } return s; }
    /** z-score CAUSAL : statistiques du préfixe s[0..i] seulement (la décision après i ne dépend d'aucune surprise ultérieure). */
    static double[] causalZ(double[] s) { int m = s.length; double[] z = new double[m]; double sum = 0, sq = 0; for (int i = 0; i < m; i++) { sum += s[i]; sq += s[i] * s[i]; double mu = sum / (i + 1), var = Math.max(0, sq / (i + 1) - mu * mu); z[i] = i == 0 ? 0 : (s[i] - mu) / (Math.sqrt(var) + 1e-6); } return z; }
    /** N2 générique : règle CONÇUE — frontière après l'élément i si la surprise de l'élément suivant (observé en i+1) dépasse moyenne + z·écart-type du préfixe. */
    static boolean[] surprisalEnds(double[] sNext, double z) { double[] zz = causalZ(sNext); boolean[] e = new boolean[sNext.length]; for (int i = 0; i < e.length; i++) e[i] = zz[i] > z; return e; }
    /** caractéristiques N3, version CAUSALE de Seg07.CutPolicy : z causal (i, i−1, i−2), surprises brutes (i, i−1), position bornée, biais. */
    static double[][] policyFeatures(double[] sNext) { int n = sNext.length; double[] z = causalZ(sNext); double[][] x = new double[n][7];
        for (int j = 0; j < n; j++) { x[j][0] = z[j]; x[j][1] = j > 0 ? z[j - 1] : 0; x[j][2] = j > 1 ? z[j - 2] : 0; x[j][3] = sNext[j] / 3; x[j][4] = j > 0 ? sNext[j - 1] / 3 : 0; x[j][5] = Math.min(1.0, (j + 1.0) / 32); x[j][6] = 1; } return x; }
    /** surprise conceptuelle (niveaux ≥ 2 ; générique) : 1 − cos(prédiction faite après j−1, concept j). */
    static double[] conceptSurprisal(Level.Out o) { int J = o.J; double[] s = new double[J]; for (int j = 0; j < J; j++) { if (j == 0) { s[j] = 1; continue; } double ab = 0, aa = 0, bb = 0; for (int d = 0; d < D; d++) { double a = o.Pred.get(j - 1, d), b = o.E.get(j, d); ab += a * b; aa += a * a; bb += b * b; } s[j] = 1 - ab / Math.sqrt(aa * bb + 1e-12); } return s; }
    /** frontières du niveau 1 selon la source (aucune n'utilise e.ends sauf PROVIDED) ; sample : tirage de la politique N3 (apprentissage), sinon décision gloutonne. */
    boolean[] ends1(In e, Mat l0, Random rnd, boolean sample, double[] probsOut) { int m = e.m(); Seg s = cfg.seg1;
        switch (s) {
            case PROVIDED: return Arrays.copyOf(e.ends, m);
            case FIXED: { boolean[] b = new boolean[m]; for (int i = 0; i < m; i++) b[i] = (i + 1) % cfg.fixedW == 0; return b; }
            case LEARNED: return null;
            case ENTROPY: { double[] h = new double[m]; for (int i = 0; i < m; i++) h[i] = entropyRow(l0, e.from + i); return surprisalEnds(h, cfg.surprZ); } // STRICT : la frontière après i n'utilise que les jetons ≤ i (entropie prédictive en i ; audit Codex D2)
            default: { double[] all = surprisal(l0, e.tok); double[] sn = new double[m]; for (int i = 0; i < m; i++) sn[i] = all[e.from + i]; // surprise du jeton qui suit le jeton de contenu i
                if (s == Seg.SURPRISAL) return surprisalEnds(sn, cfg.surprZ);
                double[] p = policyProbs(sn); if (probsOut != null) System.arraycopy(p, 0, probsOut, 0, m); boolean[] b = new boolean[m]; for (int i = 0; i < m; i++) b[i] = sample ? rnd.nextDouble() < p[i] : p[i] > 0.5; return b; } } }
    /** entropie de la distribution prédite du jeton suivant à la ligne t (ne dépend que des jetons ≤ t). */
    static double entropyRow(Mat logits, int t) { double mx = -1e18; for (int v = 0; v < logits.c; v++) mx = Math.max(mx, logits.get(t, v)); double z = 0; for (int v = 0; v < logits.c; v++) z += Math.exp(logits.get(t, v) - mx); double h = 0; for (int v = 0; v < logits.c; v++) { double p = Math.exp(logits.get(t, v) - mx) / z; if (p > 0) h -= p * Math.log(p); } return h; }
    double[] policyProbs(double[] sNext) { Mat lg = lv[0].policy.forward(Ops.constant(policyFeatures(sNext))); double[] p = new double[sNext.length]; for (int i = 0; i < p.length; i++) p[i] = 1 / (1 + Math.exp(-lg.get(i, 0))); return p; }

    /** masque des unités locales : un jeton de contenu ne voit que les jetons de son propre segment (≤ lui) ; les autres jetons gardent le masque causal.
     *  Supprime le relais du contexte inter-unités par le niveau 0 : la combinatoire entre unités doit alors passer par le niveau conceptuel. */
    static double[][] localMask(int n, int from, boolean[] ends) { double[][] mk = causal(n); int start = 0; for (int i = 0; i < ends.length; i++) { int t = from + i; for (int j = 0; j < from + start; j++) mk[t][j] = -1e9; if (ends[i]) start = i + 1; } return mk; }

    /** témoin plat à information appariée : indice de frontière (1 = dernier jeton d'une unité fournie) pour chaque jeton. */
    static int[] bndIdx(In e) { int[] b = new int[e.n()]; for (int i = 0; i < e.m(); i++) if (e.ends[i]) b[e.from + i] = 1; return b; }
    /** lignes (dans la séquence complète) des fins d'unités fournies. */
    static int[] unitEndRows(In e) { List<Integer> l = new ArrayList<>(); for (int i = 0; i < e.m(); i++) if (e.ends[i] || i == e.m() - 1) l.add(e.from + i); return l.stream().mapToInt(i -> i).toArray(); }
    /** FLATCTL bras B (T0M) : unités du plat = lnzF(projF(moyenne des états U du segment)) — même construction que E du niveau 1 (MEAN, proj, LayerNorm), sur les états contextualisés du plat. */
    Mat flatUnits(Mat U, In e) { int m = e.m(); Mat Uc = Ops.sliceRows(U, e.from, e.from + m); boolean[] en = Arrays.copyOf(e.ends, m); en[m - 1] = true; int[] slot = new int[m]; int s = 0; for (int t = 0; t < m; t++) { slot[t] = s; if (en[t]) s++; } int J = s;
        double[][] H = new double[m][J], N = new double[m][J]; int[] cnt = new int[J]; for (int t = 0; t < m; t++) cnt[slot[t]]++; for (int t = 0; t < m; t++) { H[t][slot[t]] = 1; N[t][slot[t]] = 1.0 / cnt[slot[t]]; }
        Mat Z = Ops.matmul(Ops.transpose(Ops.mul(Ops.constant(H), Ops.constant(N))), Uc); return lnzF.forward(projF.forward(Z)); }
    /** cible du témoin plat : moyenne normalisée des états de jetons de chaque unité, calculés par le modèle EMA avec le masque local (même nature que la cible E du niveau 1 en +local). */
    Mat flatTargets(In e) { Hcmt src = ema != null ? ema : this; int n = e.n(); Mat x = src.tok.lookup(e.tok); if (src.bndEmb != null) x = Ops.add(x, src.bndEmb.lookup(bndIdx(e))); Mat Ul = src.s0.fwd(x, e.offset, localMask(n, e.from, e.ends));
        int[] ue = unitEndRows(e); List<Mat> rows = new ArrayList<>(); int st = e.from; for (int t : ue) { Mat sum = null; for (int u = st; u <= t; u++) sum = sum == null ? Ops.sliceRows(Ul, u, u + 1) : Ops.add(sum, Ops.sliceRows(Ul, u, u + 1)); rows.add(Ops.scale(sum, 1.0 / (t - st + 1))); st = t + 1; } return Ops.concatRows(rows).detach(); }
    Mat infoNceRows(Mat pred, Mat target) { int J = target.r; Mat q = lnc(pred); Mat tn = lnc(target); List<Mat> cand = new ArrayList<>(); cand.add(tn); if (!bank.isEmpty()) { double[][] b = new double[bank.size()][]; int i = 0; for (double[] v : bank) b[i++] = v; cand.add(Ops.constant(b)); }
        Mat cm = Ops.concatRows(cand); Mat logits = Ops.scale(Ops.matmul(q, Ops.transpose(cm)), 1.0 / (D * TAU)); int[] tg = new int[J - 1]; for (int j = 0; j < J - 1; j++) tg[j] = j + 1;
        Mat l = Ops.crossEntropyRows(logits, tg); for (int j = 0; j < J; j++) { bank.addLast(tn.copyOfRow(j)); if (bank.size() > BANK) bank.removeFirst(); } return l; }

    // ================================================================ passe avant
    static final class R { Mat U, Uq, l0, c0, ans, fq; List<Level.Out> outs = new ArrayList<>(); boolean[] ends1; double[] pol; }
    R fwd(In e, Random rnd, Interv iv) { return fwd(e, rnd, iv, false); }
    /** ROUTE-01 : portes oracle (diagnostiques, privilégiées : type d'épisode) tirées des neutralisations R1 (PREPARATION_V21_ROUTE01.md §2) :
     *  COMP → TREE seul ; ASSOC et CTX → module associatif seul ; ASSOC_COMP → les deux. Le résidu contextuel lv1.st reste toujours actif (représentation commune). */
    static final double[][] ORACLE = { { 1, 0 }, { 0, 1 }, { 0, 1 }, { 1, 1 } }; // { gateT, gateA } dans l'ordre de HcmtWorld.KINDS
    Interv route(In e, Interv iv) { if (cfg.route == 0) return iv; int k = iv != null && iv.routeAs >= 0 ? iv.routeAs : e.kind; if (k < 0) return iv; Interv g = iv == null ? new Interv() : iv; if (iv == null) g.routeOnly = true; g.routeSet = true;
        if (k >= ORACLE.length) { g.gateT = 1; g.gateA = 1; g.gateGradOnly = false; return g; } g.gateT = ORACLE[k][0]; g.gateA = ORACLE[k][1]; g.gateGradOnly = cfg.route == 2; return g; }
    R fwd(In e, Random rnd, Interv iv, boolean samplePolicy) { iv = route(e, iv);
        int n = e.n(); R r = new R(); Mat x = tok.lookup(e.tok); if (bndEmb != null) x = Ops.add(x, bndEmb.lookup(bndIdx(e))); Mat U = s0.fwd(x, e.offset); r.U = U;
        if (cfg.flat) { r.Uq = U; r.l0 = head0.forward(Ops.sliceRows(U, 0, n - 1)); r.c0 = cons0.forward(U); r.ends1 = Arrays.copyOf(e.ends, e.m());
            if (treeF != null && (iv == null || !iv.noTree)) { int[] ue = unitEndRows(e); List<Mat> xs = new ArrayList<>(); if (projF != null) { Mat Ef = flatUnits(U, e); for (int j = 0; j < Ef.r; j++) xs.add(lnc(Ops.sliceRows(Ef, j, j + 1))); } else for (int t : ue) xs.add(lnc(Ops.sliceRows(U, t, t + 1))); r.ans = ansHead.forward(Ops.add(treeF.tree(xs, 0, xs.size(), rnd), Ops.sliceRows(U, n - 1, n))); }
            else r.ans = ansHead.forward(Ops.sliceRows(U, n - 1, n));
            if (predF != null) { int[] ue = unitEndRows(e); if (ue.length >= 2) r.fq = predF.forward(Ops.gatherRows(U, Arrays.copyOf(ue, ue.length - 1))); } return r; }
        int cx = iv != null && iv.ctxOverride >= -1 ? iv.ctxOverride : e.ctx; Mat ctx = cx >= 0 ? ctxEmb.lookup(cx) : null;
        Mat l0pre = head0.forward(Ops.sliceRows(U, 0, n - 1));
        boolean[] f1; if (iv != null && iv.forceEnds1 != null) f1 = iv.forceEnds1; else { r.pol = new double[e.m()]; f1 = ends1(e, l0pre, rnd, samplePolicy, r.pol); }
        Mat content = Ops.sliceRows(cfg.localUnits && f1 != null ? s0.fwd(x, e.offset, localMask(n, e.from, f1)) : U, e.from, n - 1);
        Level.Out o1 = legacy != null ? fromLegacy(content, f1, iv, rnd) : lv[0].fwd(content, f1, cfg.pool, 1, ctx, 0, iv, 0, rnd); r.ends1 = o1.ends;
        Mat Uq = U;
        if (cfg.td && (iv == null || !iv.noTd)) { Mat td = topDown(U, o1, e.from); Uq = Ops.add(U, td);
            if (cfg.tdSeg && cfg.seg1 == Seg.LEARNED && (iv == null || iv.forceEnds1 == null)) { o1 = lv[0].fwd(Ops.sliceRows(Uq, e.from, n - 1), null, cfg.pool, 1, ctx, 0, iv, 0, rnd); r.ends1 = o1.ends; Uq = Ops.add(U, topDown(U, o1, e.from)); } }
        r.outs.add(o1); Level.Out top = o1;
        for (int h = 1; h < cfg.levels; h++) { Mat Ci = top.C; boolean[] fh = null; int J = top.J;
            if (cfg.segUp == Seg.FIXED) { fh = new boolean[J]; for (int j = 0; j < J; j++) fh[j] = (j + 1) % cfg.fixedW == 0; }
            else if (cfg.segUp == Seg.POLICY || cfg.segUp == Seg.ENTROPY) throw new UnsupportedOperationException("segUp=" + cfg.segUp + " non implémenté aux niveaux ≥ 2 (audit Codex D4)");
            else if (cfg.segUp == Seg.PROVIDED && h == 1 && e.ends2 != null && e.ends2.length == J) fh = e.ends2.clone();
            else if (cfg.segUp == Seg.PROVIDED) upFallback++; // repli silencieux historique sur LEARNED, désormais compté (audit Codex D4) ; comportement inchangé pour la reproductibilité
            else if (cfg.segUp == Seg.SURPRISAL) { double[] cs = conceptSurprisal(top); double[] sn = new double[J]; for (int j = 0; j < J; j++) sn[j] = j + 1 < J ? cs[j + 1] : 0; fh = surprisalEnds(sn, cfg.surprZ); }
            Level.Out oh = lv[h].fwd(Ci, fh, cfg.pool, h + 1, ctx, 0, iv, h, rnd); r.outs.add(oh); top = oh; }
        r.Uq = Uq; r.l0 = head0.forward(Ops.sliceRows(Uq, 0, n - 1)); r.c0 = cons0.forward(Uq);
        Mat hTop;
        if (cfg.treeAns && (iv == null || !iv.noTree)) { Level L = lv[cfg.levels - 1]; List<Mat> xs = new ArrayList<>();
            if (cfg.treeIn.equals("E")) for (int j = 0; j < top.J; j++) xs.add(lnc(Ops.sliceRows(top.Ev, j, j + 1))); // chemin d'origine (identique bit à bit)
            else { top.T = L.treeInput(top, cfg.treeIn); for (int j = 0; j < top.J; j++) xs.add(Ops.sliceRows(top.T, j, j + 1)); }
            if (iv != null && iv.ovTIdx >= 0 && iv.ovTIdx < xs.size()) xs.set(iv.ovTIdx, iv.ovTRow);
            hTop = L.tree.tree(xs, 0, xs.size(), rnd); if (iv != null && iv.gateT != 1) hTop = iv.gateGradOnly ? hTop.detach() : Ops.scale(hTop, iv.gateT); hTop = Ops.add(hTop, Ops.sliceRows(top.C, top.J - 1, top.J)); }
        else hTop = Ops.sliceRows(top.C, top.J - 1, top.J);
        r.ans = ansHead.forward(hTop); return r; }

    /** Option legacyHLevel : le niveau 1 est l'{@link AbsNet.HLevel} d'origine (regroupement MEAN, frontières EXACT ou LEARNED, position de segment ABSOLUE apprise),
     *  réutilisé tel quel ; les têtes de conséquence et la suite de l'architecture sont celles de HCMT. Sert de référence de compatibilité avec ABS-01. */
    Level.Out fromLegacy(Mat content, boolean[] f1, Interv iv, Random rnd) { int m = content.r; AbsNet.Group g = f1 == null ? AbsNet.Group.LEARNED : AbsNet.Group.EXACT; boolean[] ex = f1 == null ? null : Arrays.copyOf(f1, m);
        int ovIdx = iv != null && iv.ovLevel == 0 ? iv.ovIdx : -1; Mat ovRow = iv != null && iv.ovLevel == 0 ? iv.ovRow : null; AbsNet.HLevel.Out h = legacy.fwd(content, g, ex, cfg.fixedW, 0, rnd, ovIdx, ovRow);
        Level.Out o = new Level.Out(); o.E = h.E; o.Ev = h.E; o.C = h.C; o.Pred = h.Pred; o.P = h.P; o.ends = h.ends; o.slot = h.slot; o.J = h.J; return o; }

    /** attention croisée descendante : le jeton t (contenu, segment j) ne voit que [tdStart ; Pred_0 … Pred_{j−1}] (prédictions faites à la fin de segments ACHEVÉS) ;
     *  les jetons hors contenu ne voient que tdStart. Positions sur l'axe des segments (pas d'information future). */
    Mat topDown(Mat U, Level.Out o1, int from) { int n = U.r, J = o1.J; List<Mat> rows = new ArrayList<>(); rows.add(tdStart); for (int j = 0; j + 1 < J; j++) rows.add(Ops.sliceRows(o1.Pred, j, j + 1)); Mat K = Ops.concatRows(rows); int nk = K.r;
        double[][] mask = new double[n][nk]; for (int t = 0; t < n; t++) { int allow = 0; int i = t - from; if (i >= 0 && i < o1.slot.length) allow = o1.slot[i]; for (int k = allow + 1; k < nk; k++) mask[t][k] = -1e9; }
        return tdOut.forward(tdAt.forward(U, K, null, null, null, null, mask).out); }

    // ================================================================ pertes (chaque composante désactivable)
    static final String[] COMP = { "tok", "cons0", "concept", "consL", "ans", "comp", "var", "stab" };
    Mat loss(In e, Random rnd, double[] comp) { return loss(e, rnd, comp, null); }
    Mat loss(In e, Random rnd, double[] comp, boolean[] only) {
        R r = fwd(e, rnd, null); int n = e.n(); Mat tot = null;
        int[] nx = new int[n - 1]; for (int t = 0; t < n - 1; t++) nx[t] = e.tok[t + 1];
        tot = acc(tot, Ops.crossEntropyRows(r.l0, nx), cfg.wTok, 0, comp, only);
        if (cfg.wCons0 > 0 && e.state != null) { List<Integer> ix = new ArrayList<>(); List<Integer> tg = new ArrayList<>(); for (int t = 0; t < n; t++) if (e.state[t] >= 0) { ix.add(t); tg.add(e.state[t]); } if (!ix.isEmpty()) tot = acc(tot, Ops.crossEntropyRows(Ops.gatherRows(r.c0, ix.stream().mapToInt(i -> i).toArray()), tg.stream().mapToInt(i -> i).toArray()), cfg.wCons0, 1, comp, only); }
        if (cfg.flat && r.fq != null && cfg.wConcept > 0 && want(2, only)) tot = acc(tot, infoNceRows(r.fq, flatTargets(e)), cfg.wConcept, 2, comp, only);
        if (!cfg.flat) {
            for (int h = 0; h < r.outs.size(); h++) { Level.Out o = r.outs.get(h); if (cfg.wConcept > 0 && o.J >= 2 && want(2, only)) tot = acc(tot, infoNce(o, target(e, r, h)), cfg.wConcept, 2, comp, only); }
            Level.Out o1 = r.outs.get(0);
            if (cfg.wConsL > 0 && e.state != null) { int J = o1.J; int[] last = new int[J]; for (int i = 0; i < o1.slot.length; i++) last[o1.slot[i]] = i; List<Integer> ix = new ArrayList<>(), tg = new ArrayList<>(); for (int j = 0; j < J; j++) { int st = e.state[e.from + last[j]]; if (st >= 0) { ix.add(j); tg.add(st); } }
                if (!ix.isEmpty()) tot = acc(tot, Ops.crossEntropyRows(Ops.gatherRows(lv[0].cons.forward(o1.C), ix.stream().mapToInt(i -> i).toArray()), tg.stream().mapToInt(i -> i).toArray()), cfg.wConsL, 3, comp, only); }
            if (cfg.wComp > 0 && o1.P != null) { Mat mp = Ops.meanAll(o1.P); Mat d = Ops.sub(mp, Ops.constant(new double[][] { { cfg.targetRate } })); tot = acc(tot, Ops.mul(d, d), cfg.wComp, 5, comp, only); }
            if (cfg.wVar > 0) for (Level.Out o : r.outs) if (o.J >= 2) tot = acc(tot, varianceHinge(o.E), cfg.wVar, 6, comp, only);
            if (cfg.wStab > 0 && want(7, only) && r.outs.get(r.outs.size() - 1).S != null) { Mat sl = stability(e, r.outs.get(r.outs.size() - 1)); if (sl != null) tot = acc(tot, sl, cfg.wStab, 7, comp, only); }
        }
        tot = acc(tot, Ops.crossEntropy(r.ans, e.answer), cfg.wAns, 4, comp, only);
        return tot; }
    /** audit Codex D1 : une composante exclue n'est pas calculée (InfoNCE et stabilité modifient un état auxiliaire). */
    static boolean want(int k, boolean[] only) { return only == null || only[k]; }
    /** état auxiliaire (banque InfoNCE, mémoire de stabilité) : capture et restauration exactes pour les diagnostics (audit Codex D1). */
    Object[] auxState() { ArrayDeque<double[]> b = new ArrayDeque<>(); for (double[] v : bank) b.addLast(v.clone()); Map<String, double[]> sm = new HashMap<>(); for (Map.Entry<String, double[]> en : stabMem.entrySet()) sm.put(en.getKey(), en.getValue().clone()); return new Object[] { b, sm }; }
    @SuppressWarnings("unchecked") void restoreAux(Object[] st) { bank.clear(); for (double[] v : (ArrayDeque<double[]>) st[0]) bank.addLast(v.clone()); stabMem.clear(); for (Map.Entry<String, double[]> en : ((Map<String, double[]>) st[1]).entrySet()) stabMem.put(en.getKey(), en.getValue().clone()); }
    List<double[]> gradState() { List<double[]> g = new ArrayList<>(); for (Param p : ps.all()) g.add(p.g.clone()); return g; }
    void restoreGrad(List<double[]> g) { List<Param> a = ps.all(); for (int i = 0; i < a.size(); i++) System.arraycopy(g.get(i), 0, a.get(i).g, 0, a.get(i).g.length); }
    static Mat acc(Mat tot, Mat l, double w, int k, double[] comp, boolean[] only) { if (w <= 0 || (only != null && !only[k])) return tot; if (comp != null) comp[k] += l.scalar(); Mat s = Ops.scale(l, w); return tot == null ? s : Ops.add(tot, s); }
    /** anti-effondrement : Σ_d relu(1 − var_d(E)) / D (variance par dimension sur les concepts de l'épisode). */
    static Mat varianceHinge(Mat E) { int J = E.r; Mat mu = Ops.matmul(ones(J, 1), Ops.scale(Ops.matmul(ones(1, J), E), 1.0 / J)); Mat c = Ops.sub(E, mu); Mat var = Ops.scale(Ops.matmul(ones(1, J), Ops.mul(c, c)), 1.0 / J); return Ops.scale(Ops.sumAll(Ops.relu(Ops.sub(ones(1, D), var))), 1.0 / D); }
    Mat target(In e, R r, int h) { Level.Out o = r.outs.get(h); if (!cfg.emaTarget || ema == null || h > 0) return o.E.detach(); Interv iv = new Interv(); iv.forceEnds1 = r.ends1; R t = ema.fwd(e, null, iv); return t.outs.get(0).E.detach(); }
    Mat infoNce(Level.Out o, Mat target) { int J = o.J; Mat q = lnc(Ops.sliceRows(o.Pred, 0, J - 1)); Mat tn = lnc(target); List<Mat> cand = new ArrayList<>(); cand.add(tn); if (!bank.isEmpty()) { double[][] b = new double[bank.size()][]; int i = 0; for (double[] v : bank) b[i++] = v; cand.add(Ops.constant(b)); }
        Mat cm = Ops.concatRows(cand); Mat logits = Ops.scale(Ops.matmul(q, Ops.transpose(cm)), 1.0 / (D * TAU)); int[] tg = new int[J - 1]; for (int j = 0; j < J - 1; j++) tg[j] = j + 1;
        Mat l = Ops.crossEntropyRows(logits, tg); for (int j = 0; j < J; j++) { bank.addLast(tn.copyOfRow(j)); if (bank.size() > BANK) bank.removeFirst(); } return l; }
    void initEma() { ema = new Hcmt(cfg, seed); copyParams(this, ema); }
    void emaStep() { if (ema == null) return; List<Param> a = ps.all(), b = ema.ps.all(); for (int i = 0; i < a.size(); i++) { double[] x = a.get(i).v, y = b.get(i).v; for (int k = 0; k < x.length; k++) y[k] = cfg.emaMom * y[k] + (1 - cfg.emaMom) * x[k]; } }
    static void copyParams(Hcmt a, Hcmt b) { List<Param> x = a.ps.all(), y = b.ps.all(); for (int i = 0; i < x.size(); i++) System.arraycopy(x.get(i).v, 0, y.get(i).v, 0, x.get(i).v.length); }

    // ================================================================ entraînement, N3 (REINFORCE), diagnostics
    void step(List<In> batch, Random rnd, double lr, double[] comp) { ps.zeroGrad(); for (In e : batch) { Tape.reset(); Mat l = loss(e, rnd, comp); if (l != null) Tape.backward(l); } ps.scaleGrad(1.0 / batch.size());
        List<Param> prot = protectedParams(); List<double[][]> sv = new ArrayList<>(); for (Param p : prot) { Arrays.fill(p.g, 0); sv.add(AdamState.save(p)); } // audit Codex R2 : gel exact (valeurs, m1, m2), gradients gelés hors clipping
        List<Param> la = new ArrayList<>(localAge.keySet()); List<double[]> lv0 = new ArrayList<>(); for (Param p : la) lv0.add(p.v.clone());
        ps.clipGlobalNorm(1.0); ps.adamStep(lr); for (int i = 0; i < prot.size(); i++) AdamState.restore(prot.get(i), sv.get(i));
        for (int i = 0; i < la.size(); i++) { Param p = la.get(i); if (frozen.contains(p)) continue; int age = localAge.get(p) + 1; double c1 = 1 - Math.pow(0.9, age), c2 = 1 - Math.pow(0.999, age); double[] v0 = lv0.get(i); // J5 : horloge d'Adam LOCALE (correction de biais depuis le dégel)
            for (int k = 0; k < p.v.length; k++) p.v[k] = v0[k] - lr * (AdamState.m1(p, k) / c1) / (Math.sqrt(AdamState.m2(p, k) / c2) + 1e-8); if (age >= 20000) localAge.remove(p); else localAge.put(p, age); }
        emaStep(); }
    /** paramètres protégés d'un pas d'Adam : gelés ; et, si cfg.isolatePolicy, la politique N3 (mise à jour seulement par policyStep). */
    List<Param> protectedParams() { List<Param> l = new ArrayList<>(frozen); if (cfg.isolatePolicy && lv.length > 0) for (Param p : ps.all()) if (p.name.startsWith(lv[0].name + ".policy") && !l.contains(p)) l.add(p); return l; }
    /** Exécuteur fonctionnel (environnement) : conséquence de l'application de la séquence tok[a, b) à l'état s. Fournit la récompense de N3 (cohérence d'exécution), jamais les frontières. */
    interface Executor { int exec(int s, int[] tok, int a, int b); }
    /** récompense de découpage : part des jetons de contenu couverts par des segments (2–8) dont l'application isolée après le préfixe = la conséquence en contexte. */
    static double cutReward(In e, boolean[] ends, Executor ex, Random r) { int m = e.m(), st = 0, cov = 0, x0 = r.nextInt(NS); for (int i = 0; i < m; i++) { if (!ends[i] && i < m - 1) continue; int en = i + 1, len = en - st;
            if (len >= 2 && len <= 8) { int pre = ex.exec(x0, e.tok, e.from, e.from + st); if (ex.exec(pre, e.tok, e.from + st, e.from + en) == ex.exec(x0, e.tok, e.from, e.from + en)) cov += len; } st = en; } return cov / (double) m; }
    double policyBase = 0.3;
    /** une mise à jour REINFORCE de la politique N3 (paramètres lv1.policy seulement) ; renvoie la récompense moyenne. */
    double policyStep(List<In> batch, Executor ex, Random rnd, double lr) { List<Param> pol = new ArrayList<>(); for (Param p : ps.all()) if (p.name.startsWith(lv[0].name + ".policy")) pol.add(p); ps.zeroGrad(); double meanR = 0;
        for (In e : batch) { Tape.reset(); Mat l0 = head0.forward(Ops.sliceRows(s0.fwd(tok.lookup(e.tok), e.offset), 0, e.n() - 1)); double[] all = surprisal(l0, e.tok); int m = e.m(); double[] sn = new double[m]; for (int i = 0; i < m; i++) sn[i] = all[e.from + i];
            Tape.reset(); Mat lg = lv[0].policy.forward(Ops.constant(policyFeatures(sn))); boolean[] cut = new boolean[m]; double[] gl = new double[m]; for (int i = 0; i < m; i++) { double p = 1 / (1 + Math.exp(-lg.get(i, 0))); cut[i] = rnd.nextDouble() < p; gl[i] = (cut[i] ? 1 : 0) - p; }
            double R = cutReward(e, cut, ex, rnd); meanR += R / batch.size(); double adv = R - policyBase; double[][] w = new double[m][1]; for (int i = 0; i < m; i++) w[i][0] = -adv * gl[i]; Tape.backward(Ops.sumAll(Ops.mul(lg, Ops.constant(w)))); }
        policyBase = 0.9 * policyBase + 0.1 * meanR; double gn = 0; for (Param p : pol) for (double g : p.g) gn += g * g; for (Param p : pol) for (int i = 0; i < p.g.length; i++) p.g[i] /= batch.size();
        for (Param p : ps.all()) if (!pol.contains(p)) Arrays.fill(p.g, 0);
        // deuxième audit Codex F3 (2026-12-08) : une politique GELÉE ne doit pas bouger dans policyStep. Paramètres gelés (y compris ceux de la politique) sauvegardés/restaurés
        // (valeurs, m1, m2) autour du pas ; sans paramètre gelé, comportement bit à bit identique à l'historique. L'horloge globale d'Adam avance toujours (audit F2).
        List<Param> fz = new ArrayList<>(frozen); List<double[][]> fzs = new ArrayList<>(); for (Param p : fz) { Arrays.fill(p.g, 0); fzs.add(AdamState.save(p)); }
        try {
        if (!cfg.isolatePolicy) { ps.adamStep(lr); return meanR; } // comportement historique (Adam global : les autres paramètres bougent par leurs moments ; audit Codex R2)
        List<Param> oth = new ArrayList<>(); List<double[][]> sv = new ArrayList<>(); for (Param p : ps.all()) if (!pol.contains(p)) { oth.add(p); sv.add(AdamState.save(p)); } ps.adamStep(lr); for (int i = 0; i < oth.size(); i++) AdamState.restore(oth.get(i), sv.get(i)); return meanR;
        } finally { for (int i = 0; i < fz.size(); i++) AdamState.restore(fz.get(i), fzs.get(i)); } }
    /** normes de gradient par composante de perte et par groupe de paramètres (préfixe). */
    Map<String, Double> gradNorms(In e, int k, String... prefixes) { Object[] aux = auxState(); List<double[]> g0 = gradState(); try { ps.zeroGrad(); Tape.reset(); boolean[] only = new boolean[COMP.length]; only[k] = true; Mat l = loss(e, new Random(1), null, only); Map<String, Double> m = new LinkedHashMap<>(); if (l == null) return m; Tape.backward(l);
        for (String pr : prefixes) { double s = 0; for (Param p : ps.all()) if (p.name.startsWith(pr)) for (double g : p.g) s += g * g; m.put(pr, Math.sqrt(s)); } return m; } finally { restoreAux(aux); restoreGrad(g0); Tape.reset(); } }
    /** L3 : objectif de stabilité du noyau S — S d'une unité doit être proche de la moyenne mobile (détachée) des S passés de la MÊME forme (suite de jetons observable). */
    final Map<String, double[]> stabMem = new HashMap<>();
    Mat stability(In e, Level.Out o) { if (o.slot.length != e.m() || r_levels() > 1) return null; List<Integer> ix = new ArrayList<>(); List<double[]> tg = new ArrayList<>(); List<String> keys = new ArrayList<>(); int st = 0, j = 0;
        for (int t = 0; t < o.ends.length; t++) if (o.ends[t]) { StringBuilder k = new StringBuilder(); for (int i = e.from + st; i <= e.from + t; i++) k.append(e.tok[i]).append(','); String key = k.toString(); double[] mem = stabMem.get(key); if (mem != null) { ix.add(j); tg.add(mem.clone()); } keys.add(key); st = t + 1; j++; }
        for (int u = 0; u < keys.size() && u < o.S.r; u++) { double[] v = o.S.copyOfRow(u); double[] mem = stabMem.get(keys.get(u)); if (mem == null) stabMem.put(keys.get(u), v); else for (int d = 0; d < D; d++) mem[d] = 0.9 * mem[d] + 0.1 * v[d]; }
        if (ix.isEmpty()) return null; Mat sel = Ops.gatherRows(o.S, ix.stream().mapToInt(i -> i).toArray()); Mat d = Ops.sub(sel, Ops.constant(tg.toArray(new double[0][]))); return Ops.scale(Ops.sumAll(Ops.mul(d, d)), 1.0 / (ix.size() * D)); }
    int r_levels() { return cfg.levels; }
    /** gel de groupes de paramètres (préfixes) : valeurs restaurées après chaque pas d'Adam (gel exact). */
    final List<Param> frozen = new ArrayList<>(); List<double[]> frozenVal = new ArrayList<>();
    void freeze(String... prefixes) { frozen.clear(); frozenVal.clear(); int t = HcmtCheckpoint.clock(ps); for (Param p : ps.all()) for (String pr : prefixes) if (!pr.isEmpty() && p.name.startsWith(pr)) { frozen.add(p); frozenVal.add(p.v.clone()); ageAtFreeze.put(p, localAge.getOrDefault(p, t)); break; } }
    /** contrat de reprise au dégel (deuxième audit Codex F2 ; directive §8) : GLOBAL = historique (moments conservés, correction de biais à l'horloge globale) ;
     *  RESTART = localAdamClock (moments remis à zéro, âge local 0) ; SUSPEND = suspension complète (moments conservés ET âge repris à sa valeur au gel, comme
     *  IsolatedAdam.COMPLETE de Codex, sans changer d'optimiseur). Par défaut GLOBAL ; RESTART si localAdamClock. */
    boolean suspendAdam = false; final Map<Param, Integer> ageAtFreeze = new LinkedHashMap<>();
    void unfreeze(String prefix) { for (int i = frozen.size() - 1; i >= 0; i--) if (frozen.get(i).name.startsWith(prefix)) { Param p = frozen.get(i); if (suspendAdam) { if (localAdamClock) throw new IllegalStateException("contrats RESTART et SUSPEND exclusifs"); localAge.put(p, ageAtFreeze.getOrDefault(p, 0)); }
            else if (localAdamClock) { AdamState.restore(p, new double[][] { p.v.clone(), new double[p.v.length], new double[p.v.length] }); localAge.put(p, 0); } ageAtFreeze.remove(p); frozen.remove(i); frozenVal.remove(i); } }
    /** J4/J5 (directive 2026-12-08, §4) : l'horloge de correction de biais d'Adam est GLOBALE (ParamStore, classe Codex non modifiée) ; un paramètre dégelé après t pas
     *  recevrait des pas jusqu'à ≈ 6,9 × lr pendant des centaines de pas (moments nuls, c1 ≈ c2 ≈ 1). Si localAdamClock : au dégel, moments remis à zéro et correction
     *  de biais recalculée avec l'âge LOCAL du paramètre (= Adam standard redémarré pour ce groupe). Désactivé par défaut (comportement historique identique bit à bit). */
    boolean localAdamClock = false; final Map<Param, Integer> localAge = new LinkedHashMap<>();
    /** (historique) restauration des valeurs gelées seulement ; step() protège désormais aussi les moments. */
    void restoreFrozen() { for (int i = 0; i < frozen.size(); i++) System.arraycopy(frozenVal.get(i), 0, frozen.get(i).v, 0, frozenVal.get(i).length); }
    void saveParams(String path) throws java.io.IOException { try (java.io.DataOutputStream o = new java.io.DataOutputStream(new java.io.BufferedOutputStream(new java.io.FileOutputStream(path)))) { o.writeInt(ps.all().size()); for (Param p : ps.all()) { o.writeUTF(p.name); o.writeInt(p.v.length); for (double v : p.v) o.writeDouble(v); } } }
    /** charge les paramètres dont le nom commence par l'un des préfixes (tous si vide) ; renvoie le nombre de valeurs chargées ; noms et tailles doivent correspondre. */
    long loadParams(String path, String... prefixes) throws java.io.IOException { Map<String, Param> by = new HashMap<>(); for (Param p : ps.all()) by.put(p.name, p); long n = 0;
        try (java.io.DataInputStream in = new java.io.DataInputStream(new java.io.BufferedInputStream(new java.io.FileInputStream(path)))) { int k = in.readInt(); for (int i = 0; i < k; i++) { String nm = in.readUTF(); int len = in.readInt(); double[] v = new double[len]; for (int j = 0; j < len; j++) v[j] = in.readDouble();
            boolean want = prefixes.length == 0; for (String pr : prefixes) if (nm.startsWith(pr)) want = true; Param p = by.get(nm); if (!want || p == null) continue; if (p.v.length != len) throw new IllegalStateException("taille incompatible " + nm); System.arraycopy(v, 0, p.v, 0, len); n += len; } }
        if (ema != null) copyParams(this, ema); return n; }
    /** gradient moyen (perte totale) sur une liste d'épisodes, pour les paramètres d'un préfixe (tous si vide) — audit des conflits entre objectifs. */
    double[] gradVec(List<In> eps, String prefix) { Object[] aux = auxState(); List<double[]> g0 = gradState(); try { ps.zeroGrad(); for (In e : eps) { Tape.reset(); Mat l = loss(e, new Random(1), null); if (l != null) Tape.backward(l); } int n = 0; for (Param p : ps.all()) if (p.name.startsWith(prefix)) n += p.g.length; double[] g = new double[n]; int i = 0;
        for (Param p : ps.all()) if (p.name.startsWith(prefix)) for (double v : p.g) g[i++] = v / eps.size(); return g; } finally { restoreAux(aux); restoreGrad(g0); Tape.reset(); } }
    int params() { return (int) ps.count(); }
    int predictAns(In e, Interv iv) { Tape.reset(); R r = fwd(e, null, iv); int b = 0; for (int j = 1; j < cfg.nAns; j++) if (r.ans.get(0, j) > r.ans.get(0, b)) b = j; return b; }
    /** indicateurs d'effondrement : écart-type moyen par dimension et cosinus moyen entre concepts (sur une liste de vecteurs). */
    static double[] collapseStats(List<double[]> vs) { int n = vs.size(); double sd = 0; for (int d = 0; d < D; d++) { double mu = 0; for (double[] v : vs) mu += v[d] / n; double s = 0; for (double[] v : vs) s += (v[d] - mu) * (v[d] - mu) / n; sd += Math.sqrt(s) / D; }
        double cs = 0; int c = 0; for (int i = 0; i < n; i++) for (int j = i + 1; j < n && c < 5000; j++) { double ab = 0, aa = 0, bb = 0; for (int d = 0; d < D; d++) { ab += vs.get(i)[d] * vs.get(j)[d]; aa += vs.get(i)[d] * vs.get(i)[d]; bb += vs.get(j)[d] * vs.get(j)[d]; } cs += ab / Math.sqrt(aa * bb + 1e-12); c++; } return new double[] { sd, c == 0 ? 0 : cs / c }; }
    /** contournement : part des épisodes dont la réponse est INCHANGÉE quand tous les niveaux conceptuels sont neutralisés (1,0 = le niveau conceptuel n'est pas utilisé). */
    double bypassIndex(List<In> eps) { int same = 0; for (In e : eps) { Interv iv = new Interv(); iv.neutral = new boolean[cfg.levels]; Arrays.fill(iv.neutral, true); if (predictAns(e, iv) == predictAns(e, null)) same++; } return same / (double) eps.size(); }

    // ================================================================ validation fonctionnelle, bibliothèque d'unités, déclenchement de la réorganisation
    /** validité fonctionnelle de chaque segment : application isolée après le préfixe = conséquence en contexte, pour plusieurs états de départ. */
    static boolean[] validateSegments(In e, boolean[] ends, Executor ex) { int m = e.m(); List<Boolean> v = new ArrayList<>(); int st = 0; for (int i = 0; i < m; i++) { if (!ends[i] && i < m - 1) continue; int en = i + 1; boolean ok = true; for (int x0 = 0; x0 < NS; x0++) { int pre = ex.exec(x0, e.tok, e.from, e.from + st); if (ex.exec(pre, e.tok, e.from + st, e.from + en) != ex.exec(x0, e.tok, e.from, e.from + en)) ok = false; } v.add(ok); st = en; }
        boolean[] b = new boolean[v.size()]; for (int j = 0; j < b.length; j++) b[j] = v.get(j); return b; }
    /** Bibliothèque d'unités : identité = suite de jetons ; validée si vue ≥ minSeen fois avec un taux de validité ≥ minRate. Les unités validées sont les entrées prévues du niveau suivant. */
    static final class UnitLib { final Map<String, int[]> stats = new HashMap<>(); int minSeen = 3; double minRate = 0.9;
        void observe(int[] tok, int a, int b, boolean valid) { int[] s = stats.computeIfAbsent(Arrays.toString(Arrays.copyOfRange(tok, a, b)), k -> new int[2]); s[0]++; if (valid) s[1]++; }
        boolean validated(String key) { int[] s = stats.get(key); return s != null && s[0] >= minSeen && s[1] >= minRate * s[0]; }
        int nValidated() { int c = 0; for (String k : stats.keySet()) if (validated(k)) c++; return c; } }
    /** Déclenchement CONDITIONNEL de la réorganisation (§8) : n'utilise jamais les frontières vraies. Signaux : erreur de prédiction persistante (moyenne glissante),
     *  contradictions (unité validée devenue invalide), difficulté de réutilisation (unités rarement réutilisées), insuffisance fonctionnelle (erreur de réponse),
     *  changement de l'environnement (hausse brusque de l'erreur par rapport à la référence). Les opérations (fusion, subdivision, …) restent celles de Seg06. */
    static final class ReorgTrigger { double errEma = Double.NaN, errRef = Double.NaN; int contradictions = 0, uses = 0, reused = 0; final double errThr, jumpThr, reuseThr; final int contrThr; String reason = "";
        ReorgTrigger(double errThr, double jumpThr, int contrThr, double reuseThr) { this.errThr = errThr; this.jumpThr = jumpThr; this.contrThr = contrThr; this.reuseThr = reuseThr; }
        void observe(double answerErr, boolean contradiction, boolean unitReused) { errEma = Double.isNaN(errEma) ? answerErr : 0.95 * errEma + 0.05 * answerErr; if (contradiction) contradictions++; uses++; if (unitReused) reused++; }
        void setReference() { errRef = errEma; contradictions = 0; uses = 0; reused = 0; }
        boolean shouldReorganize() { List<String> why = new ArrayList<>(); if (errEma > errThr) why.add("erreur_persistante"); if (!Double.isNaN(errRef) && errEma - errRef > jumpThr) why.add("changement_environnement"); if (contradictions >= contrThr) why.add("contradictions"); if (uses >= 50 && reused / (double) uses < reuseThr) why.add("reutilisation_faible"); reason = String.join(",", why); return !why.isEmpty(); } }

    // ================================================================ monde jouet de contrôle technique (unités multi-jetons à effets fonctionnels)
    /** Lexique sans préfixe de nW mots (2–3 lettres sur A lettres), effet de chaque mot dans le groupe à 6 éléments d'AbsWorld ; jetons : lettres 0..A−1, états initiaux A..A+5, ANS = A+6. */
    static final class Toy implements Executor { final int A = 8, V = A + 7, ANS = A + 6; final int[][] words; final int[] eff; final int[][] trie; final int[] leaf;
        Toy(long seed, int nW) { Random r = new Random(seed); List<int[]> ws = new ArrayList<>(); Set<String> pre = new HashSet<>(), full = new HashSet<>();
            while (ws.size() < nW) { int L = 2 + r.nextInt(2); int[] w = new int[L]; for (int i = 0; i < L; i++) w[i] = r.nextInt(A); boolean ok = !pre.contains(Arrays.toString(w)); for (int i = 1; i <= L && ok; i++) if (full.contains(Arrays.toString(Arrays.copyOf(w, i)))) ok = false; if (!ok) continue; ws.add(w); full.add(Arrays.toString(w)); for (int i = 1; i < L; i++) pre.add(Arrays.toString(Arrays.copyOf(w, i))); }
            words = ws.toArray(new int[0][]); eff = new int[nW]; for (int i = 0; i < nW; i++) eff[i] = 1 + r.nextInt(5);
            trie = new int[64][A]; for (int[] t : trie) Arrays.fill(t, -1); leaf = new int[64]; Arrays.fill(leaf, -1); int nn = 1; for (int w = 0; w < nW; w++) { int c = 0; for (int ch : words[w]) { if (trie[c][ch] < 0) trie[c][ch] = nn++; c = trie[c][ch]; } leaf[c] = w; } }
        public int exec(int s, int[] tok, int a, int b) { int c = 0; for (int i = a; i < b; i++) { int ch = tok[i]; if (ch >= A) continue; int nx = trie[c][ch]; if (nx < 0) { c = 0; nx = trie[0][ch]; if (nx < 0) continue; } c = nx; if (leaf[c] >= 0) { s = AbsWorld.COMP[s][eff[leaf[c]]]; c = 0; } } return s; }
        In gen(Random r, int kmin, int kmax, int offset) { int K = kmin + r.nextInt(kmax - kmin + 1); List<Integer> t = new ArrayList<>(); int x0 = r.nextInt(NS); t.add(A + x0); List<Boolean> ends = new ArrayList<>(); List<Integer> st = new ArrayList<>(); st.add(-1); int s = x0;
            for (int k = 0; k < K; k++) { int w = r.nextInt(words.length); for (int i = 0; i < words[w].length; i++) { t.add(words[w][i]); boolean last = i == words[w].length - 1; ends.add(last); if (last) { s = AbsWorld.COMP[s][eff[w]]; st.add(s); } else st.add(-1); } }
            t.add(ANS); st.add(-1); In e = new In(); e.tok = t.stream().mapToInt(i -> i).toArray(); e.from = 1; e.ends = new boolean[ends.size()]; for (int i = 0; i < e.ends.length; i++) e.ends[i] = ends.get(i); e.state = st.stream().mapToInt(i -> i).toArray(); e.answer = s; e.offset = offset; return e; } }
}
