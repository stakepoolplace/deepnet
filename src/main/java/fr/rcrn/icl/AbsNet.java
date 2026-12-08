package fr.rcrn.icl;

import fr.rcrn.attention.ContextualAttention;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — ABS-01 : réseau à deux niveaux (extensible à n) pour l'abstraction récursive (PREREGISTRATION_V21_ABS01.md).
 * Niveau 0 : embeddings, attention causale entre lettres, prédiction de la lettre suivante.
 * Niveau h ≥ 1 ({@link HLevel}, même classe pour tous les niveaux) : regroupement des unités du niveau inférieur en segments (FIXED | RANDOM | LEARNED | EXACT),
 * vecteur conceptuel de segment, attention causale entre segments, prédicteur du concept suivant. Les concepts ne sont pas des catégories programmées.
 * Communication ascendante : les concepts proviennent des unités inférieures ; descendante (td) : la prédiction du segment courant (faite avant le segment) module les états de lettres.
 * Aucune fuite : la frontière après la position t est calculée à partir des états causaux ≤ t ; l'indice de segment de t ne dépend que des frontières strictement antérieures.
 */
public final class AbsNet {
    enum Group { FIXED, RANDOM, LEARNED, EXACT }
    enum Tgt { SG, EMA, GRAD }
    static final int D = 64, MAXPOS = 64, MAXSLOT = 48;
    static final double TAU = 0.1, KAPPA = 2.0;
    static final Mat ONE = Ops.constant(new double[][] { filled(D, 1) }), ZERO = Ops.constant(new double[][] { filled(D, 0) });
    static double[] filled(int n, double x) { double[] a = new double[n]; Arrays.fill(a, x); return a; }
    static Mat lnc(Mat x) { return Ops.layerNorm(x, ONE, ZERO); }          // normalisation (corrélation) sans paramètre

    static final class CBlk { final LayerNormLayer l1, l2; final ContextualAttention at; final Mlp ff;
        CBlk(ParamStore ps, String n, int dff, Random r) { l1 = new LayerNormLayer(ps, n + ".l1", D); l2 = new LayerNormLayer(ps, n + ".l2", D); at = new ContextualAttention(ps, n + ".at", D, 4, 0, false, false, r); ff = new Mlp(ps, n + ".ff", D, dff, D, r); }
        Mat fwd(Mat x, double[][] mask) { Mat h = l1.forward(x); x = Ops.add(x, at.forward(h, h, null, null, null, null, mask).out); return Ops.add(x, ff.forward(l2.forward(x))); } }
    static double[][] causal(int t) { double[][] m = new double[t][t]; for (int i = 0; i < t; i++) for (int j = i + 1; j < t; j++) m[i][j] = -1e9; return m; }

    /** Un niveau conceptuel générique : entrée = suite d'unités [m × D] (états causaux du niveau inférieur). */
    static final class HLevel {
        final Group build; final CBlk[] blk; final Linear bnd, proj, reconHead, consHead; final LayerNormLayer lnz, lno; final Embedding slotPos; final Mlp pred;
        HLevel(ParamStore ps, String n, Group build, int nb, int dff, Random r) { this.build = build; bnd = build == Group.LEARNED ? new Linear(ps, n + ".bnd", D, 1, r) : null; proj = new Linear(ps, n + ".proj", D, D, r); lnz = new LayerNormLayer(ps, n + ".lnz", D); lno = new LayerNormLayer(ps, n + ".lno", D);
            slotPos = new Embedding(ps, n + ".slot", MAXSLOT, D, r); blk = new CBlk[nb]; for (int i = 0; i < nb; i++) blk[i] = new CBlk(ps, n + ".b" + i, dff, r); pred = new Mlp(ps, n + ".pred", D, dff, D, r); reconHead = new Linear(ps, n + ".rec", D, AbsWorld.NL, r); consHead = new Linear(ps, n + ".cons", D, AbsWorld.NS3, r); }
        static final class Out { Mat C, E, Pred, P; boolean[] ends; int[] slot; int J; }
        /** mode : règle de frontière ; exact : frontières imposées (EXACT) ; ovIdx/ovRow : remplacement d'un vecteur conceptuel E (transplantation) ; ovIdx&lt;0 : aucun. */
        Out fwd(Mat U, Group mode, boolean[] exact, int w, double dens, Random rnd, int ovIdx, Mat ovRow) {
            int m = U.r; Out o = new Out(); o.ends = new boolean[m]; Mat p = null;
            if (mode == Group.LEARNED) { if (bnd == null) throw new IllegalStateException("frontières apprises non construites"); p = Ops.sigmoid(bnd.forward(U)); for (int t = 0; t < m; t++) o.ends[t] = p.v[t] > 0.5; }
            else if (mode == Group.EXACT) { for (int t = 0; t < m; t++) o.ends[t] = exact[t]; }
            else if (mode == Group.FIXED) { for (int t = 0; t < m; t++) o.ends[t] = (t + 1) % w == 0; }
            else { for (int t = 0; t < m; t++) o.ends[t] = rnd.nextDouble() < dens; }
            o.ends[m - 1] = true; o.slot = new int[m]; int s = 0; for (int t = 0; t < m; t++) { o.slot[t] = Math.min(s, MAXSLOT - 1); if (o.ends[t]) s++; } int J = Math.min(s, MAXSLOT); o.J = J; o.P = p;
            double[][] H = new double[m][J], N = new double[m][J]; int[] cnt = new int[J]; for (int t = 0; t < m; t++) if (o.slot[t] < J) cnt[o.slot[t]]++; for (int t = 0; t < m; t++) { int j = o.slot[t]; if (j < J) { H[t][j] = 1; N[t][j] = 1.0 / cnt[j]; } }
            Mat A = Ops.constant(H);
            if (mode == Group.LEARNED) { double[][] L = new double[m][m]; for (int t = 0; t < m; t++) for (int u = 0; u < t; u++) L[t][u] = 1; Mat c = Ops.matmul(Ops.constant(L), p); Mat Cm = Ops.matmul(c, Ops.constant(new double[][] { filled(J, 1) })); double[][] Jm = new double[m][J]; for (int t = 0; t < m; t++) for (int j = 0; j < J; j++) Jm[t][j] = j;
                Mat d = Ops.sub(Cm, Ops.constant(Jm)); Mat S = Ops.softmaxRows(Ops.scale(Ops.mul(d, d), -KAPPA)); A = Ops.add(A, Ops.sub(S, S.detach())); }
            Mat Z = Ops.matmul(Ops.transpose(Ops.mul(A, Ops.constant(N))), U);                 // [J × D] : moyenne des unités du segment
            Mat E = lnz.forward(proj.forward(Z));
            if (ovIdx >= 0 && ovIdx < J) { List<Mat> parts = new ArrayList<>(); if (ovIdx > 0) parts.add(Ops.sliceRows(E, 0, ovIdx)); parts.add(ovRow); if (ovIdx + 1 < J) parts.add(Ops.sliceRows(E, ovIdx + 1, J)); E = Ops.concatRows(parts); }
            int[] sp = new int[J]; for (int j = 0; j < J; j++) sp[j] = j; Mat x = Ops.add(E, slotPos.lookup(sp)); double[][] mk = causal(J); for (CBlk b : blk) x = b.fwd(x, mk);
            o.E = E; o.C = lno.forward(x); o.Pred = pred.forward(o.C); return o; } }

    // ---------------- configuration ----------------
    final String cond; final boolean flat, td; final Group build; Group mode; final int levels; final int dffFlat;
    Tgt tgt = Tgt.EMA; double wL0 = 1, wAns = 1, wL1 = 0, wRec = 0, wCons = 0; int fixedW = 3; double dens = 0.29; double emaMom = 0.99;
    final ParamStore ps = new ParamStore(); final Embedding tok, pos; final CBlk[] b0; final LayerNormLayer ln0; final Linear head0, ansHead, tdLin; final Param tdStart; final HLevel[] lv;
    AbsNet ema; final ArrayDeque<double[]> bank = new ArrayDeque<>(); static final int BANK = 128;

    AbsNet(String cond, Group build, Group mode, boolean td, int levels, long seed) { this(cond, build, mode, td, levels, seed, false); }
    AbsNet(String cond, Group build, Group mode, boolean td, int levels, long seed, boolean flat) {
        this.cond = cond; this.build = build; this.mode = mode; this.td = td; this.levels = levels; this.flat = flat; Random r = new Random(seed * 7919 + 101);
        tok = new Embedding(ps, "tok", AbsWorld.VOC, D, r); pos = new Embedding(ps, "pos", MAXPOS, D, r); int n0 = flat ? 4 : 2; dffFlat = flat ? 320 : 256; b0 = new CBlk[n0]; for (int i = 0; i < n0; i++) b0[i] = new CBlk(ps, "b0." + i, dffFlat, r);
        ln0 = new LayerNormLayer(ps, "ln0", D); head0 = new Linear(ps, "head0", D, AbsWorld.VOC, r); ansHead = new Linear(ps, "ans", D, AbsWorld.NS3, r);
        if (flat) { lv = new HLevel[0]; tdLin = null; tdStart = null; }
        else { lv = new HLevel[levels]; for (int h = 0; h < levels; h++) lv[h] = new HLevel(ps, "lv" + (h + 1), build, 2, 256, r); tdLin = td ? new Linear(ps, "td", D, D, r) : null; tdStart = td ? ps.add(Param.normal("td.start", 1, D, 0.5, r)) : null; } }

    static AbsNet make(String cond, int levels, long seed) {
        switch (cond) {
            case "H0": return new AbsNet(cond, Group.FIXED, Group.FIXED, false, 1, seed, true);
            case "H1": return new AbsNet(cond, Group.FIXED, Group.FIXED, false, levels, seed);
            case "H2": return new AbsNet(cond, Group.RANDOM, Group.RANDOM, false, levels, seed);
            case "H3": return new AbsNet(cond, Group.LEARNED, Group.LEARNED, false, levels, seed);
            case "H4": { AbsNet n = new AbsNet(cond, Group.LEARNED, Group.LEARNED, false, levels, seed); n.wL1 = 1; n.wRec = 0.3; return n; }
            case "H5": { AbsNet n = new AbsNet(cond, Group.LEARNED, Group.LEARNED, true, levels, seed); n.wL1 = 1; n.wRec = 0.3; return n; }
            case "H6": { AbsNet n = new AbsNet(cond, Group.EXACT, Group.EXACT, false, levels, seed); n.wL1 = 1; n.wRec = 0.3; return n; }
            default: throw new IllegalArgumentException(cond); } }

    // ---------------- passe avant ----------------
    static final class R { Mat l0, ans; List<HLevel.Out> outs = new ArrayList<>(); Mat U; Ex ex; }
    static final class Ex { }
    /** exactEnds : indices de contenu (relatifs à la première lettre), utilisé pour le mode EXACT et pour l'encodeur cible ; ov : transplantation (niveau 1, indice, vecteur). */
    R fwd(AbsWorld.Ex e, Random rnd, int ovIdx, Mat ovRow, Mat ablateMask) {
        int n = e.n(); R r = new R(); Mat x = Ops.add(tok.lookup(e.tok), pos.lookup(RelComp2.range(n))); double[][] mk = causal(n); for (CBlk b : b0) x = b.fwd(x, mk); Mat U = ln0.forward(x); r.U = U;
        if (flat) { r.l0 = head0.forward(Ops.sliceRows(U, 0, n - 1)); r.ans = ansHead.forward(Ops.sliceRows(U, n - 1, n)); return r; }
        Mat content = Ops.sliceRows(U, 2, n - 1); boolean[] exact = new boolean[n - 3]; for (int t = 0; t < n - 3; t++) exact[t] = e.end[t + 2];
        HLevel.Out o1 = lv[0].fwd(content, mode, exact, fixedW, dens, rnd, ovIdx, ovRow); r.outs.add(o1); HLevel.Out top = o1;
        for (int h = 1; h < levels; h++) { Mat Ci = top.C; HLevel.Out oh = lv[h].fwd(Ci, mode == Group.EXACT ? Group.FIXED : mode, null, 2, dens, rnd, -1, null); r.outs.add(oh); top = oh; }
        Mat Uq = U;
        if (td) { List<Mat> rows = new ArrayList<>(); rows.add(tdStart); for (int j = 0; j + 1 < o1.J; j++) rows.add(Ops.sliceRows(o1.Pred, j, j + 1)); rows.add(ZERO); Mat table = Ops.concatRows(rows); int zero = rows.size() - 1; int[] idx = new int[n]; Arrays.fill(idx, zero);
            for (int t = 0; t < o1.slot.length; t++) idx[t + 2] = Math.min(o1.slot[t], rows.size() - 2); Uq = Ops.add(U, tdLin.forward(Ops.gatherRows(table, idx))); }
        r.l0 = head0.forward(Ops.sliceRows(Uq, 0, n - 1)); r.ans = ansHead.forward(Ops.sliceRows(top.C, top.J - 1, top.J)); return r; }

    /** Plongements conceptuels cibles (niveau 1) pour des frontières imposées (encodeur cible EMA). */
    Mat embedWithEnds(AbsWorld.Ex e, boolean[] contentEnds) { int n = e.n(); Mat x = Ops.add(tok.lookup(e.tok), pos.lookup(RelComp2.range(n))); double[][] mk = causal(n); for (CBlk b : b0) x = b.fwd(x, mk); Mat U = ln0.forward(x); return lv[0].fwd(Ops.sliceRows(U, 2, n - 1), Group.EXACT, contentEnds, 0, 0, null, -1, null).E; }

    // ---------------- pertes ----------------
    static int[] nextTargets(AbsWorld.Ex e) { int[] t = new int[e.n() - 1]; for (int i = 0; i < t.length; i++) t[i] = e.tok[i + 1]; return t; }
    /** Retourne la perte totale ; comp = [L0, ANS, L1, REC, CONS, JJ(nb segments)]. kw/kc : facteurs de calendrier (réponse, conséquences). */
    Mat loss(AbsWorld.Ex e, Random rnd, double[] comp, double kAns, double kCons) {
        R r = fwd(e, rnd, -1, null, null); Mat tot = Ops.scale(Ops.crossEntropyRows(r.l0, nextTargets(e)), wL0); if (comp != null) comp[0] += tot.scalar() / Math.max(wL0, 1e-9);
        Mat la = Ops.crossEntropy(r.ans, e.answer); tot = Ops.add(tot, Ops.scale(la, wAns * kAns)); if (comp != null) comp[1] += la.scalar();
        if (flat) return tot;
        HLevel.Out o = r.outs.get(0); if (comp != null) comp[5] += o.J;
        // contenus de segment (observés) et conséquences (cible privilégiée du générateur)
        int J = o.J; double[][] bag = new double[J][AbsWorld.NL]; int[] lastPos = new int[J]; int m = o.slot.length; for (int t = 0; t < m; t++) { int j = o.slot[t]; if (j < J) { bag[j][e.tok[t + 2]] = 1; lastPos[j] = t + 2; } }
        if (wRec > 0 && J > 0) { double[] flatT = new double[J * AbsWorld.NL]; for (int j = 0; j < J; j++) System.arraycopy(bag[j], 0, flatT, j * AbsWorld.NL, AbsWorld.NL); Mat lr = Ops.bceLogits(lv[0].reconHead.forward(o.E), flatT); tot = Ops.add(tot, Ops.scale(lr, wRec)); if (comp != null) comp[3] += lr.scalar(); }
        if (wCons > 0 && kCons > 0) { int[] lab = new int[J]; for (int j = 0; j < J; j++) { int c = 0; for (int s : e.segEnd) if (s <= lastPos[j]) c++; lab[j] = c == 0 ? 0 : e.state[c - 1]; } Mat lc = Ops.crossEntropyRows(lv[0].consHead.forward(o.C), lab); tot = Ops.add(tot, Ops.scale(lc, wCons * kCons)); if (comp != null) comp[4] += lc.scalar(); }
        if (wL1 > 0) for (int h = 0; h < r.outs.size(); h++) { HLevel.Out oh = r.outs.get(h); if (oh.J < 2) continue; Mat t = target(e, o, oh, h); Mat l1 = infoNce(oh, t); tot = Ops.add(tot, Ops.scale(l1, wL1)); if (comp != null) comp[2] += l1.scalar(); }
        return tot; }
    Mat target(AbsWorld.Ex e, HLevel.Out o1, HLevel.Out oh, int h) {
        if (tgt == Tgt.GRAD) return oh.E; if (tgt == Tgt.SG || h > 0 || ema == null) return oh.E.detach();
        boolean[] ce = new boolean[o1.ends.length]; System.arraycopy(o1.ends, 0, ce, 0, ce.length); Mat t = ema.embedWithEnds(e, ce); return t.detach(); }
    Mat infoNce(HLevel.Out oh, Mat target) {
        int J = oh.J; Mat q = lnc(Ops.sliceRows(oh.Pred, 0, J - 1)); Mat tn = lnc(target); List<Mat> cand = new ArrayList<>(); cand.add(tn); if (!bank.isEmpty()) { double[][] b = new double[bank.size()][]; int i = 0; for (double[] v : bank) b[i++] = v; cand.add(Ops.constant(b)); }
        Mat cm = Ops.concatRows(cand); Mat logits = Ops.scale(Ops.matmul(q, Ops.transpose(cm)), 1.0 / (D * TAU)); int[] tg = new int[J - 1]; for (int j = 0; j < J - 1; j++) tg[j] = j + 1;
        Mat l = Ops.crossEntropyRows(logits, tg); for (int j = 0; j < J; j++) { bank.addLast(tn.copyOfRow(j)); if (bank.size() > BANK) bank.removeFirst(); } return l; }

    void emaStep() { if (ema == null) return; List<Param> a = ps.all(), b = ema.ps.all(); for (int i = 0; i < a.size(); i++) { double[] x = a.get(i).v, y = b.get(i).v; for (int k = 0; k < x.length; k++) y[k] = emaMom * y[k] + (1 - emaMom) * x[k]; } }
    void initEma() { ema = new AbsNet(cond, build, mode, td, levels, 1, flat); ema.mode = Group.EXACT; List<Param> a = ps.all(), b = ema.ps.all(); for (int i = 0; i < a.size(); i++) System.arraycopy(a.get(i).v, 0, b.get(i).v, 0, a.get(i).v.length); }
    int params() { return (int) ps.count(); }
}
