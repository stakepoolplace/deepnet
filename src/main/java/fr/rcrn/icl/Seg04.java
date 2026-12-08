package fr.rcrn.icl;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — SEG-03 : découverte fonctionnelle des unités par répétition avec variation et réutilisation dans une seconde tâche.
 * Instrument : AbsWorld (lexique indépendant par monde ; 2 motifs par transformation de S3 ; variantes de surface de longueurs et lettres différentes ; paires ressemblantes
 * d'effets différents ; contextes markoviens) + ÉTAT INITIAL observable x0 (la conséquence = x0 ∘ produit varie avec x0). Variantes RETENUES (variante 1 des motifs 0, 2, 4)
 * jamais vues à l'entraînement : nouvelles réalisations de fonctions connues.
 * Tâches : T1 conséquence (x0 + lettres → état final) ; T3 sélection d'une transformation adaptée à un but (départ, but, 3 candidats isolés → choisir) ;
 * T2 équivalence fonctionnelle (évaluée, dérivée des conséquences prédites).
 * Modèle commun : segmenteur causal (estimateur direct) + cellule de segment + feuille + opérateur Compose (Mlp(2D,128,D)+lnc) en REPLI GAUCHE à partir de z0 = état initial
 * (même parenthésage pour tous les bras ; TREE sur segmentation latente non implémenté, voir préenregistrement).
 * Bras : S0 référence (T1) ; S0x référence à données égales (lot T1 de 48) ; S1 + répétition avec variation et comparaison (unités e1/e2/e3 : même suite de motifs sous d'autres
 * variantes de surface ; paire minimale) avec perte contrastive justifiée par l'observation des conséquences sur les 6 états initiaux ; S2 + T3 (candidats isolés traités comme
 * une unité : prior architectural explicite) ; S3 = S1 + S2. Références : A frontières exactes (T1), D statistique, N aucune.
 */
public final class Seg04 {
    static final int D = AbsNet.D, H = 64, EM = 16, NLET = 13, START = 10;
    static Mat lnc(Mat x) { return AbsNet.lnc(x); }
    static final int[] HELD_MOTIFS = { 0, 2, 4 };

    static final class Opt { String arm = "S0"; int upd = 3000, ktr = 4, lm = 600; long lex = 17; double wC = 0.5, wT3 = 1.0, tau = 0.2;
        boolean learned() { return !(arm.equals("A") || arm.equals("D") || arm.equals("N")); } boolean var() { return arm.equals("S1") || arm.equals("S3") || arm.equals("S1o"); } boolean t3() { return arm.equals("S2") || arm.equals("S3"); } }

    final Opt o; final AbsWorld w; final ParamStore psO = new ParamStore(), psS = new ParamStore(), psL = new ParamStore();
    final Embedding let, x0e, lemb; final Linear wx, ws, out, head, lwx, lws, lout; final Mlp leafM, cmp; final Mat onesD, onesH;
    long envQueries = 0, t1Examples = 0, t3Episodes = 0;
    Seg04(Opt o, AbsWorld w, long seed) { this.o = o; this.w = w; Random r = new Random(seed * 131 + 7);
        let = new Embedding(psO, "let", NLET, EM, r); x0e = new Embedding(psO, "x0", 6, D, r); wx = new Linear(psO, "wx", EM, H, r); ws = new Linear(psO, "ws", H, H, r); leafM = new Mlp(psO, "leaf", H, 128, D, r); cmp = new Mlp(psO, "cmp", 2 * D, 128, D, r); out = new Linear(psO, "out", D, 6, r);
        head = new Linear(psS, "head", H, 1, r); lemb = new Embedding(psL, "lemb", NLET, EM, r); lwx = new Linear(psL, "lwx", EM, H, r); lws = new Linear(psL, "lws", H, H, r); lout = new Linear(psL, "lout", H, AbsWorld.NL, r);
        onesD = Ops.constant(new double[1][D]); Arrays.fill(onesD.v, 1); onesH = Ops.constant(new double[1][H]); Arrays.fill(onesH.v, 1); }

    // ------------------------------------------------------------------ monde
    boolean usesHeld(AbsWorld.Ex e) { for (int k = 0; k < e.K; k++) for (int m : HELD_MOTIFS) if (e.motifs[k] == m && w.lex.variants.get(m).size() > 1 && e.variantCode[k] == w.lex.variants.get(m).get(1)) return true; return false; }
    /** exemple d'entraînement : variantes retenues remplacées par la variante 0. */
    AbsWorld.Ex trainable(AbsWorld.Ex e) { if (!usesHeld(e)) return e; int[] vc = new int[e.K]; for (int k = 0; k < e.K; k++) { vc[k] = w.lex.variants.get(e.motifs[k]).indexOf(e.variantCode[k]); for (int m : HELD_MOTIFS) if (e.motifs[k] == m) vc[k] = 0; } return w.render(e.type, e.motifs, vc); }
    static int[] letters(AbsWorld.Ex e) { int T = e.n() - 3; int[] L = new int[T]; for (int j = 0; j < T; j++) L[j] = e.tok[j + 2]; return L; }
    static boolean[] trueB(AbsWorld.Ex e) { int T = e.n() - 3; boolean[] b = new boolean[T]; for (int j = 0; j < T; j++) b[j] = e.end[j + 2]; return b; }
    static int prod(AbsWorld w, AbsWorld.Ex e) { int s = 0; for (int m : e.motifs) s = AbsWorld.COMP[s][w.lex.effect[m]]; return s; }

    // ------------------------------------------------------------------ modèle
    Mat zeroH() { return Ops.constant(new double[1][H]); }
    Mat compose(Mat a, Mat b) { return lnc(cmp.forward(Ops.concatCols(Arrays.asList(a, b)))); }
    double[] surprisal(int[] L) { int T = L.length; double[] s = new double[T]; Mat st = zeroH(); int prev = START; for (int j = 0; j < T; j++) { st = Ops.tanh(Ops.add(lwx.forward(lemb.lookup(prev)), lws.forward(st))); Mat lg = lout.forward(st); double mx = -1e30; for (int k = 0; k < lg.c; k++) mx = Math.max(mx, lg.get(0, k)); double z = 0; for (int k = 0; k < lg.c; k++) z += Math.exp(lg.get(0, k) - mx); s[j] = -(lg.get(0, L[j]) - mx - Math.log(z)); prev = L[j]; } return s; }
    boolean[] fixedBounds(AbsWorld.Ex e) { int[] L = letters(e); int T = L.length; boolean[] b = new boolean[T]; switch (o.arm) { case "A": return trueB(e); case "N": break; case "D": { double[] sur = surprisal(L); double mean = 0; for (int j = 1; j < T; j++) mean += sur[j]; mean /= Math.max(1, T - 1); for (int j = 1; j < T; j++) b[j - 1] = sur[j] > mean; break; } default: throw new IllegalStateException(o.arm); } b[T - 1] = true; return b; }
    static final class Fwd { Mat z; boolean[] hard; Map<Integer, double[]> leaf = new HashMap<>(); }
    /** balayage : z0 donné ; single = traiter toute la chaîne comme une unité (objets isolés de T3). */
    Fwd scan(int[] L, boolean[] fixed, Mat z0, boolean single, boolean[] collectAt) { Fwd f = new Fwd(); int T = L.length; f.hard = new boolean[T]; Mat s = zeroH(), z = z0;
        for (int j = 0; j < T; j++) { s = Ops.tanh(Ops.add(wx.forward(let.lookup(L[j])), ws.forward(s))); boolean last = j == T - 1; boolean hard; Mat g = null;
            if (single) hard = last; else if (fixed != null) hard = fixed[j] || last; else { Mat p = Ops.sigmoid(head.forward(s)); hard = last || p.get(0, 0) > 0.5; if (!last) g = Ops.add(Ops.constant(new double[][] { { hard ? 1 : 0 } }), Ops.sub(p, p.detach())); }
            f.hard[j] = hard; boolean need = hard || g != null || (collectAt != null && collectAt[j]); Mat leaf = need ? lnc(leafM.forward(s)) : null; if (collectAt != null && collectAt[j]) { double[] v = new double[D]; for (int k = 0; k < D; k++) v[k] = leaf.get(0, k); f.leaf.put(j, v); }
            if (g == null) { if (hard) { z = compose(z, leaf); s = zeroH(); } } else { Mat c = compose(z, leaf); Mat gv = Ops.matmul(g, onesD), gs = Ops.matmul(g, onesH); z = Ops.add(z, Ops.mul(gv, Ops.sub(c, z))); s = Ops.sub(s, Ops.mul(gs, s)); } }
        f.z = z; return f; }
    Mat z0(int x0) { return lnc(x0e.lookup(x0)); }
    Fwd run(AbsWorld.Ex e, int x0, boolean[] collectAt) { return scan(letters(e), o.learned() ? null : fixedBounds(e), z0(x0), false, collectAt); }
    int predict(AbsWorld.Ex e, int x0) { Tape.reset(); return argmax(out.forward(run(e, x0, null).z)); }
    static int argmax(Mat m) { int b = 0; for (int j = 1; j < m.c; j++) if (m.get(0, j) > m.get(0, b)) b = j; return b; }
    /** représentation d'un objet isolé (candidat) : une unité (single) ou selon le segmenteur du modèle. */
    Mat isolated(int[] code, int start, boolean single) { return scan(code, o.learned() || single ? null : allEnd(code.length), z0(start), single, null).z; }
    static boolean[] allEnd(int T) { boolean[] b = new boolean[T]; b[T - 1] = true; return b; }

    // ------------------------------------------------------------------ entraînement
    Mat t1Loss(AbsWorld.Ex e, int x0) { t1Examples++; return Ops.crossEntropyRows(out.forward(run(e, x0, null).z), new int[] { AbsWorld.COMP[x0][prod(w, e)] }); }
    /** T3 : départ, but, 3 candidats (mots de code isolés, variantes non retenues) ; un seul atteint le but. */
    Mat t3Loss(Random r) { t3Episodes++; int start = r.nextInt(6); int[] cand = new int[3]; int[] eff = new int[3]; Set<Integer> effs = new HashSet<>(); for (int i = 0; i < 3; i++) { int ci; do { int m = r.nextInt(AbsWorld.NM); List<Integer> v = w.lex.variants.get(m); int vi = r.nextInt(v.size()); boolean held = false; for (int hm : HELD_MOTIFS) if (hm == m && vi == 1) held = true; ci = held ? v.get(0) : v.get(vi); } while (effs.contains(w.lex.effect[w.lex.motifOfCode.get(ci)])); cand[i] = ci; eff[i] = w.lex.effect[w.lex.motifOfCode.get(ci)]; effs.add(eff[i]); }
        int good = r.nextInt(3); int goal = AbsWorld.COMP[start][eff[good]]; List<Mat> sc = new ArrayList<>(); for (int i = 0; i < 3; i++) { Mat lg = out.forward(isolated(w.lex.code.get(cand[i]), start, true)); sc.add(Ops.sliceCols(Ops.logEps(Ops.softmaxRows(lg), 1e-9), goal, goal + 1)); } envQueries += 3;
        return Ops.crossEntropyRows(Ops.concatCols(sc), new int[] { good }); }
    /** S1 : contraste e1 ~ e2 (même fonction observée sur les 6 états initiaux), e1 ≁ e3 (fonction différente observée). */
    Mat contrast(AbsWorld.Unit u) { envQueries += 18; Mat z1 = run(trainable(u.e1), 0, null).z, z2 = run(trainable(u.e2), 0, null).z, z3 = run(trainable(u.e3), 0, null).z;
        Mat s2 = Ops.scale(Ops.matmul(z1, Ops.transpose(z2)), 1.0 / (D * o.tau)), s3 = Ops.scale(Ops.matmul(z1, Ops.transpose(z3)), 1.0 / (D * o.tau)); return Ops.crossEntropyRows(Ops.concatCols(Arrays.asList(s2, s3)), new int[] { 0 }); }
    static void step(ParamStore ps, int n, double lr) { ps.scaleGrad(1.0 / n); ps.clipGlobalNorm(1.0); if (!ps.allFinite()) throw new IllegalStateException("non fini"); ps.adamStep(lr); }
    void train(long seed) { Random r = new Random(seed * 104729L + 5); if (o.arm.equals("D")) trainLm(r);
        int bT1 = o.arm.equals("S0x") ? 48 : 32;
        for (int st = 0; st < o.upd; st++) { psO.zeroGrad(); psS.zeroGrad(); double lr = 1e-3 * Math.min(1.0, (st + 1) / 100.0); int n = 0;
            if (o.var()) { for (int u = 0; u < 10; u++) { AbsWorld.Unit un = w.unit(r, 1, o.ktr); Tape.reset(); Mat l = Ops.add(Ops.add(t1Loss(trainable(un.e1), r.nextInt(6)), t1Loss(trainable(un.e2), r.nextInt(6))), t1Loss(trainable(un.e3), r.nextInt(6))); Tape.backward(o.arm.equals("S1o") ? l : Ops.add(l, Ops.scale(contrast(un), o.wC * 3))); n += 3; } for (int b = 30; b < bT1; b++) { Tape.reset(); Tape.backward(t1Loss(trainable(w.gen(r, 0, 1, o.ktr)), r.nextInt(6))); n++; } }
            else for (int b = 0; b < bT1; b++) { Tape.reset(); Tape.backward(t1Loss(trainable(w.gen(r, 0, 1, o.ktr)), r.nextInt(6))); n++; }
            if (o.t3()) for (int b = 0; b < 16; b++) { Tape.reset(); Tape.backward(Ops.scale(t3Loss(r), o.wT3 * 2)); }
            step(psO, n, lr); if (o.learned()) step(psS, n, lr); } }
    void trainLm(Random r) { for (int st = 0; st < o.lm; st++) { psL.zeroGrad(); for (int b = 0; b < 32; b++) { int[] L = letters(trainable(w.gen(r, 0, 1, o.ktr))); Tape.reset(); Mat s = zeroH(); int prev = START; List<Mat> rows = new ArrayList<>(); for (int j = 0; j < L.length; j++) { s = Ops.tanh(Ops.add(lwx.forward(lemb.lookup(prev)), lws.forward(s))); rows.add(lout.forward(s)); prev = L[j]; } Tape.backward(Ops.crossEntropyRows(Ops.concatRows(rows), L)); } step(psL, 32, 1e-3 * Math.min(1.0, (st + 1) / 100.0)); } }

    // ------------------------------------------------------------------ évaluations
    double accK(int K, int N, long seed, int mode, boolean heldOnly) { Random r = new Random(seed); int ok = 0, n = 0; while (n < N) { AbsWorld.Ex e = w.gen(r, mode, K, K); if (heldOnly) { int[] vc = new int[K]; boolean any = false; for (int k = 0; k < K; k++) { int m = e.motifs[k]; for (int hm : HELD_MOTIFS) if (hm == m) { vc[k] = 1; any = true; } } if (!any) continue; e = w.render(e.type, e.motifs, vc); } else e = trainable(e); int x0 = r.nextInt(6); n++; if (predict(e, x0) == AbsWorld.COMP[x0][prod(w, e)]) ok++; } return (double) ok / N; }
    double[] bounds(int K, int N, long seed) { Random r = new Random(seed); int tp = 0, fp = 0, fn = 0, nseg = 0, ntrue = 0; for (int i = 0; i < N; i++) { AbsWorld.Ex e = trainable(w.gen(r, 0, K, K)); Tape.reset(); Fwd f = run(e, 0, null); boolean[] tb = trueB(e); for (int j = 0; j < tb.length; j++) { if (j < tb.length - 1) { if (f.hard[j] && tb[j]) tp++; else if (f.hard[j]) fp++; else if (tb[j]) fn++; } if (f.hard[j]) nseg++; if (tb[j]) ntrue++; } }
        return new double[] { tp + fp == 0 ? Double.NaN : (double) tp / (tp + fp), (double) tp / Math.max(1, tp + fn), 2.0 * tp / Math.max(1, 2 * tp + fp + fn), (double) nseg / ntrue }; }
    /** feuille du mot final (aux frontières vraies) dans un contexte donné. */
    double[] leafOf(int[] ms, int[] vc) { AbsWorld.Ex e = w.render(0, ms, vc); boolean[] tb = trueB(e); boolean[] at = new boolean[tb.length]; at[tb.length - 1] = true; Tape.reset(); return run(e, 0, at).leaf.get(tb.length - 1); }
    static double cos(double[] a, double[] b) { double d = 0, na = 0, nb = 0; for (int i = 0; i < a.length; i++) { d += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; } return d / Math.sqrt(na * nb + 1e-12); }
    /** [même mot / contextes différents ; motifs différents même effet ; effets différents ; paires ressemblantes (effets différents)]. */
    double[] unitGeometry(int N, long seed) { Random r = new Random(seed); double a = 0, b = 0, c = 0, d = 0; int na = 0, nb = 0, nc = 0, nd = 0;
        for (int it = 0; it < 40 * N && (na < N || nb < N || nc < N); it++) { int x = r.nextInt(AbsWorld.NM), y = r.nextInt(AbsWorld.NM), p = r.nextInt(AbsWorld.NM), q = r.nextInt(AbsWorld.NM), t = r.nextInt(AbsWorld.NM);
            double[] v1 = leafOf(new int[] { p, x }, new int[2]), v2 = leafOf(new int[] { q, t, x }, new int[3]); if (na < N) { a += cos(v1, v2); na++; }
            if (x != y) { double[] v3 = leafOf(new int[] { q, t, y }, new int[3]); if (w.lex.effect[x] == w.lex.effect[y]) { if (nb < N) { b += cos(v1, v3); nb++; } } else if (nc < N) { c += cos(v1, v3); nc++; } } }
        for (int[] lp : w.lex.lookalike) { int va = w.lex.variants.get(lp[0]).size() > 1 ? 1 : 0, vb = 0; double[] v1 = leafOf(new int[] { lp[0] }, new int[] { va }), v2 = leafOf(new int[] { lp[1] }, new int[] { vb }); d += cos(v1, v2); nd++; }
        return new double[] { a / Math.max(1, na), b / Math.max(1, nb), c / Math.max(1, nc), d / Math.max(1, nd) }; }
    /** substituabilité : motif remplacé par un autre de même effet → conséquence prédite inchangée ; par un ressemblant d'effet différent → prédiction suit. */
    double[] substitution(int N, long seed) { Random r = new Random(seed); int same = 0, n1 = 0, fol = 0, n2 = 0; for (int it = 0; it < 30 * N && (n1 < N || n2 < N); it++) { AbsWorld.Ex e = trainable(w.gen(r, 0, 3, 3)); int k = r.nextInt(3), m = e.motifs[k]; int x0 = r.nextInt(6);
            int eq = -1; for (int t = 0; t < 40 && eq < 0; t++) { int c = r.nextInt(AbsWorld.NM); if (c != m && w.lex.effect[c] == w.lex.effect[m]) eq = c; } int lk = -1; for (int[] lp : w.lex.lookalike) { if (lp[0] == m) lk = lp[1]; if (lp[1] == m) lk = lp[0]; }
            int pe = predict(e, x0); if (eq >= 0 && n1 < N) { int[] ms = e.motifs.clone(); ms[k] = eq; AbsWorld.Ex f = trainable(w.render(e.type, ms, new int[3])); if (predict(f, x0) == pe) same++; n1++; } if (lk >= 0 && n2 < N) { int[] ms = e.motifs.clone(); ms[k] = lk; AbsWorld.Ex f = trainable(w.render(e.type, ms, new int[3])); if (predict(f, x0) == AbsWorld.COMP[x0][prod(w, f)]) fol++; n2++; } }
        return new double[] { (double) same / Math.max(1, n1), (double) fol / Math.max(1, n2) }; }
    /** transfert T1 → T3 sans entraînement T3 (sélection = candidat dont la conséquence prédite égale le but), objets isolés traités par le segmenteur du modèle ; et équivalence T2 dérivée. */
    double[] transferTasks(int N, long seed) { Random r = new Random(seed); int ok3 = 0, ok2 = 0; for (int i = 0; i < N; i++) { int start = r.nextInt(6); int[] cand = new int[3], eff = new int[3]; Set<Integer> effs = new HashSet<>(); for (int c = 0; c < 3; c++) { int ci; do ci = w.lex.variants.get(r.nextInt(AbsWorld.NM)).get(0); while (effs.contains(w.lex.effect[w.lex.motifOfCode.get(ci)])); cand[c] = ci; eff[c] = w.lex.effect[w.lex.motifOfCode.get(ci)]; effs.add(eff[c]); }
            int good = r.nextInt(3), goal = AbsWorld.COMP[start][eff[good]]; double best = -1e9; int arg = -1; for (int c = 0; c < 3; c++) { Tape.reset(); Mat lg = Ops.softmaxRows(out.forward(isolated(w.lex.code.get(cand[c]), start, false))); if (lg.get(0, goal) > best) { best = lg.get(0, goal); arg = c; } } if (arg == good) ok3++;
            AbsWorld.Ex e1 = trainable(w.gen(r, 0, 2, 3)); AbsWorld.Ex e2 = r.nextBoolean() ? trainable(w.reVariant(e1, r)) : trainable(w.gen(r, 0, 2, 3)); boolean truth = prod(w, e1) == prod(w, e2), pred = true; for (int x0 = 0; x0 < 6; x0++) if (predict(e1, x0) != predict(e2, x0)) pred = false; if (pred == truth) ok2++; }
        return new double[] { (double) ok3 / N, (double) ok2 / N }; }
    /** nouveau lexique accompagné d'expériences : n mises à jour sur le nouveau monde (K ≤ 2), puis exactitude K = 3, 4 ; comparé au même nombre de mises à jour depuis zéro. */
    static double[] newLexicon(Seg04 trained, long lex2, int upd, long seed) { AbsWorld w2 = new AbsWorld(lex2); double[] res = new double[2]; for (int v = 0; v < 2; v++) { Opt o2 = new Opt(); o2.arm = trained.o.arm.startsWith("S") ? "S0" : trained.o.arm; o2.lex = lex2; Seg04 m = new Seg04(o2, w2, seed + 99);
            if (v == 0) { copy(trained.psO, m.psO); copy(trained.psS, m.psS); copy(trained.psL, m.psL); } Random r = new Random(seed * 3 + 7); for (int st = 0; st < upd; st++) { m.psO.zeroGrad(); m.psS.zeroGrad(); for (int b = 0; b < 32; b++) { Tape.reset(); Tape.backward(m.t1Loss(m.trainable(w2.gen(r, 0, 1, 2)), r.nextInt(6))); } step(m.psO, 32, 1e-3); if (m.o.learned()) step(m.psS, 32, 1e-3); }
            res[v] = (m.accK(3, 200, 51, 0, false) + m.accK(4, 200, 52, 0, false)) / 2; } return res; }
    static void copy(ParamStore a, ParamStore b) { for (int i = 0; i < a.all().size(); i++) System.arraycopy(a.all().get(i).v, 0, b.all().get(i).v, 0, a.all().get(i).v.length); }

    /** identifiabilité (avant entraînement) : (1) chaque mot de code d'entraînement apparaît seul (K=1) avec des conséquences qui déterminent son effet de façon unique ; (2) code préfixe-libre ; (3) variantes retenues jamais dans le flux d'entraînement ; (4) paires ressemblantes d'effets différents. */
    static String identifiability(AbsWorld w, long seed) { Seg04 m = new Seg04(new Opt(), w, 1); Random r = new Random(seed); Map<Integer, Set<Integer>> eff = new HashMap<>(); int heldSeen = 0; for (int i = 0; i < 20000; i++) { AbsWorld.Ex e = m.trainable(w.gen(r, 0, 1, 4)); if (m.usesHeld(e)) heldSeen++; if (e.K == 1) { int x0 = r.nextInt(6); int c = AbsWorld.COMP[x0][prod(w, e)]; int ci = e.variantCode[0]; Set<Integer> s = eff.computeIfAbsent(ci, z -> new HashSet<>()); for (int g = 0; g < 6; g++) if (AbsWorld.COMP[x0][g] == c) s.add(g); } }
        int live = 0, unique = 0; for (int ci = 0; ci < w.lex.code.size(); ci++) { if (w.lex.motifOfCode.get(ci) < 0) continue; boolean held = false; for (int hm : HELD_MOTIFS) if (w.lex.variants.get(hm).size() > 1 && w.lex.variants.get(hm).get(1) == ci) held = true; if (held) continue; live++; Set<Integer> s = eff.get(ci); if (s != null && s.size() == 1 && s.contains(w.lex.effect[w.lex.motifOfCode.get(ci)])) unique++; }
        int look = 0; for (int[] lp : w.lex.lookalike) if (w.lex.effect[lp[0]] != w.lex.effect[lp[1]]) look++; int sol = 0; Random q = new Random(seed + 1); for (int i = 0; i < 2000; i++) { AbsWorld.Ex e = w.gen(q, 0, 1, 8); if (w.solve(e.tok) == e.answer) sol++; }
        return "IDENTIFIABILITE mots_entrainement=" + live + " effet_unique_par_observations_K1=" + unique + "/" + live + " variantes_retenues_dans_flux=" + heldSeen + " paires_ressemblantes_effets_differents=" + look + "/4 analyse_symbolique_prefixe_libre=" + sol + "/2000"; }

    static String f3(double x) { return String.format(Locale.US, "%.3f", x); }
    public static void main(String[] a) { if (a[0].equals("ident")) { for (int i = 1; i < a.length; i++) System.out.println("lex=" + a[i] + " " + identifiability(new AbsWorld(Long.parseLong(a[i])), 5)); return; }
        Opt o = new Opt(); o.arm = a[0]; long seed = Long.parseLong(a[1]); o.upd = Integer.parseInt(a[2]); for (int i = 3; i < a.length; i++) { String[] kv = a[i].split("="); switch (kv[0]) { case "lex": o.lex = Long.parseLong(kv[1]); break; case "wC": o.wC = Double.parseDouble(kv[1]); break; case "wT3": o.wT3 = Double.parseDouble(kv[1]); break; default: throw new IllegalArgumentException(kv[0]); } }
        AbsWorld w = new AbsWorld(o.lex); Seg04 m = new Seg04(o, w, seed); long t0 = System.currentTimeMillis(); System.out.println("SEG04 bras=" + o.arm + " init=" + seed + " monde(lex)=" + o.lex + " upd=" + o.upd + " params=" + (m.psO.count() + m.psS.count()));
        m.train(seed); long tr = (System.currentTimeMillis() - t0) / 1000; System.out.println("COUTS secs_entrainement=" + tr + " exemples_T1=" + m.t1Examples + " episodes_T3=" + m.t3Episodes + " requetes_env_supplementaires=" + m.envQueries);
        StringBuilder sb = new StringBuilder("ACC_K"); for (int K : new int[] { 1, 2, 3, 4, 6, 8 }) sb.append(" K").append(K).append("=").append(f3(m.accK(K, 200, 1000 + K, K >= 6 ? 2 : 0, false))); System.out.println(sb);
        System.out.println("COMPOSITIONS_INEDITES K3=" + f3(m.accK(3, 200, 31, 1, false)) + " | NOUVELLES_REALISATIONS(variantes retenues, sans adaptation) K1=" + f3(m.accK(1, 200, 61, 0, true)) + " K3=" + f3(m.accK(3, 200, 63, 0, true)));
        double[] b = m.bounds(3, 200, 503); System.out.println("FRONTIERES K=3 precision=" + f3(b[0]) + " rappel=" + f3(b[1]) + " F1=" + f3(b[2]) + " segments/vrais=" + f3(b[3]));
        double[] g = m.unitGeometry(120, 44); System.out.println("UNITES cos(meme_mot,contextes_differents)=" + f3(g[0]) + " cos(motifs_differents,meme_effet)=" + f3(g[1]) + " cos(effets_differents)=" + f3(g[2]) + " cos(ressemblants,effets_differents)=" + f3(g[3]));
        double[] su = m.substitution(200, 45); System.out.println("SUBSTITUTION meme_effet_prediction_inchangee=" + f3(su[0]) + " ressemblant_effet_different_correct=" + f3(su[1]));
        double[] tt = m.transferTasks(200, 46); System.out.println("TRANSFERT_TACHES T3_selection_sans_entrainement_T3=" + f3(tt[0]) + " T2_equivalence_derivee=" + f3(tt[1]));
        double[] nl = newLexicon(m, o.lex + 1000, 200, seed); System.out.println("NOUVEAU_LEXIQUE 200maj_K<=2 puis K3-4 : depuis_modele=" + f3(nl[0]) + " depuis_zero=" + f3(nl[1]));
        System.out.println("TOTAL_SECS " + (System.currentTimeMillis() - t0) / 1000); }
}
