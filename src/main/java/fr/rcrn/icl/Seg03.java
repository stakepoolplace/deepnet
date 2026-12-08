package fr.rcrn.icl;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — ABS-03 avec segmentation apprise (SEG-01). Entrée : LETTRES seules (sans BOS, type ni ANS), séquence continue de mots de code concaténés (AbsWorld).
 * Même opérateur de composition que Abs03 (Mlp(2D,128,D) + lnc, paramètres partagés), appliqué le long d'un balayage séquentiel sur les lettres :
 *   s_j = tanh(Wx·x_j + Ws·s_{j−1}) (s remis à zéro après une frontière) ; à une frontière : feuille = lnc(Mlp(s_j)) ; z ← Compose(z, feuille).
 * Conditions (cond) : A frontières exactes fournies (référence) ; B largeur fixe 3 ; C aléatoires (taux 0,3) ; N aucune (un seul segment) ;
 * D frontières statistiques (pic de surprise d'un modèle de lettres causal, sans étiquette) ; E frontières apprises par la perte de réponse, opérateur pré-entraîné sur A puis GELÉ ;
 * E2 comme E mais conjoint (rien de gelé) ; F frontières apprises, entraînement conjoint depuis zéro.
 * Segmentateur causal (look=0) : la frontière après la lettre j ne dépend que des lettres ≤ j ; look=1 : lettre suivante visible ; look=2 : moyenne de toutes les lettres visible (fuite d'avenir, ABLATION).
 * Aucune étiquette de frontière ni d'état intermédiaire n'est utilisée hors de la condition A et des évaluations (les métriques de frontière comparent à la vérité du générateur).
 */
public final class Seg03 {
    static final int D = AbsNet.D, H = 64, EM = 16, NLET = 13, START = 10;
    static Mat lnc(Mat x) { return AbsNet.lnc(x); }

    static final class Opt {
        String cond = "A"; int upd = 3000, pre = 1500, lm = 600, ktr = 4, batch = 32, look = 0, width = 3; double prate = 0.3, lam = 0; long lex = 17;
        static Opt parse(String cond, String[] a, int from) { Opt o = new Opt(); o.cond = cond; for (int i = from; i < a.length; i++) { String[] kv = a[i].split("="); switch (kv[0]) {
            case "pre": o.pre = Integer.parseInt(kv[1]); break; case "lm": o.lm = Integer.parseInt(kv[1]); break; case "ktr": o.ktr = Integer.parseInt(kv[1]); break;
            case "batch": o.batch = Integer.parseInt(kv[1]); break; case "look": o.look = Integer.parseInt(kv[1]); break; case "width": o.width = Integer.parseInt(kv[1]); break;
            case "prate": o.prate = Double.parseDouble(kv[1]); break; case "lex": o.lex = Long.parseLong(kv[1]); break; case "lam": o.lam = Double.parseDouble(kv[1]); break; default: throw new IllegalArgumentException(kv[0]); } } return o; }
        boolean learned() { return cond.equals("E") || cond.equals("E2") || cond.equals("F"); }
    }

    static final class Fwd { Mat logits, zFinal, pSum; boolean[] hard; double[] p; Map<Integer, double[]> leaf = new HashMap<>(); Fwd(int T) { hard = new boolean[T]; p = new double[T]; } }

    static final class M {
        final Opt o; final AbsWorld w; final ParamStore psO = new ParamStore(), psS = new ParamStore(), psL = new ParamStore();
        final Embedding let, zi, lemb; final Linear wx, ws, out, head, lwx, lws, lout; final Mlp leafM, cmp;
        final Mat onesD = Ops.constant(new double[][] { new double[D] }), onesH = Ops.constant(new double[][] { new double[H] });
        M(Opt o, AbsWorld w, long seed) { this.o = o; this.w = w; Random r = new Random(seed * 131 + 7);
            let = new Embedding(psO, "let", NLET, EM, r); zi = new Embedding(psO, "zi", 1, D, r); wx = new Linear(psO, "wx", EM, H, r); ws = new Linear(psO, "ws", H, H, r);
            leafM = new Mlp(psO, "leaf", H, 128, D, r); cmp = new Mlp(psO, "cmp", 2 * D, 128, D, r); out = new Linear(psO, "out", D, 6, r);
            head = new Linear(psS, "head", H + (o.look == 0 ? 0 : EM), 1, r);
            lemb = new Embedding(psL, "lemb", NLET, EM, r); lwx = new Linear(psL, "lwx", EM, H, r); lws = new Linear(psL, "lws", H, H, r); lout = new Linear(psL, "lout", H, AbsWorld.NL, r);
            Arrays.fill(onesD.v, 1.0); Arrays.fill(onesH.v, 1.0); }

        static int[] letters(AbsWorld.Ex e) { int T = e.n() - 3; int[] L = new int[T]; for (int j = 0; j < T; j++) L[j] = e.tok[j + 2]; return L; }
        static boolean[] trueB(AbsWorld.Ex e) { int T = e.n() - 3; boolean[] b = new boolean[T]; for (int j = 0; j < T; j++) b[j] = e.end[j + 2]; return b; }
        Mat zeroH() { return Ops.constant(new double[1][H]); }
        Mat compose(Mat a, Mat b) { return lnc(cmp.forward(Ops.concatCols(Arrays.asList(a, b)))); }

        /** Frontières fixes (conditions A, B, C, N, D), sans accès aux étiquettes hors A. */
        boolean[] fixedBounds(AbsWorld.Ex e, Random rr) { int[] L = letters(e); int T = L.length; boolean[] b = new boolean[T];
            switch (o.cond) { case "A": return trueB(e);
                case "B": for (int j = 0; j < T; j++) b[j] = (j + 1) % o.width == 0; break;
                case "C": for (int j = 0; j < T; j++) b[j] = rr.nextDouble() < o.prate; break;
                case "N": break;
                case "D": { double[] sur = surprisal(L); double mean = 0; for (int j = 1; j < T; j++) mean += sur[j]; mean /= Math.max(1, T - 1); for (int j = 1; j < T; j++) b[j - 1] = sur[j] > mean; break; }
                default: throw new IllegalStateException(o.cond); }
            b[T - 1] = true; return b; }

        /** Modèle de lettres causal (D) : surprise −log p(l_j | l_<j). */
        double[] surprisal(int[] L) { Tape.reset(); int T = L.length; double[] s = new double[T]; Mat st = zeroH(); int prev = START;
            for (int j = 0; j < T; j++) { st = Ops.tanh(Ops.add(lwx.forward(lemb.lookup(prev)), lws.forward(st))); Mat lg = lout.forward(st); double mx = -1e30; for (int k = 0; k < lg.c; k++) mx = Math.max(mx, lg.get(0, k)); double z = 0; for (int k = 0; k < lg.c; k++) z += Math.exp(lg.get(0, k) - mx); s[j] = -(lg.get(0, L[j]) - mx - Math.log(z)); prev = L[j]; }
            return s; }
        Mat lmLoss(AbsWorld.Ex e) { int[] L = letters(e); Mat st = zeroH(); int prev = START; List<Mat> rows = new ArrayList<>();
            for (int j = 0; j < L.length; j++) { st = Ops.tanh(Ops.add(lwx.forward(lemb.lookup(prev)), lws.forward(st))); rows.add(lout.forward(st)); prev = L[j]; }
            return Ops.crossEntropyRows(Ops.concatRows(rows), L); }

        Fwd run(AbsWorld.Ex e, Random rr, boolean collectLeaf) { int[] L = letters(e); int T = L.length; Fwd f = new Fwd(T); boolean learned = o.learned();
            boolean[] fx = learned ? null : fixedBounds(e, rr); boolean[] tb = collectLeaf ? trueB(e) : null; Tape.reset();
            Mat s = zeroH(), z = lnc(zi.lookup(0)); Mat mean = o.look == 2 ? Ops.meanRows(let.lookup(L)) : null;
            for (int j = 0; j < T; j++) { Mat x = let.lookup(L[j]); s = Ops.tanh(Ops.add(wx.forward(x), ws.forward(s))); boolean last = j == T - 1; Mat g = null; boolean hard;
                if (!learned) hard = fx[j]; else { Mat hin = s; if (o.look == 1) hin = Ops.concatCols(Arrays.asList(s, j + 1 < T ? let.lookup(L[j + 1]) : Ops.constant(new double[1][EM]))); else if (o.look == 2) hin = Ops.concatCols(Arrays.asList(s, mean));
                    Mat p = Ops.sigmoid(head.forward(hin)); f.p[j] = p.get(0, 0); if (!last) f.pSum = f.pSum == null ? p : Ops.add(f.pSum, p); hard = last || p.get(0, 0) > 0.5; if (!last) g = Ops.add(Ops.constant(new double[][] { { hard ? 1 : 0 } }), Ops.sub(p, p.detach())); }
                f.hard[j] = hard || last;
                Mat leaf = (hard || last || learned || (collectLeaf && tb[j])) ? lnc(leafM.forward(s)) : null;
                if (collectLeaf && tb[j]) { double[] v = new double[D]; for (int k = 0; k < D; k++) v[k] = leaf.get(0, k); f.leaf.put(j, v); }
                if (!learned) { if (hard || last) { z = compose(z, leaf); s = zeroH(); } }
                else { Mat c = compose(z, leaf); if (last) z = c; else { Mat gv = Ops.matmul(g, onesD), gs = Ops.matmul(g, onesH); z = Ops.add(z, Ops.mul(gv, Ops.sub(c, z))); s = Ops.sub(s, Ops.mul(gs, s)); } } }
            f.zFinal = z; f.logits = out.forward(z); return f; }
        int predict(AbsWorld.Ex e, Random rr) { Fwd f = run(e, rr, false); return argmax(f.logits); }
    }
    static int argmax(Mat m) { int b = 0; for (int j = 1; j < m.c; j++) if (m.get(0, j) > m.get(0, b)) b = j; return b; }

    // ------------------------------------------------------------------ entraînement
    static void step(ParamStore ps, int st, int batch, double lr) { ps.scaleGrad(1.0 / batch); ps.clipGlobalNorm(1.0); if (!ps.allFinite()) throw new IllegalStateException("non fini"); ps.adamStep(lr); }
    static double lrOf(int st) { return 1e-3 * Math.min(1.0, (st + 1) / 100.0); }

    static void trainLm(M m, AbsWorld w, long seed, int updates) { Random r = new Random(seed * 99991L + 3); for (int st = 0; st < updates; st++) { m.psL.zeroGrad(); for (int b = 0; b < m.o.batch; b++) { AbsWorld.Ex e = w.gen(r, 0, 1, m.o.ktr); Tape.reset(); Tape.backward(m.lmLoss(e)); } step(m.psL, st, m.o.batch, lrOf(st)); } }

    /** phase : 0 opérateur seul ; 1 segmentateur seul (opérateur gelé) ; 2 conjoint. */
    static void trainAnswer(M m, AbsWorld w, long seed, int updates, int phase, long streamSeed, Opt oo) { Random r = new Random(streamSeed), rr = new Random(streamSeed * 7 + 1);
        for (int st = 0; st < updates; st++) { m.psO.zeroGrad(); m.psS.zeroGrad(); for (int b = 0; b < oo.batch; b++) { AbsWorld.Ex e = w.gen(r, 0, 1, oo.ktr); Fwd f = m.run(e, rr, false); Mat l = Ops.crossEntropyRows(f.logits, new int[] { e.answer }); if (oo.lam > 0 && f.pSum != null && phase != 0) l = Ops.add(l, Ops.scale(f.pSum, oo.lam / f.p.length)); Tape.backward(l); }
            if (phase != 1) step(m.psO, st, oo.batch, lrOf(st)); if (phase != 0) step(m.psS, st, oo.batch, lrOf(st)); } }

    static void train(M m, AbsWorld w, long seed) { Opt o = m.o; String c = o.cond;
        if (c.equals("D")) trainLm(m, w, seed, o.lm);
        if (c.equals("E") || c.equals("E2")) { /* préentraînement de l'opérateur avec frontières exactes (privilégiées), dans le même modèle */ String save = o.cond; o.cond = "A"; trainAnswer(m, w, seed, o.pre, 0, seed * 104729L + 5, o); o.cond = save;
            trainAnswer(m, w, seed, o.upd - o.pre, c.equals("E") ? 1 : 2, seed * 104729L + 11, o); }
        else if (c.equals("F")) trainAnswer(m, w, seed, o.upd, 2, seed * 104729L + 5, o);
        else trainAnswer(m, w, seed, o.upd, 0, seed * 104729L + 5, o); }

    // ------------------------------------------------------------------ évaluations
    static double accK(M m, AbsWorld w, int K, int N, long seed, int mode) { Random r = new Random(seed), rr = new Random(seed + 17); int ok = 0; for (int i = 0; i < N; i++) { AbsWorld.Ex e = w.gen(r, mode, K, K); if (m.predict(e, rr) == e.answer) ok++; } return (double) ok / N; }
    /** [précision, rappel, F1, taux compatible-grossissement (aucune fausse frontière), segments prédits / vrais, exactitude si alignement exact, si grossissement, sinon, parts]. */
    static double[] boundaryStats(M m, AbsWorld w, int K, int N, long seed) { Random r = new Random(seed), rr = new Random(seed + 17); int tp = 0, fp = 0, fn = 0, coars = 0, nseg = 0, ntrue = 0; int[] okc = new int[3], nc = new int[3];
        for (int i = 0; i < N; i++) { AbsWorld.Ex e = w.gen(r, 0, K, K); Fwd f = m.run(e, rr, false); boolean[] tb = M.trueB(e); int T = tb.length; int a = 0, b = 0, c = 0; for (int j = 0; j < T - 1; j++) { if (f.hard[j] && tb[j]) a++; else if (f.hard[j]) b++; else if (tb[j]) c++; }
            tp += a; fp += b; fn += c; if (b == 0) coars++; for (int j = 0; j < T; j++) { if (f.hard[j]) nseg++; if (tb[j]) ntrue++; } int cls = (b == 0 && c == 0) ? 0 : (b == 0 ? 1 : 2); nc[cls]++; if (argmax(f.logits) == e.answer) okc[cls]++; }
        double P = tp + fp == 0 ? Double.NaN : (double) tp / (tp + fp), R = tp + fn == 0 ? Double.NaN : (double) tp / (tp + fn); double F = (tp + fp + fn == 0) ? 1.0 : 2.0 * tp / (2.0 * tp + fp + fn);
        return new double[] { P, R, F, (double) coars / N, (double) nseg / ntrue, nc[0] == 0 ? Double.NaN : (double) okc[0] / nc[0], nc[1] == 0 ? Double.NaN : (double) okc[1] / nc[1], nc[2] == 0 ? Double.NaN : (double) okc[2] / nc[2], (double) nc[0] / N, (double) nc[1] / N, (double) nc[2] / N }; }
    static double[] swapCF(M m, AbsWorld w, int K, int N, long seed) { Random r = new Random(seed), rr = new Random(seed + 17); int n = 0, follow = 0, inert = 0, tries = 0; while (n < N && tries++ < 20 * N) { AbsWorld.Ex e = w.gen(r, 0, K, K); int i = r.nextInt(K - 1); if (e.motifs[i] == e.motifs[i + 1]) continue; int[] ms = e.motifs.clone(); int t = ms[i]; ms[i] = ms[i + 1]; ms[i + 1] = t; int[] vc = new int[K]; for (int k = 0; k < K; k++) vc[k] = r.nextInt(2); AbsWorld.Ex f = w.render(e.type, ms, vc); if (f.hasHeld || f.answer == e.answer) continue; n++; int p = m.predict(f, rr); if (p == f.answer) follow++; else if (p == e.answer) inert++; } return new double[] { n, (double) follow / Math.max(1, n), (double) inert / Math.max(1, n) }; }
    /** même séquence de motifs, autres variantes (mots de code) : la prédiction doit être inchangée (invariance à la variation superficielle). */
    static double variantInv(M m, AbsWorld w, int K, int N, long seed) { Random r = new Random(seed), rr = new Random(seed + 17); int same = 0, ok = 0; for (int i = 0; i < N; i++) { AbsWorld.Ex e = w.gen(r, 0, K, K); AbsWorld.Ex f = w.reVariant(e, r); if (m.predict(e, rr) == m.predict(f, rr)) same++; if (m.predict(f, rr) == f.answer) ok++; } return (double) same / N; }
    /** remplace un motif par un autre d'effet identique : prédiction inchangée (substituabilité fonctionnelle). */
    static double[] equivMotif(M m, AbsWorld w, int K, int N, long seed) { Random r = new Random(seed), rr = new Random(seed + 17); int n = 0, same = 0, ok = 0; while (n < N) { AbsWorld.Ex e = w.gen(r, 0, K, K); int i = r.nextInt(K); int cand = -1; for (int t = 0; t < 40 && cand < 0; t++) { int c = r.nextInt(AbsWorld.NM); if (c != e.motifs[i] && w.lex.effect[c] == w.lex.effect[e.motifs[i]]) cand = c; } if (cand < 0) continue; int[] ms = e.motifs.clone(); ms[i] = cand; int[] vc = new int[K]; for (int k = 0; k < K; k++) vc[k] = r.nextInt(2); AbsWorld.Ex f = w.render(e.type, ms, vc); if (f.hasHeld) continue; n++; int pe = m.predict(e, rr), pf = m.predict(f, rr); if (pe == pf) same++; if (pf == f.answer) ok++; } return new double[] { (double) same / N, (double) ok / N }; }
    /** sonde linéaire a posteriori sur les feuilles aux frontières VRAIES (représentation du segment ; entrée détachée). */
    static double[] probeFit(M m, AbsWorld w, long seed) { Random r = new Random(seed * 3 + 1), rr = new Random(seed + 17); List<double[]> X = new ArrayList<>(); List<Integer> Y = new ArrayList<>(); List<double[]> Xt = new ArrayList<>(); List<Integer> Yt = new ArrayList<>();
        for (int i = 0; i < 2000; i++) { AbsWorld.Ex e = w.gen(r, 0, 1, 4); Fwd f = m.run(e, rr, true); boolean[] tb = M.trueB(e); int k = 0; for (int j = 0; j < tb.length; j++) if (tb[j]) { double[] v = f.leaf.get(j); if (v != null) { (i < 1500 ? X : Xt).add(v); (i < 1500 ? Y : Yt).add(w.lex.effect[e.motifs[k]]); } k++; } }
        ParamStore ps = new ParamStore(); Linear pr = new Linear(ps, "probe", D, 6, new Random(seed)); double[][] xa = X.toArray(new double[0][]); int[] ya = Y.stream().mapToInt(Integer::intValue).toArray();
        for (int it = 0; it < 400; it++) { ps.zeroGrad(); Tape.reset(); Mat l = Ops.crossEntropyRows(pr.forward(Ops.constant(xa)), ya); Tape.backward(l); ps.clipGlobalNorm(5.0); ps.adamStep(1e-2); }
        int ok = 0; Tape.reset(); Mat lg = pr.forward(Ops.constant(Xt.toArray(new double[0][]))); for (int i = 0; i < Yt.size(); i++) { int b = 0; for (int c = 1; c < 6; c++) if (lg.get(i, c) > lg.get(i, b)) b = c; if (b == Yt.get(i)) ok++; } return new double[] { (double) ok / Math.max(1, Yt.size()), Yt.size() }; }


    /** Représentation du segment indépendante du contexte : feuille du MÊME mot de code (aux frontières vraies) après deux préfixes différents ; cos moyen, contre deux mots différents de même effet et d'effets différents. Distingue une unité (locale) d'un état courant (qui contient le préfixe). */
    static double[] leafContext(M m, AbsWorld w, int N, long seed) { Random r = new Random(seed), rr = new Random(seed + 17); double sSame = 0, sEq = 0, sDf = 0; int nS = 0, nE = 0, nD = 0;
        for (int it = 0; it < 30 * N && (nS < N || nE < N || nD < N); it++) { int a = r.nextInt(AbsWorld.NM), b = r.nextInt(AbsWorld.NM), c = r.nextInt(AbsWorld.NM), x = r.nextInt(AbsWorld.NM), y = r.nextInt(AbsWorld.NM);
            double[] v1 = leafOf(m, w, new int[] { a, x }, rr), v2 = leafOf(m, w, new int[] { b, c, x }, rr); if (v1 != null && v2 != null && nS < N) { sSame += cos(v1, v2); nS++; }
            if (x == y) continue; double[] v3 = leafOf(m, w, new int[] { b, c, y }, rr); if (v1 == null || v3 == null) continue; boolean eq = w.lex.effect[x] == w.lex.effect[y]; if (eq && nE < N) { sEq += cos(v1, v3); nE++; } else if (!eq && nD < N) { sDf += cos(v1, v3); nD++; } }
        return new double[] { sSame / Math.max(1, nS), sEq / Math.max(1, nE), sDf / Math.max(1, nD) }; }
    static double[] leafOf(M m, AbsWorld w, int[] ms, Random rr) { int[] vc = new int[ms.length]; AbsWorld.Ex e = w.render(0, ms, vc); Fwd f = m.run(e, rr, true); boolean[] tb = M.trueB(e); return f.leaf.get(tb.length - 1); }
    static double cos(double[] a, double[] b) { double d = 0, na = 0, nb = 0; for (int i = 0; i < a.length; i++) { d += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; } return d / Math.sqrt(na * nb + 1e-12); }

    static String f3(double x) { return String.format(Locale.US, "%.3f", x); }

    public static void main(String[] a) throws Exception { String cond = a[0]; long seed = Long.parseLong(a[1]); Opt o = Opt.parse(cond, a, 3); o.upd = Integer.parseInt(a[2]); AbsWorld w = new AbsWorld(o.lex); M m = new M(o, w, seed); long t0 = System.currentTimeMillis();
        System.out.println("COND " + cond + " seed=" + seed + " upd=" + o.upd + " pre=" + o.pre + " look=" + o.look + " lex=" + o.lex + " lam=" + o.lam + " params=" + (m.psO.count() + (o.learned() ? m.psS.count() : 0)));
        train(m, w, seed); System.out.println("TRAIN_SECS " + (System.currentTimeMillis() - t0) / 1000);
        int[] Ks = { 1, 2, 3, 4, 5, 6, 8 }; StringBuilder sb = new StringBuilder("ACC_K"); for (int K : Ks) sb.append(" K").append(K).append("=").append(f3(accK(m, w, K, 200, 1000 + K, K >= 6 ? 2 : 0))).append(K <= 4 ? "(vu)" : "(inedit)"); System.out.println(sb);
        System.out.println("COMP_RETENUES K3=" + f3(accK(m, w, 3, 200, 31, 1)) + " K4=" + f3(accK(m, w, 4, 200, 32, 1)) + " LOOK K3=" + f3(accK(m, w, 3, 200, 33, 3)));
        for (int K : new int[] { 2, 3, 4, 6 }) { double[] b = boundaryStats(m, w, K, 200, 500 + K); System.out.println(String.format(Locale.US, "FRONTIERES K=%d precision=%.3f rappel=%.3f F1=%.3f compatible_grossissement=%.3f segments_pred/vrais=%.2f acc_aligne=%.3f acc_grossi=%.3f acc_autre=%.3f parts(aligne,grossi,autre)=%.2f,%.2f,%.2f", K, b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10]).replace("NaN", "nan")); }
        double[] sc = swapCF(m, w, 4, 200, 41); System.out.println(String.format(Locale.US, "PERMUTATION_ADJACENTE K=4 n=%d suit_nouvelle_reponse=%.3f inertie=%.3f", (int) sc[0], sc[1], sc[2]));
        System.out.println("INVARIANCE_VARIANTE K=3 meme_prediction=" + f3(variantInv(m, w, 3, 200, 42)));
        double[] em = equivMotif(m, w, 3, 200, 43); System.out.println("SUBSTITUABILITE_MOTIF K=3 meme_prediction=" + f3(em[0]) + " exactitude=" + f3(em[1]));
        double[] pf = probeFit(m, w, seed); System.out.println("PROBE_IDENTITE_FONCTIONNELLE=" + f3(pf[0]) + " (n_test=" + (int) pf[1] + ")");
        double[] lc = leafContext(m, w, 150, 44); System.out.println(String.format(Locale.US, "FEUILLE_CONTEXTE cos(meme_mot,prefixes_differents)=%.3f cos(mots_differents,meme_effet)=%.3f cos(effets_differents)=%.3f", lc[0], lc[1], lc[2]));
        System.out.println("TOTAL_SECS " + (System.currentTimeMillis() - t0) / 1000); }
}
