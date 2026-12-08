package fr.rcrn.icl;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — ABS-01 P3 : opérateur neuronal de composition réutilisable sur l'instrument S3 (AbsWorld).
 * Entrée : suite de segments déjà délimités (identité du mot de code ; segmentation FOURNIE, comme H6) — la perception des lettres n'est pas testée ici.
 * Architectures : FLAT (transformeur causal sur segments, référence non récursive), SHARED (repli gauche z_k = Compose(z_{k-1}, g(c_k)), paramètres partagés),
 * INDEP (un module de composition par étape), TREE (réduction binaire équilibrée, même opérateur partagé).
 * Options (cle=valeur) : sup=final|inter|fade, wi=poids, cur=none|len, org=D4|D0..D3, ktr=longueur max d'entraînement, enc=learned|exact (ORACLE),
 * tf=1 (ORACLE : état précédent exact fourni à chaque pas), clos=1 (ORACLE : cible vectorielle exacte de fermeture), batch.
 * La table de composition de S3 n'est jamais dans le modèle autonome (COMP n'est utilisé que pour fabriquer des cibles privilégiées et pour les références).
 */
public final class Abs03 {
    static final int D = AbsNet.D;
    static final double[][] EFF = new double[6][D];
    static { for (int i = 0; i < 6; i++) EFF[i][i] = 4.0; }
    static Mat lnc(Mat x) { return AbsNet.lnc(x); }

    static final class Opt {
        String sup = "final", cur = "none", org = "D4", enc = "learned", shape = "bal"; double wi = 1.0; int ktr = 4, batch = 32; long lex = 17; boolean tf, clos;
        static Opt parse(String[] a, int from) { Opt o = new Opt(); for (int i = from; i < a.length; i++) { String[] kv = a[i].split("="); switch (kv[0]) {
            case "sup": o.sup = kv[1]; break; case "wi": o.wi = Double.parseDouble(kv[1]); break; case "cur": o.cur = kv[1]; break; case "org": o.org = kv[1]; break;
            case "ktr": o.ktr = Integer.parseInt(kv[1]); break; case "enc": o.enc = kv[1]; break; case "tf": o.tf = kv[1].equals("1"); break; case "clos": o.clos = kv[1].equals("1"); break;
            case "batch": o.batch = Integer.parseInt(kv[1]); break; case "lex": o.lex = Long.parseLong(kv[1]); break; case "shape": o.shape = kv[1]; break; default: throw new IllegalArgumentException(kv[0]); } } return o; }
        boolean exact() { return enc.equals("exact"); } boolean letters() { return enc.equals("letters"); }
    }

    static final class Node { Mat z; int eff; }
    static final class Res { Mat finalLogits; List<Mat> interLogits = new ArrayList<>(); List<Integer> interTarget = new ArrayList<>(); List<Mat> interZ = new ArrayList<>(); Mat zFinal; Mat leaf0; }

    static final class M {
        final String arch; final Opt o; final AbsWorld w; final ParamStore ps = new ParamStore(); final Embedding enc, pos, let; final Mlp lenc; final Mlp cmp; final Mlp[] cmpI; final Linear out, probe; final AbsNet.CBlk[] blk;
        static final int NSTEP = 9;
        M(String arch, Opt o, AbsWorld w, long seed) { this.arch = arch; this.o = o; this.w = w; Random r = new Random(seed * 131 + 7);
            enc = new Embedding(ps, "enc", w.lex.code.size(), D, r); pos = new Embedding(ps, "pos", 16, D, r); let = new Embedding(ps, "let", AbsWorld.NL + 1, 16, r); lenc = new Mlp(ps, "lenc", 5 * 16, 128, D, r); out = new Linear(ps, "out", D, 6, r); probe = new Linear(ps, "probe", D, 6, r);
            cmp = new Mlp(ps, "cmp", 2 * D, 128, D, r); cmpI = new Mlp[NSTEP]; for (int i = 0; i < NSTEP; i++) cmpI[i] = arch.equals("INDEP") ? new Mlp(ps, "cmp" + i, 2 * D, 128, D, r) : null;
            if (arch.equals("FLAT")) { blk = new AbsNet.CBlk[2]; for (int i = 0; i < 2; i++) blk[i] = new AbsNet.CBlk(ps, "b" + i, 128, r); } else blk = null; }
        Mat leaf(AbsWorld.Ex e, int k) { if (o.enc.equals("letters")) return lnc(lenc.forward(letters(e.variantCode[k]))); if (o.exact()) return lnc(Ops.constant(new double[][] { EFF[w.lex.effect[e.motifs[k]]] })); return lnc(enc.lookup(e.variantCode[k])); }
        /** Segment encodé à partir de ses LETTRES (segmentation fournie, identité du mot de code NON fournie) : 5 positions, rembourrage PAD = NL. */
        Mat letters(int codeId) { int[] cw = w.lex.code.get(codeId); int[] ids = new int[5]; Arrays.fill(ids, AbsWorld.NL); for (int i = 0; i < Math.min(5, cw.length); i++) ids[i] = cw[i]; return Ops.reshape(let.lookup(ids), 1, 5 * 16); }
        Mat compose(Mat a, Mat b, int step) { Mlp m = arch.equals("INDEP") ? cmpI[Math.min(step, NSTEP - 1)] : cmp; return lnc(m.forward(Ops.concatCols(Arrays.asList(a, b)))); }
        Res forward(AbsWorld.Ex e, boolean tfOn) { Res r = new Res(); int K = e.K;
            if (arch.equals("FLAT")) { int[] ids = new int[K]; for (int k = 0; k < K; k++) ids[k] = e.variantCode[k]; Mat x = Ops.add(enc.lookup(ids), pos.lookup(RelComp2.range(K))); double[][] mk = AbsNet.causal(K); for (AbsNet.CBlk b : blk) x = b.fwd(x, mk);
                Mat lg = out.forward(x); for (int k = 0; k < K - 1; k++) { r.interLogits.add(Ops.sliceRows(lg, k, k + 1)); r.interTarget.add(e.state[k]); } r.finalLogits = Ops.sliceRows(lg, K - 1, K); r.leaf0 = Ops.sliceRows(enc.lookup(ids), 0, 1); return r; }
            if (arch.equals("TREE")) { List<Node> cur = new ArrayList<>(); for (int k = 0; k < K; k++) { Node n = new Node(); n.z = leaf(e, k); n.eff = w.lex.effect[e.motifs[k]]; cur.add(n); } r.leaf0 = cur.get(0).z; int lvl = 0;
                while (cur.size() > 1) { List<Node> nx = new ArrayList<>(); for (int i = 0; i < cur.size(); i += 2) { if (i + 1 < cur.size()) { Node n = new Node(); n.z = compose(cur.get(i).z, cur.get(i + 1).z, lvl); n.eff = AbsWorld.COMP[cur.get(i).eff][cur.get(i + 1).eff]; nx.add(n); if (cur.size() > 2 || nx.size() > 1 || true) { r.interLogits.add(out.forward(n.z)); r.interTarget.add(n.eff); r.interZ.add(n.z); } } else nx.add(cur.get(i)); } cur = nx; lvl++; }
                r.zFinal = cur.get(0).z; r.finalLogits = out.forward(r.zFinal); if (!r.interLogits.isEmpty()) { r.interLogits.remove(r.interLogits.size() - 1); r.interTarget.remove(r.interTarget.size() - 1); r.interZ.remove(r.interZ.size() - 1); } return r; }
            Mat z = leaf(e, 0); r.leaf0 = z; List<Mat> zs = new ArrayList<>(); zs.add(z);
            for (int k = 1; k < K; k++) { Mat prev = tfOn ? lnc(Ops.constant(new double[][] { EFF[e.state[k - 1]] })) : z; Mat nz = compose(prev, leaf(e, k), k - 1); if (tfOn) { r.interLogits.add(out.forward(nz)); r.interTarget.add(e.state[k]); r.interZ.add(nz); } z = tfOn ? compose(zs.get(k - 1), leaf(e, k), k - 1) : nz; zs.add(z); if (!tfOn && k < K - 1) { r.interLogits.add(out.forward(z)); r.interTarget.add(e.state[k]); r.interZ.add(z); } }
            if (K >= 1 && !tfOn && K > 1) { /* intermédiaire du premier segment */ r.interLogits.add(0, out.forward(zs.get(0))); r.interTarget.add(0, e.state[0]); r.interZ.add(0, zs.get(0)); }
            else if (!tfOn && K == 1) { }
            r.zFinal = z; r.finalLogits = out.forward(z); if (tfOn && K > 1) { r.finalLogits = r.interLogits.get(r.interLogits.size() - 1); } return r; }
        /** Exactitude de l'identité fonctionnelle du segment k (sonde linéaire, entrée détachée). */
        Mat probeLoss(AbsWorld.Ex e) { if (o.letters()) { int K = e.K; int[] t = new int[K]; List<Mat> rows = new ArrayList<>(); for (int k = 0; k < K; k++) { t[k] = w.lex.effect[e.motifs[k]]; rows.add(leaf(e, k).detach()); } return Ops.crossEntropyRows(probe.forward(Ops.concatRows(rows)), t); } int K = e.K; int[] ids = new int[K]; int[] t = new int[K]; for (int k = 0; k < K; k++) { ids[k] = e.variantCode[k]; t[k] = w.lex.effect[e.motifs[k]]; } return Ops.crossEntropyRows(probe.forward(enc.lookup(ids).detach()), t); }
        int predict(AbsWorld.Ex e) { Tape.reset(); Res r = forward(e, false); return argmax(r.finalLogits); }
    }
    static int argmax(Mat m) { int b = 0; for (int j = 1; j < m.c; j++) if (m.get(0, j) > m.get(0, b)) b = j; return b; }

    static double wInter(Opt o, double frac) { switch (o.sup) { case "inter": return o.wi; case "fade": return o.wi * Math.max(0, 1 - frac / 0.6); default: return 0; } }

    static Mat loss(M m, AbsWorld.Ex e, double wI) {
        Res r = m.forward(e, m.o.tf); Mat l = m.o.tf && e.K > 1 ? null : Ops.crossEntropyRows(r.finalLogits, new int[] { e.answer });
        if (m.o.tf) { // perte de pas : toutes les sorties à entrée exacte
            if (r.interLogits.isEmpty()) return Ops.crossEntropyRows(r.finalLogits, new int[] { e.answer }); int n = r.interLogits.size(); int[] t = new int[n]; for (int i = 0; i < n; i++) t[i] = r.interTarget.get(i); return Ops.crossEntropyRows(Ops.concatRows(r.interLogits), t); }
        if (wI > 0 && !r.interLogits.isEmpty()) { int n = r.interLogits.size(); int[] t = new int[n]; for (int i = 0; i < n; i++) t[i] = r.interTarget.get(i); l = Ops.add(l, Ops.scale(Ops.crossEntropyRows(Ops.concatRows(r.interLogits), t), wI)); }
        if (m.o.clos && !r.interZ.isEmpty()) { for (int i = 0; i < r.interZ.size(); i++) l = Ops.add(l, Ops.scale(Ops.mse(r.interZ.get(i), lnc(Ops.constant(new double[][] { EFF[r.interTarget.get(i)] }))), 0.5)); }
        if (!m.o.exact()) l = Ops.add(l, Ops.scale(m.probeLoss(e), 0.3));
        return l; }

    static void train(M m, AbsWorld w, long seed, int updates) { Opt o = m.o; Random r = new Random(seed * 104729L + 5); List<AbsWorld.Ex> stream = null;
        if (!o.org.equals("D4")) { List<AbsWorld.Unit> pool = new ArrayList<>(); Random pr = new Random(seed * 31 + 1); int n = updates * o.batch / 3; for (int i = 0; i < n; i++) pool.add(w.unit(pr, 1, o.ktr)); stream = AbsWorld.organize(pool, o.org, new Random(seed * 17 + 2)); }
        for (int st = 0; st < updates; st++) { m.ps.zeroGrad(); double fr = (double) st / updates, lr = 1e-3 * Math.min(1.0, (st + 1) / 100.0), wI = wInter(o, fr);
            int kmax = o.cur.equals("len") ? Math.min(o.ktr, 1 + (int) (fr * o.ktr)) : o.ktr;
            for (int b = 0; b < o.batch; b++) { AbsWorld.Ex e = stream != null ? stream.get((st * o.batch + b) % stream.size()) : w.gen(r, 0, 1, kmax); Tape.reset(); Mat l = (m.arch.equals("TREE") && o.shape.equals("rand")) ? Ops.add(Ops.crossEntropyRows(m.out.forward(randTree(m, e, r)), new int[] { e.answer }), o.exact() ? Ops.constant(new double[1][1]) : Ops.scale(m.probeLoss(e), 0.3)) : loss(m, e, wI); Tape.backward(l); }
            m.ps.scaleGrad(1.0 / o.batch); m.ps.clipGlobalNorm(1.0); if (!m.ps.allFinite()) throw new IllegalStateException("non fini"); m.ps.adamStep(lr); } }

    // ------------------------------------------------------------------ évaluations
    static double accK(M m, AbsWorld w, int K, int N, long seed, int mode) { Random r = new Random(seed); int ok = 0; for (int i = 0; i < N; i++) { AbsWorld.Ex e = w.gen(r, mode, K, K); if (m.predict(e) == e.answer) ok++; } return (double) ok / N; }
    /** exactitude de l'état intermédiaire k (repli libre) moyennée sur les préfixes k < K−1. */
    static double[] stepAcc(M m, AbsWorld w, int K, int N, long seed) { Random r = new Random(seed); int[] ok = new int[K]; for (int i = 0; i < N; i++) { AbsWorld.Ex e = w.gen(r, 0, K, K); Tape.reset(); Res res = m.forward(e, false); if (m.arch.equals("TREE")) continue; for (int k = 0; k < res.interLogits.size(); k++) if (argmax(res.interLogits.get(k)) == res.interTarget.get(k)) ok[k]++; } double[] a = new double[K]; for (int k = 0; k < K; k++) a[k] = (double) ok[k] / N; return a; }
    static double[] swapCF(M m, AbsWorld w, int K, int N, long seed) { Random r = new Random(seed); int n = 0, follow = 0, inert = 0, tries = 0; while (n < N && tries++ < 20 * N) { AbsWorld.Ex e = w.gen(r, 0, K, K); int i = r.nextInt(K - 1); if (e.motifs[i] == e.motifs[i + 1]) continue; int[] ms = e.motifs.clone(); int t = ms[i]; ms[i] = ms[i + 1]; ms[i + 1] = t; int[] vc = new int[K]; for (int k = 0; k < K; k++) vc[k] = r.nextInt(2); AbsWorld.Ex f = w.render(e.type, ms, vc); if (f.hasHeld || f.answer == e.answer) continue; n++; int p = m.predict(f); if (p == f.answer) follow++; else if (p == e.answer) inert++; } return new double[] { n, (double) follow / Math.max(1, n), (double) inert / Math.max(1, n) }; }
    static double[] equivMotif(M m, AbsWorld w, int K, int N, long seed) { Random r = new Random(seed); int n = 0, same = 0, ok = 0; while (n < N) { AbsWorld.Ex e = w.gen(r, 0, K, K); int i = r.nextInt(K); int cand = -1; for (int t = 0; t < 40 && cand < 0; t++) { int c = r.nextInt(AbsWorld.NM); if (c != e.motifs[i] && w.lex.effect[c] == w.lex.effect[e.motifs[i]]) cand = c; } if (cand < 0) continue; int[] ms = e.motifs.clone(); ms[i] = cand; int[] vc = new int[K]; for (int k = 0; k < K; k++) vc[k] = r.nextInt(2); AbsWorld.Ex f = w.render(e.type, ms, vc); if (f.hasHeld) continue; n++; int pe = m.predict(e), pf = m.predict(f); if (pe == pf) same++; if (pf == f.answer) ok++; } return new double[] { (double) same / N, (double) ok / N }; }
    /** remplace une paire adjacente (a,b) par (c,d) de même produit, motifs différents. */
    static double[] equivComposition(M m, AbsWorld w, int K, int N, long seed) { Random r = new Random(seed); int n = 0, same = 0, ok = 0, tries = 0; while (n < N && tries++ < 50 * N) { AbsWorld.Ex e = w.gen(r, 0, K, K); int i = r.nextInt(K - 1); int pa = AbsWorld.COMP[w.lex.effect[e.motifs[i]]][w.lex.effect[e.motifs[i + 1]]]; int c = r.nextInt(AbsWorld.NM), d = r.nextInt(AbsWorld.NM); if ((c == e.motifs[i] && d == e.motifs[i + 1]) || AbsWorld.COMP[w.lex.effect[c]][w.lex.effect[d]] != pa) continue; int[] ms = e.motifs.clone(); ms[i] = c; ms[i + 1] = d; int[] vc = new int[K]; for (int k = 0; k < K; k++) vc[k] = r.nextInt(2); AbsWorld.Ex f = w.render(e.type, ms, vc); if (f.hasHeld) continue; n++; if (m.predict(e) == m.predict(f)) same++; if (m.predict(f) == f.answer) ok++; } return new double[] { n, (double) same / Math.max(1, n), (double) ok / Math.max(1, n) }; }
    /** cosinus entre z(a∘b) et z(c∘d) de même produit, contre produits différents (K=2, arch récursives). */
    static double[] zCosine(M m, AbsWorld w, int N, long seed) { Random r = new Random(seed); double sEq = 0, sDf = 0; int nEq = 0, nDf = 0; for (int it = 0; it < 20 * N && (nEq < N || nDf < N); it++) { int a = r.nextInt(AbsWorld.NM), b = r.nextInt(AbsWorld.NM), c = r.nextInt(AbsWorld.NM), d = r.nextInt(AbsWorld.NM); if (a == c && b == d) continue; boolean eq = AbsWorld.COMP[w.lex.effect[a]][w.lex.effect[b]] == AbsWorld.COMP[w.lex.effect[c]][w.lex.effect[d]]; if (eq ? nEq >= N : nDf >= N) continue;
            AbsWorld.Ex e1 = w.render(0, new int[] { a, b }, new int[] { 0, 0 }), e2 = w.render(0, new int[] { c, d }, new int[] { 0, 0 }); Tape.reset(); Mat zz1 = m.forward(e1, false).zFinal, zz2 = m.forward(e2, false).zFinal; double[] z1 = new double[D], z2 = new double[D]; for (int k = 0; k < D; k++) { z1[k] = zz1.get(0, k); z2[k] = zz2.get(0, k); } double dot = 0, n1 = 0, n2 = 0; for (int k = 0; k < D; k++) { dot += z1[k] * z2[k]; n1 += z1[k] * z1[k]; n2 += z2[k] * z2[k]; } double cs = dot / Math.sqrt(n1 * n2 + 1e-12); if (eq) { sEq += cs; nEq++; } else { sDf += cs; nDf++; } }
        return new double[] { sEq / Math.max(1, nEq), sDf / Math.max(1, nDf) }; }
    static double probeAcc(M m, AbsWorld w, long seed) { if (m.o.exact()) return Double.NaN; if (m.o.letters()) { Random r = new Random(seed); int ok = 0; for (int i = 0; i < 300; i++) { AbsWorld.Ex e = w.gen(r, 0, 1, 1); Tape.reset(); if (argmax(m.probe.forward(m.leaf(e, 0))) == w.lex.effect[e.motifs[0]]) ok++; } return ok / 300.0; } Random r = new Random(seed); int ok = 0, n = 0; for (int i = 0; i < 300; i++) { AbsWorld.Ex e = w.gen(r, 0, 1, 1); Tape.reset(); Mat lg = m.probe.forward(m.enc.lookup(e.variantCode[0])); if (argmax(lg) == w.lex.effect[e.motifs[0]]) ok++; n++; } return (double) ok / n; }


    /** Interventions sur la représentation (repli gauche) : préfixe de 3 motifs, suffixe de 2. Transplant du z du préfixe par celui d'un donneur de MÊME produit (équivalence), de produit DIFFÉRENT (le modèle doit suivre le donneur), et neutralisation (z nul). */
    static double[] interventions(M m, AbsWorld w, int N, long seed) { if (!(m.arch.equals("SHARED") || m.arch.equals("INDEP"))) return null; Random r = new Random(seed); int eqOk = 0, dfFollow = 0, dfIn = 0, zeroOk = 0, base = 0, n = 0;
        while (n < N) { AbsWorld.Ex e = w.gen(r, 0, 5, 5); AbsWorld.Ex d = w.gen(r, 0, 3, 3); int pe = e.state[2], pd = d.state[2]; boolean same = pe == pd; boolean sameMotifs = Arrays.equals(Arrays.copyOf(e.motifs, 3), d.motifs); if (same && sameMotifs) continue; int tgtEq = e.answer; int sufEff = 0; /* produit du suffixe */ int s = 0; for (int k = 3; k < 5; k++) s = AbsWorld.COMP[s][w.lex.effect[e.motifs[k]]]; int tgtDonor = AbsWorld.COMP[pd][s];
            Tape.reset(); Res re = m.forward(e, false); Mat zPre = re.interZ.get(2); Tape.reset(); Res rd = m.forward(d, false); Mat zDon = rd.zFinal;
            // transplant : refaire la suite avec zDon (même graphe, les deux z sont recalculés dans le même contexte de Tape)
            Tape.reset(); Mat zD = m.forward(d, false).zFinal; Mat z = zD; for (int k = 3; k < 5; k++) z = m.compose(z, m.leaf(e, k), k - 1); int pr = argmax(m.out.forward(z));
            if (same) { n++; if (pr == tgtEq) eqOk++; } else { dfIn++; if (pr == tgtDonor) dfFollow++; if (pr == e.answer) base++; n++; }
            Tape.reset(); Mat zz = Ops.constant(new double[1][D]); for (int k = 3; k < 5; k++) zz = m.compose(zz, m.leaf(e, k), k - 1); if (argmax(m.out.forward(zz)) == e.answer) zeroOk++; }
        int nEq = n - dfIn; return new double[] { nEq, nEq == 0 ? Double.NaN : (double) eqOk / nEq, dfIn, dfIn == 0 ? Double.NaN : (double) dfFollow / dfIn, dfIn == 0 ? Double.NaN : (double) base / dfIn, (double) zeroOk / n }; }


    /** Le résultat d'une composition peut-il servir d'UNITÉ (2e argument de l'opérateur) ? z(préfixe K=2) ∘ z(a∘b) injecté à la place d'une feuille. Contrôle : feuille primitive c d'effet = produit(a∘b). Retourne [injection, contrôle_primitive, n]. */
    static double[] leafInjection(M m, AbsWorld w, int N, long seed) { if (!(m.arch.equals("SHARED") || m.arch.equals("TREE"))) return null; Random r = new Random(seed); int ok = 0, okc = 0, n = 0, tries = 0;
        while (n < N && tries++ < 50 * N) { int p1 = r.nextInt(AbsWorld.NM), p2 = r.nextInt(AbsWorld.NM), a = r.nextInt(AbsWorld.NM), b = r.nextInt(AbsWorld.NM); int pab = AbsWorld.COMP[w.lex.effect[a]][w.lex.effect[b]]; int c = -1; for (int t = 0; t < 60 && c < 0; t++) { int q = r.nextInt(AbsWorld.NM); if (w.lex.effect[q] == pab) c = q; } if (c < 0) continue;
            int sp = AbsWorld.COMP[w.lex.effect[p1]][w.lex.effect[p2]]; int tgt = AbsWorld.COMP[sp][pab];
            AbsWorld.Ex eP = w.render(0, new int[] { p1, p2 }, new int[] { 0, 0 }), eAB = w.render(0, new int[] { a, b }, new int[] { 0, 0 }), eC = w.render(0, new int[] { c }, new int[] { 0 });
            Tape.reset(); Mat zP = m.forward(eP, false).zFinal, zAB = m.forward(eAB, false).zFinal, zC = m.forward(eC, false).zFinal; if (argmax(m.out.forward(m.compose(zP, zAB, 2))) == tgt) ok++; if (argmax(m.out.forward(m.compose(zP, zC, 2))) == tgt) okc++; n++; }
        return new double[] { (double) ok / Math.max(1, n), (double) okc / Math.max(1, n), n }; }


    /** Injection par formes : préfixe de longueur lp (réduit par le modèle) ∘ unité composée de longueur lu (réduite par le modèle), utilisée comme 2e argument. (2,2) = arbre équilibré K=4 déjà vu par TREE ; les autres formes sont nouvelles pour TREE. */
    static double leafInjectionShape(M m, AbsWorld w, int lp, int lu, int N, long seed) { Random r = new Random(seed); int ok = 0;
        for (int i = 0; i < N; i++) { int[] P = new int[lp], U = new int[lu]; for (int k = 0; k < lp; k++) P[k] = r.nextInt(AbsWorld.NM); for (int k = 0; k < lu; k++) U[k] = r.nextInt(AbsWorld.NM); int sp = 0, su = 0; for (int x : P) sp = AbsWorld.COMP[sp][w.lex.effect[x]]; for (int x : U) su = AbsWorld.COMP[su][w.lex.effect[x]];
            Tape.reset(); Mat zP = m.forward(w.render(0, P, new int[lp]), false).zFinal, zU = m.forward(w.render(0, U, new int[lu]), false).zFinal; if (argmax(m.out.forward(m.compose(zP, zU, lp))) == AbsWorld.COMP[sp][su]) ok++; }
        return (double) ok / N; }


    // ---------------------------------------------------------------- fermeture fonctionnelle (TREE privilégié ; SHARED = référence séquentielle)
    /** réduction selon un parenthésage aléatoire des feuilles de e (toutes formes d'arbre binaire). */
    static Mat randTree(M m, AbsWorld.Ex e, Random r) { return randRange(m, e, 0, e.K, r); }
    static Mat randRange(M m, AbsWorld.Ex e, int lo, int hi, Random r) { if (hi - lo == 1) return m.leaf(e, lo); int cut = lo + 1 + r.nextInt(hi - lo - 1); return m.compose(randRange(m, e, lo, cut, r), randRange(m, e, cut, hi, r), 0); }
    static int prod(AbsWorld w, int[] ms) { int s = 0; for (int x : ms) s = AbsWorld.COMP[s][w.lex.effect[x]]; return s; }
    static int[] rmotifs(Random r, int L) { int[] a = new int[L]; for (int i = 0; i < L; i++) a[i] = r.nextInt(AbsWorld.NM); return a; }
    static Mat zOf(M m, AbsWorld w, int[] ms, Random r) { int[] vc = new int[ms.length]; for (int i = 0; i < vc.length; i++) vc[i] = r.nextInt(2); return m.forward(w.render(0, ms, vc), false).zFinal; }
    /** Compose(z(A), z(B)) avec |A| = la, |B| = lb (1 = unité ; > 1 = composé réduit par le modèle lui-même). */
    static double slotAcc(M m, AbsWorld w, int la, int lb, int N, long seed) { Random r = new Random(seed); int ok = 0; for (int i = 0; i < N; i++) { int[] A = rmotifs(r, la), B = rmotifs(r, lb); Tape.reset(); if (argmax(m.out.forward(m.compose(zOf(m, w, A, r), zOf(m, w, B, r), la))) == AbsWorld.COMP[prod(w, A)][prod(w, B)]) ok++; } return (double) ok / N; }
    /** exactitude sous parenthésage aléatoire (formes jamais vues pour TREE équilibré). */
    static double randBracketAcc(M m, AbsWorld w, int K, int N, long seed) { Random r = new Random(seed); int ok = 0; for (int i = 0; i < N; i++) { AbsWorld.Ex e = w.gen(r, 0, K, K); Tape.reset(); if (argmax(m.out.forward(randTree(m, e, r))) == e.answer) ok++; } return (double) ok / N; }
    /** interchangeabilité : remplacer z(B) par z(B') de même produit (mots différents) → même prédiction ; par z(B'') de produit différent → prédiction change (contrôle anti-effondrement). Dans les deux emplacements. */
    static double[] interchange(M m, AbsWorld w, int N, long seed) { Random r = new Random(seed); int same = 0, changed = 0, n = 0, tries = 0;
        while (n < N && tries++ < 100 * N) { int slot = r.nextInt(2); int[] A = rmotifs(r, 1 + r.nextInt(3)), B = rmotifs(r, 2 + r.nextInt(2)), B1 = rmotifs(r, 2 + r.nextInt(2)), B2 = rmotifs(r, 2 + r.nextInt(2)); int pb = prod(w, B); if (Arrays.equals(B, B1) || prod(w, B1) != pb || prod(w, B2) == pb) continue;
            int pa = prod(w, A); if ((slot == 0 ? AbsWorld.COMP[pb][pa] : AbsWorld.COMP[pa][pb]) == (slot == 0 ? AbsWorld.COMP[prod(w, B2)][pa] : AbsWorld.COMP[pa][prod(w, B2)])) continue;
            Tape.reset(); Mat za = zOf(m, w, A, r), zb = zOf(m, w, B, r), zb1 = zOf(m, w, B1, r), zb2 = zOf(m, w, B2, r);
            int p0 = argmax(m.out.forward(slot == 0 ? m.compose(zb, za, 3) : m.compose(za, zb, 3))), p1 = argmax(m.out.forward(slot == 0 ? m.compose(zb1, za, 3) : m.compose(za, zb1, 3))), p2 = argmax(m.out.forward(slot == 0 ? m.compose(zb2, za, 3) : m.compose(za, zb2, 3)));
            n++; if (p0 == p1) same++; if (p2 != p0) changed++; }
        return new double[] { (double) same / Math.max(1, n), (double) changed / Math.max(1, n), n }; }
    static void closureBattery(M m, AbsWorld w) { if (!(m.arch.equals("SHARED") || m.arch.equals("TREE"))) return; StringBuilder sb = new StringBuilder("FERMETURE_EMPLACEMENTS");
        for (int[] sh : new int[][] { { 1, 1 }, { 2, 1 }, { 1, 2 }, { 2, 2 }, { 3, 1 }, { 1, 3 }, { 3, 3 }, { 4, 4 } }) sb.append(" ").append(sh[0] == 1 ? "u" : "c" + sh[0]).append("x").append(sh[1] == 1 ? "u" : "c" + sh[1]).append("=").append(String.format(Locale.US, "%.3f", slotAcc(m, w, sh[0], sh[1], 300, 600 + 10 * sh[0] + sh[1])));
        System.out.println(sb); System.out.println(String.format(Locale.US, "PARENTHESAGE_ALEATOIRE K4=%.3f K6=%.3f K8=%.3f", randBracketAcc(m, w, 4, 300, 701), randBracketAcc(m, w, 6, 300, 702), randBracketAcc(m, w, 8, 300, 703)));
        double[] ic = interchange(m, w, 300, 704); System.out.println(String.format(Locale.US, "INTERCHANGEABILITE meme_produit_meme_prediction=%.3f produit_different_prediction_change=%.3f n=%d", ic[0], ic[1], (int) ic[2])); }

    public static void main(String[] a) throws Exception {
        if (a[0].equals("selftest")) { Abs03Test.selftest(); return; }
        String arch = a[0]; long seed = Long.parseLong(a[1]); int updates = Integer.parseInt(a[2]); Opt o = Opt.parse(a, 3); AbsWorld w = new AbsWorld(o.lex); M m = new M(arch, o, w, seed); long t0 = System.nanoTime();
        System.out.printf("PARAMS %d arch=%s seed=%d updates=%d examples=%d sup=%s wi=%.2f cur=%s org=%s ktr=%d enc=%s tf=%b clos=%b%n", m.ps.count(), arch, seed, updates, updates * o.batch, o.sup, o.wi, o.cur, o.org, o.ktr, o.enc, o.tf, o.clos);
        train(m, w, seed, updates); System.out.printf("FINAL secs=%.0f%n", (System.nanoTime() - t0) / 1e9);
        StringBuilder sb = new StringBuilder("ACC_K"); for (int K : new int[] { 1, 2, 3, 4, 5, 6, 8 }) sb.append(String.format(" K%d=%.3f%s", K, accK(m, w, K, 200, 40 + K, 0), K <= o.ktr ? "(vu)" : "(inedit)")); System.out.println(sb.toString().replace(',', '.'));
        sb = new StringBuilder("BAG_REF"); for (int K : new int[] { 3, 4, 6 }) { Random q = new Random(5 + K); List<AbsWorld.Ex> es = new ArrayList<>(); for (int i = 0; i < 4000; i++) es.add(w.gen(q, 0, K, K)); sb.append(String.format(" K%d=%.3f", K, AbsWorld.mlAcc(es, e -> { int[] c = new int[AbsWorld.NM]; for (int x : e.motifs) c[x]++; return Arrays.toString(c); }))); } System.out.println(sb.toString().replace(',', '.'));
        sb = new StringBuilder("COMP_RETENUES"); for (int K : new int[] { 3, 4 }) sb.append(String.format(" K%d=%.3f", K, accK(m, w, K, 200, 60 + K, 1))); System.out.println(sb.toString().replace(',', '.'));
        for (int K : new int[] { 4, 6 }) { double[] s = stepAcc(m, w, K, 150, 70 + K); sb = new StringBuilder("STEP_ACC K" + K); for (int k = 0; k < K - 1; k++) sb.append(String.format(" etat%d=%.3f", k + 1, s[k])); System.out.println(sb.toString().replace(',', '.')); }
        for (int K : new int[] { 3, 4, 6 }) { double[] s = swapCF(m, w, K, 200, 80 + K); System.out.println(String.format("PERMUTATION_ADJACENTE K=%d n=%d suit_nouvelle_reponse=%.3f inertie=%.3f", K, (int) s[0], s[1], s[2]).replace(',', '.')); }
        for (int K : new int[] { 3, 6 }) { double[] s = equivMotif(m, w, K, 200, 90 + K); System.out.println(String.format("EQUIV_MOTIF K=%d meme_prediction=%.3f exactitude=%.3f", K, s[0], s[1]).replace(',', '.')); double[] c = equivComposition(m, w, K, 200, 95 + K); System.out.println(String.format("EQUIV_COMPOSITION K=%d n=%d meme_prediction=%.3f exactitude=%.3f", K, (int) c[0], c[1], c[2]).replace(',', '.')); }
        if (!arch.equals("FLAT")) { double[] c = zCosine(m, w, 60, 99); System.out.println(String.format("Z_COSINUS produit_egal=%.3f produit_different=%.3f", c[0], c[1]).replace(',', '.')); }
        { double[] iv = interventions(m, w, 400, 123); if (iv != null) System.out.println(String.format("INTERVENTION_Z transplant_meme_produit(n=%d)=%.3f ; transplant_produit_different(n=%d) suit_donneur=%.3f suit_origine=%.3f ; neutralisation_z_nul_exactitude=%.3f", (int) iv[0], iv[1], (int) iv[2], iv[3], iv[4], iv[5]).replace(',', '.')); }
        { double[] li = leafInjection(m, w, 400, 321); if (li != null) System.out.println(String.format(java.util.Locale.US, "INJECTION_FEUILLE resultat_compose_comme_unite=%.3f controle_unite_primitive=%.3f n=%d", li[0], li[1], (int) li[2])); }
        if (m.arch.equals("SHARED") || m.arch.equals("TREE")) { StringBuilder ij = new StringBuilder("INJECTION_FORMES"); for (int[] sh : new int[][] { { 2, 2 }, { 1, 2 }, { 1, 3 }, { 3, 2 }, { 3, 3 }, { 2, 4 } }) ij.append(" p").append(sh[0]).append("u").append(sh[1]).append("=").append(String.format(java.util.Locale.US, "%.3f", leafInjectionShape(m, w, sh[0], sh[1], 300, 77 + sh[0] * 10 + sh[1]))); System.out.println(ij); }
        closureBattery(m, w);
        System.out.println(String.format("PROBE_IDENTITE_FONCTIONNELLE=%.3f", probeAcc(m, w, 111)).replace(',', '.'));
    }
}
