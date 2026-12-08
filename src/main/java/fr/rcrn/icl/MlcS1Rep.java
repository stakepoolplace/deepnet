package fr.rcrn.icl;

import fr.rcrn.attention.ContextualAttention;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — pilote MLC-S1 « répétition et variation des expériences » (PREREGISTRATION_V21_MLCS1REP.md).
 * Tâche : BOS (w = c ;)… QRY w ANS → c (récupération associative). Pertes communes à TOUS les bras : réponse finale + prédiction des couleurs observées dans le contexte
 * (objectif d'observation : prédire c à la position de « = » ; imprédictible à la première présentation, prédictible à une répétition).
 * Bras : M0 présentation unique ; M0L présentation unique + jetons de remplissage (même longueur que M1/M2) ; M1 répétition identique (même ordre) ; M2 répétition dans des
 * contextes variés (ordre permuté) ; M3 = M0 + objectifs intermédiaires construits à partir des observations (à chaque couleur : prédire le jeton deux positions avant ; à ANS :
 * prédire le jeton précédent) ; M4 ORACLE liaison fournie (embedding du mot ajouté à sa couleur) ; M5 ORACLE clé fournie (mot interrogé ajouté à ANS).
 * Toutes les paires (y compris les distractrices) sont répétées le même nombre de fois : la fréquence ne désigne pas la réponse ; la position de la paire interrogée est tirée au hasard.
 * Évaluation principale : format de MLC-S S1 (présentation unique), np = 1–6. Vérifications du circuit : changement de clé, changement de liaison (interrogée / autre),
 * permutation des paires, échange d'activations (patching) à la position de la clé et à ANS, couche par couche.
 */
public final class MlcS1Rep {
    static final int PAD = 0, BOS = 1, SEP = 2, QRY = 3, ANS = 4, EQ = 5, C0 = 6, NC = 6, W0 = 12, NW = 10, VOC = 28, MAXLEN = 64, D = AbsNet.D;
    static final class Ep { int[] tok; int[] pw, pc; int np, qi, ans, ansPos; }

    /** reps = nombre de présentations ; shuffle = ordre permuté aux présentations suivantes ; filler = jetons SEP ajoutés avant QRY. */
    static Ep build(int[] pw, int[] pc, int qi, int reps, boolean shuffle, int filler, Random r) { Ep e = new Ep(); int np = pw.length; e.np = np; e.pw = pw; e.pc = pc; e.qi = qi; e.ans = C0 + pc[qi];
        List<Integer> t = new ArrayList<>(); t.add(BOS); List<Integer> ord = new ArrayList<>(); for (int i = 0; i < np; i++) ord.add(i);
        for (int rep = 0; rep < reps; rep++) { if (rep > 0 && shuffle) Collections.shuffle(ord, r); for (int i : ord) { t.add(pw[i]); t.add(EQ); t.add(C0 + pc[i]); t.add(SEP); } }
        for (int f = 0; f < filler; f++) t.add(SEP); t.add(QRY); t.add(pw[qi]); t.add(ANS); e.ansPos = t.size() - 1; e.tok = t.stream().mapToInt(i -> i).toArray(); return e; }
    static Ep draw(Random r, int np, String cond) { List<Integer> ws = new ArrayList<>(); for (int i = 0; i < NW; i++) ws.add(W0 + i); Collections.shuffle(ws, r); int[] pw = new int[np], pc = new int[np]; for (int i = 0; i < np; i++) { pw[i] = ws.get(i); pc[i] = r.nextInt(NC); } int qi = r.nextInt(np);
        switch (cond) { case "M1": return build(pw, pc, qi, 2, false, 0, r); case "M2": return build(pw, pc, qi, 2, true, 0, r); case "M0L": return build(pw, pc, qi, 1, false, 4 * np, r); default: return build(pw, pc, qi, 1, false, 0, r); } }
    static Ep single(Random r, int np) { return draw(r, np, "M0"); }

    static final class Mod { final String cond; final ParamStore ps = new ParamStore(); final Embedding tok, pos; final AbsNet.CBlk[] blk; final Linear out, aux; double[][] patchRow; int patchLayer = -1, patchPos = -1; List<double[][]> layerIn = new ArrayList<>(); List<Mat> attn = new ArrayList<>();
        Mod(String cond, long seed) { this.cond = cond; Random r = new Random(seed * 131 + 11); tok = new Embedding(ps, "tok", VOC, D, r); pos = new Embedding(ps, "pos", MAXLEN, D, r); blk = new AbsNet.CBlk[4]; for (int i = 0; i < 4; i++) blk[i] = new AbsNet.CBlk(ps, "b" + i, 256, r); out = new Linear(ps, "out", D, VOC, r); aux = new Linear(ps, "aux", D, VOC, r); }
        boolean oracleBind() { return cond.equals("M4"); } boolean oracleKey() { return cond.equals("M5"); }
        Mat hidden(Ep e, boolean keep) { int n = e.tok.length; Mat x = Ops.add(tok.lookup(e.tok), pos.lookup(RelComp2.range(n)));
            if (oracleBind() || oracleKey()) { double[][] sel = new double[n][VOC]; for (int i = 0; i < n; i++) { if (oracleBind() && i >= 3 && e.tok[i] >= C0 && e.tok[i] < C0 + NC && e.tok[i - 1] == EQ) sel[i][e.tok[i - 2]] = 1; if (oracleKey() && i == e.ansPos) sel[i][e.tok[i - 1]] = 1; } x = Ops.add(x, Ops.matmul(Ops.constant(sel), tok.E)); }
            double[][] mk = AbsNet.causal(n); if (keep) { layerIn.clear(); attn.clear(); }
            for (int l = 0; l < blk.length; l++) { if (l == patchLayer) x = replaceRow(x, patchPos, patchRow); if (keep) layerIn.add(toArr(x)); AbsNet.CBlk b = blk[l]; Mat hh = b.l1.forward(x); ContextualAttention.Result ar = b.at.forward(hh, hh, null, null, null, null, mk); x = Ops.add(x, ar.out); x = Ops.add(x, b.ff.forward(b.l2.forward(x))); if (keep) attn.add(ar.weights); }
            if (patchLayer == blk.length) x = replaceRow(x, patchPos, patchRow); return x; }
        int predict(Ep e) { Tape.reset(); Mat h = hidden(e, false); return argmax(out.forward(Ops.sliceRows(h, e.ansPos, e.ansPos + 1)), 0); } }
    static double[][] toArr(Mat m) { double[][] a = new double[m.r][m.c]; for (int i = 0; i < m.r; i++) for (int j = 0; j < m.c; j++) a[i][j] = m.get(i, j); return a; }
    static Mat replaceRow(Mat x, int p, double[][] row) { double[][] a = toArr(x); a[p] = row[0].clone(); return Ops.constant(a); }
    static int argmax(Mat m, int row) { int b = 0; for (int j = 1; j < m.c; j++) if (m.get(row, j) > m.get(row, b)) b = j; return b; }

    static final double W_OBS = 0.5, W_AUX = 0.5;
    static Mat loss(Mod m, Ep e) { Mat h = m.hidden(e, false); Mat l = Ops.crossEntropyRows(m.out.forward(Ops.sliceRows(h, e.ansPos, e.ansPos + 1)), new int[] { e.ans });
        List<Integer> eqPos = new ArrayList<>(), eqTgt = new ArrayList<>(); for (int i = 0; i + 1 < e.ansPos; i++) if (e.tok[i] == EQ) { eqPos.add(i); eqTgt.add(e.tok[i + 1]); }
        l = Ops.add(l, Ops.scale(Ops.crossEntropyRows(m.out.forward(Ops.gatherRows(h, eqPos.stream().mapToInt(i -> i).toArray())), eqTgt.stream().mapToInt(i -> i).toArray()), W_OBS));
        if (m.cond.equals("M3")) { List<Integer> p = new ArrayList<>(), t = new ArrayList<>(); for (int i = 3; i < e.ansPos; i++) if (e.tok[i] >= C0 && e.tok[i] < C0 + NC) { p.add(i); t.add(e.tok[i - 2]); } p.add(e.ansPos); t.add(e.tok[e.ansPos - 1]);
            l = Ops.add(l, Ops.scale(Ops.crossEntropyRows(m.aux.forward(Ops.gatherRows(h, p.stream().mapToInt(i -> i).toArray())), t.stream().mapToInt(i -> i).toArray()), W_AUX)); }
        return l; }

    static double acc(Mod m, int np, int N, long seed, String fmt) { Random r = new Random(seed); int ok = 0; for (int i = 0; i < N; i++) { Ep e = fmt.equals("single") ? single(r, np) : draw(r, np, fmt); if (m.predict(e) == e.ans) ok++; } return (double) ok / N; }

    /** interventions d'entrée : [clé changée → suit, liaison interrogée changée → suit, autre liaison changée → inchangé, permutation → inchangé]. */
    static double[] inputInterventions(Mod m, int N, long seed) { Random r = new Random(seed); int kf = 0, kn = 0, bf = 0, bo = 0, pu = 0;
        for (int i = 0; i < N; i++) { Ep e = single(r, 4); int pe = m.predict(e);
            int qj; do qj = r.nextInt(4); while (qj == e.qi); Ep k = build(e.pw, e.pc, qj, 1, false, 0, r); if (e.pc[qj] != e.pc[e.qi]) { kn++; if (m.predict(k) == k.ans) kf++; }
            int[] pc2 = e.pc.clone(); pc2[e.qi] = (pc2[e.qi] + 1 + r.nextInt(NC - 1)) % NC; Ep b = build(e.pw, pc2, e.qi, 1, false, 0, r); if (m.predict(b) == b.ans) bf++;
            int[] pc3 = e.pc.clone(); pc3[qj] = (pc3[qj] + 1 + r.nextInt(NC - 1)) % NC; Ep o = build(e.pw, pc3, e.qi, 1, false, 0, r); if (m.predict(o) == pe) bo++;
            int[] perm = { 0, 1, 2, 3 }; for (int a = 3; a > 0; a--) { int j = r.nextInt(a + 1); int t = perm[a]; perm[a] = perm[j]; perm[j] = t; } int[] pw4 = new int[4], pc4 = new int[4]; int q4 = 0; for (int a = 0; a < 4; a++) { pw4[a] = e.pw[perm[a]]; pc4[a] = e.pc[perm[a]]; if (perm[a] == e.qi) q4 = a; } Ep p = build(pw4, pc4, q4, 1, false, 0, r); if (m.predict(p) == pe) pu++; }
        return new double[] { (double) kf / Math.max(1, kn), (double) bf / N, (double) bo / N, (double) pu / N }; }
    /** échange d'activations : état du flux résiduel à l'entrée de la couche l (l = 4 : sortie), position de la clé (ansPos−1) ou ANS, pris d'un épisode identique dont la clé est un autre mot présent ; taux de réponses qui suivent le donneur. */
    static double[][] patching(Mod m, int N, long seed) { int L = m.blk.length; double[][] fol = new double[2][L + 1]; Random r = new Random(seed); int n = 0;
        while (n < N) { Ep e = single(r, 4); int qj = r.nextInt(4); if (qj == e.qi || e.pc[qj] == e.pc[e.qi]) continue; Ep d = build(e.pw, e.pc, qj, 1, false, 0, r); n++; Tape.reset(); m.hidden(d, true); List<double[][]> din = new ArrayList<>(m.layerIn); Tape.reset(); Mat hd = m.hidden(d, false); din.add(toArr(hd));
            for (int which = 0; which < 2; which++) for (int l = 0; l <= L; l++) { int p = which == 0 ? e.ansPos - 1 : e.ansPos; m.patchLayer = l; m.patchPos = p; m.patchRow = new double[][] { din.get(l)[p] }; if (m.predict(e) == d.ans) fol[which][l]++; m.patchLayer = -1; } }
        for (int w = 0; w < 2; w++) for (int l = 0; l <= L; l++) fol[w][l] /= N; return fol; }

    static String f3(double x) { return String.format(Locale.US, "%.3f", x); }
    public static void main(String[] a) { String cond = a[0]; long seed = Long.parseLong(a[1]); int upd = Integer.parseInt(a[2]); Mod m = new Mod(cond, seed); Random r = new Random(seed * 104729L + 9); long t0 = System.currentTimeMillis(); long tokens = 0;
        System.out.println("MLCS1REP cond=" + cond + " seed=" + seed + " upd=" + upd + " W_OBS=" + W_OBS + (cond.equals("M3") ? " W_AUX=" + W_AUX : ""));
        int step = upd / 4; for (int st = 0; st < upd; st++) { m.ps.zeroGrad(); for (int b = 0; b < 32; b++) { Ep e = draw(r, 2 + r.nextInt(4), cond); tokens += e.tok.length; Tape.reset(); Tape.backward(loss(m, e)); } m.ps.scaleGrad(1.0 / 32); m.ps.clipGlobalNorm(1.0); m.ps.adamStep(1e-3 * Math.min(1.0, (st + 1) / 100.0));
            if ((st + 1) % step == 0) { StringBuilder sb = new StringBuilder("ACC_UNIQUE upd=" + (st + 1)); for (int np = 1; np <= 6; np++) sb.append(" np").append(np).append("=").append(f3(acc(m, np, 300, 100 + np, "single"))); System.out.println(sb + " jetons_vus=" + tokens + " secs=" + (System.currentTimeMillis() - t0) / 1000); } }
        if (cond.equals("M1") || cond.equals("M2")) { StringBuilder sb = new StringBuilder("ACC_FORMAT_ENTRAINEMENT"); for (int np = 2; np <= 5; np++) sb.append(" np").append(np).append("=").append(f3(acc(m, np, 300, 200 + np, cond))); System.out.println(sb); }
        System.out.println("COUTS mises_a_jour=" + upd + " episodes_uniques=" + (32L * upd) + " jetons=" + tokens + " jetons_par_episode=" + f3(tokens / (32.0 * upd)) + " presentations_par_paire=" + (cond.equals("M1") || cond.equals("M2") ? 2 : 1));
        double[] iv = inputInterventions(m, 300, 7); System.out.println("INTERVENTIONS cle_changee_suit=" + f3(iv[0]) + " liaison_interrogee_changee_suit=" + f3(iv[1]) + " autre_liaison_changee_inchange=" + f3(iv[2]) + " permutation_inchange=" + f3(iv[3]));
        double[][] pt = patching(m, 200, 8); StringBuilder p0 = new StringBuilder("PATCHING position_cle"), p1 = new StringBuilder("PATCHING position_ANS"); for (int l = 0; l <= 4; l++) { p0.append(" entree_couche").append(l).append("=").append(f3(pt[0][l])); p1.append(" entree_couche").append(l).append("=").append(f3(pt[1][l])); } System.out.println(p0); System.out.println(p1);
        System.out.println("TOTAL_SECS " + (System.currentTimeMillis() - t0) / 1000); }
}
