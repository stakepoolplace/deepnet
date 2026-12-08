package fr.rcrn.icl;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — BIND-02 : instrument de lecture inverse entité → rôle (préparé après l'audit `bind01/AUDIT_BIND01.txt`).
 * Modes : UNIQ (entités fraîches par épisode, réponse = un rôle) ; MULTI (vocabulaire FINI de M entités fixes ; une entité peut occuper plusieurs rôles ; réponse = ENSEMBLE de rôles, multi-étiquette).
 * Têtes de lecture : MLP (référence BIND-01 : MLP sur [état ; entité], ne calcule pas le produit bilinéaire), BIL (contraction TPR u = f_q · S puis couche linéaire ; biais inductif FOURNI : l'unbinding dans le sens inverse),
 * ATT (attention : requête = entité, clés = entités liées, valeurs = vecteurs de rôle). Rôles TPRO (orthonormaux fournis) ou TPRL (appris). CLI : Bind02 <TPRO|TPRL> <MLP|BIL|ATT> <UNIQ|MULTI> <graine> <pas>.
 */
public final class Bind02 {
    static final int DE = 16, NR = 8, DF = 16, DR = 8, DH = 64, M = 6;
    static final class Ep { int n; int[] role; int[] entId; double[][] ent; int q; boolean[] target = new boolean[NR]; }
    static double[][] vocab(long seed) { Random r = new Random(seed * 77 + 5); double[][] v = new double[M][]; for (int i = 0; i < M; i++) v[i] = Bind01Audit.gauss(r, DE); return v; }
    static Ep gen(Random r, boolean multi, double[][] voc, int nMin, int nMax) { Ep e = new Ep(); e.n = nMin + r.nextInt(nMax - nMin + 1); List<Integer> ids = new ArrayList<>(); for (int i = 0; i < NR; i++) ids.add(i); Collections.shuffle(ids, r); e.role = new int[e.n]; e.entId = new int[e.n]; e.ent = new double[e.n][];
        for (int i = 0; i < e.n; i++) { e.role[i] = ids.get(i); if (multi) { e.entId[i] = r.nextInt(M); e.ent[i] = voc[e.entId[i]]; } else { e.entId[i] = i; e.ent[i] = Bind01Audit.gauss(r, DE); } }
        e.q = r.nextInt(e.n); for (int i = 0; i < e.n; i++) if (e.entId[i] == e.entId[e.q]) e.target[e.role[i]] = true; return e; }

    static final class Mod { final String roleKind, head; final ParamStore ps = new ParamStore(); final Linear W, out, wq, wk; final Mlp mlp; final Param roles; final double[][] fixed;
        Mod(String roleKind, String head, long seed) { this.roleKind = roleKind; this.head = head; Random r = new Random(seed * 131 + 3); W = new Linear(ps, "W", DE, DF, r); out = new Linear(ps, "out", DR, NR, r); wq = new Linear(ps, "wq", DF, DF, r); wk = new Linear(ps, "wk", DF, DF, r);
            mlp = new Mlp(ps, "mlp", DF * DR + DF, DH, NR, r); roles = roleKind.equals("TPRL") ? ps.add(Param.normal("roles", NR, DR, 1.0 / Math.sqrt(DR), r)) : null; fixed = roleKind.equals("TPRO") ? Tpr.orthonormal(NR, DR, seed * 7 + 1) : null; }
        Mat R(int[] ids) { if (roles != null) return Ops.gatherRows(roles, ids); double[][] a = new double[ids.length][]; for (int i = 0; i < ids.length; i++) a[i] = fixed[ids[i]]; return Ops.constant(a); }
        Mat logits(Ep e) { Mat F = W.forward(Ops.constant(e.ent)); Mat Rm = R(e.role); Mat S = Tpr.bind(F, Rm); Mat fq = Ops.sliceRows(F, e.q, e.q + 1);
            switch (head) { case "MLP": return mlp.forward(Ops.concatCols(Arrays.asList(Ops.reshape(S, 1, DF * DR), fq)));
                case "BIL": return out.forward(Ops.matmul(fq, S));
                default: { Mat K = wk.forward(F), Q = wq.forward(fq); Mat a = Ops.softmaxRows(Ops.scale(Ops.matmul(Q, Ops.transpose(K)), 1.0 / Math.sqrt(DF))); return out.forward(Ops.matmul(a, Rm)); } } } }
    static Mat loss(Mod m, Ep e, boolean multi) { Mat lg = m.logits(e); if (!multi) { int t = -1; for (int j = 0; j < NR; j++) if (e.target[j]) t = j; return Ops.crossEntropyRows(lg, new int[] { t }); } double[] y = new double[NR]; for (int j = 0; j < NR; j++) y[j] = e.target[j] ? 1 : 0; return Ops.bceLogits(lg, y); }
    static boolean correct(Mat lg, Ep e, boolean multi) { if (!multi) { int b = 0; for (int j = 1; j < NR; j++) if (lg.get(0, j) > lg.get(0, b)) b = j; return e.target[b]; } for (int j = 0; j < NR; j++) if ((lg.get(0, j) > 0) != e.target[j]) return false; return true; }
    static double eval(Mod m, boolean multi, double[][] voc, int n, int N, long seed) { Random r = new Random(seed); int ok = 0; for (int i = 0; i < N; i++) { Ep e = gen(r, multi, voc, n, n); Tape.reset(); if (correct(m.logits(e), e, multi)) ok++; } return (double) ok / N; }
    public static void main(String[] a) {
        if (a[0].equals("selftest")) { Bind02Test.selftest(); return; }
        String rk = a[0], head = a[1]; boolean multi = a[2].equals("MULTI"); long seed = Long.parseLong(a[3]); int steps = Integer.parseInt(a[4]); Mod m = new Mod(rk, head, seed); double[][] voc = vocab(seed); Random r = new Random(seed * 99991 + 3); int batch = 16;
        System.out.printf("PARAMS %d roles=%s head=%s mode=%s seed=%d steps=%d%n", m.ps.count(), rk, head, a[2], seed, steps);
        for (int st = 0; st < steps; st++) { m.ps.zeroGrad(); for (int b = 0; b < batch; b++) { Ep e = gen(r, multi, voc, 2, 4); Tape.reset(); Tape.backward(loss(m, e, multi)); } m.ps.scaleGrad(1.0 / batch); m.ps.clipGlobalNorm(1.0); m.ps.adamStep(2e-3 * Math.min(1.0, (st + 1) / 50.0)); }
        for (int n = 2; n <= 8; n++) System.out.println(String.format("N=%d entite->role(s)=%.3f %s", n, eval(m, multi, voc, n, 400, 31 + n), n <= 4 ? "(entrainement)" : "(hors entrainement)").replace(',', '.')); }
}
