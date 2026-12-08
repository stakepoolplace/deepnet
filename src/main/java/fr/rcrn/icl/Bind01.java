package fr.rcrn.icl;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — BIND-01 : tests de liaison conceptuelle (entité ↔ rôle), indépendants de l'identité des entités (vecteurs gaussiens frais à chaque épisode : aucune identité apprenable).
 * Modèles de capacité comparable : TPRO (rôles orthonormaux fournis), TPRL (rôles appris), HRR (convolution circulaire, rôles fixes), CONCAT, SUM, ATTN. CLI : Bind01 selftest | &lt;modèle&gt; &lt;graine&gt; &lt;pas&gt;.
 */
public final class Bind01 {
    static final int DE = 16, NR = 8, DF = 16, DR = 8, DH = 64;
    static final class Ep { int n; int[] role; double[][] ent; }
    static Ep gen(Random r, int nMin, int nMax) { Ep e = new Ep(); e.n = nMin + r.nextInt(nMax - nMin + 1); List<Integer> ids = new ArrayList<>(); for (int i = 0; i < NR; i++) ids.add(i); Collections.shuffle(ids, r); e.role = new int[e.n]; e.ent = new double[e.n][DE]; for (int i = 0; i < e.n; i++) { e.role[i] = ids.get(i); double nn = 0; for (int k = 0; k < DE; k++) { e.ent[i][k] = r.nextGaussian(); nn += e.ent[i][k] * e.ent[i][k]; } nn = Math.sqrt(nn); for (int k = 0; k < DE; k++) e.ent[i][k] /= nn; } return e; }

    static final class BM {
        final String arch; final ParamStore ps = new ParamStore(); final Linear W, dec; final Mlp q2, dec2; final Param roles; final double[][] fixedRoles; final Linear Wq, Wk;
        BM(String arch, long seed) { this.arch = arch; Random r = new Random(seed * 131 + 17); W = new Linear(ps, "W", DE, DF, r); int sdim;
            switch (arch) { case "TPRO": case "TPRL": sdim = DF * DR; break; case "HRR": sdim = DF; break; case "SUM": sdim = DH; break; case "CONCAT": sdim = NR * (DF + DR); break; default: sdim = DF; }
            dec = new Linear(ps, "dec", DF, DE, r); dec2 = new Mlp(ps, "dec2", sdim + DR, DH, DE, r); q2 = new Mlp(ps, "q2", sdim + DF, DH, NR, r);
            roles = arch.equals("TPRL") || arch.equals("SUM") || arch.equals("CONCAT") || arch.equals("ATTN") ? ps.add(Param.normal("roles", NR, DR, 1.0 / Math.sqrt(DR), r)) : null;
            fixedRoles = arch.equals("TPRO") ? Tpr.orthonormal(NR, DR, seed * 7 + 1) : arch.equals("HRR") ? Tpr.randomUnit(NR, DF, seed * 7 + 2) : null;
            Wq = arch.equals("ATTN") ? new Linear(ps, "Wq", DR, DF, r) : null; Wk = arch.equals("ATTN") ? new Linear(ps, "Wk", DR, DF, r) : null; if (arch.equals("SUM")) { /* somme : projection des rôles vers DH */ } }
        Mat roleRows(int[] ids) { if (roles != null) return Ops.gatherRows(roles, ids); double[][] R = new double[ids.length][]; for (int i = 0; i < ids.length; i++) R[i] = fixedRoles[ids[i]]; return Ops.constant(R); }
        Mat roleRow(int id) { return roleRows(new int[] { id }); }
        /** État de la structure (aplati, ligne). */
        Mat state(Ep e) { Mat F = W.forward(Ops.constant(e.ent)); int[] ids = e.role;
            switch (arch) {
                case "TPRO": case "TPRL": return Ops.reshape(Tpr.bind(F, roleRows(ids)), 1, DF * DR);
                case "HRR": { Mat s = null; for (int i = 0; i < e.n; i++) { Mat b = Tpr.hrrBind(Ops.sliceRows(F, i, i + 1), fixedRoles[ids[i]]); s = s == null ? b : Ops.add(s, b); } return s; }
                case "SUM": { Mat s = null; Mat Fp = Ops.concatCols(Arrays.asList(F, F, F, F)); Mat Rr = roleRows(ids); Mat Rp = Ops.concatCols(Arrays.asList(Rr, Rr, Rr, Rr, Rr, Rr, Rr, Rr)); return Ops.sumRows(Ops.add(Fp, Rp)); }
                case "CONCAT": { Mat Rr = roleRows(ids); Mat slots = Ops.concatCols(Arrays.asList(F, Rr)); int pad = NR - e.n; List<Mat> rows = new ArrayList<>(); for (int i = 0; i < e.n; i++) rows.add(Ops.sliceRows(slots, i, i + 1)); for (int i = 0; i < pad; i++) rows.add(Ops.constant(new double[][] { new double[DF + DR] })); return Ops.reshape(Ops.concatRows(rows), 1, NR * (DF + DR)); }
                default: return Ops.sumRows(F); } }
        /** Sortie de la requête rôle → entité (vecteur DE). */
        Mat queryRole(Ep e, int roleId) { Mat F = W.forward(Ops.constant(e.ent)); Mat rq = roleRow(roleId);
            switch (arch) {
                case "TPRO": case "TPRL": return dec.forward(Tpr.unbind(Tpr.bind(F, roleRows(e.role)), rq));
                case "HRR": return dec.forward(Tpr.hrrUnbind(state(e), fixedRoles[roleId]));
                case "ATTN": { Mat K = Wk.forward(roleRows(e.role)); Mat q = Wq.forward(rq); Mat a = Ops.softmaxRows(Ops.scale(Ops.matmul(q, Ops.transpose(K)), 1.0 / Math.sqrt(DF))); return dec.forward(Ops.matmul(a, F)); }
                default: return dec2.forward(Ops.concatCols(Arrays.asList(state(e), rq))); } }
        /** Requête entité → rôle (logits sur NR rôles). */
        Mat queryEntity(Ep e, double[] ent) { Mat fe = W.forward(Ops.constant(new double[][] { ent })); Mat s = arch.equals("ATTN") ? Ops.sumRows(W.forward(Ops.constant(e.ent))) : state(e); return q2.forward(Ops.concatCols(Arrays.asList(s, fe))); } }

    static int nearest(Mat out, Ep e) { int b = -1; double bv = -2; for (int i = 0; i < e.n; i++) { double dot = 0, a = 0, c = 0; for (int k = 0; k < DE; k++) { dot += out.get(0, k) * e.ent[i][k]; a += out.get(0, k) * out.get(0, k); c += e.ent[i][k] * e.ent[i][k]; } double s = dot / Math.sqrt(a * c + 1e-12); if (s > bv) { bv = s; b = i; } } return b; }
    static void train(BM m, int steps, long seed) { Random r = new Random(seed * 99991 + 3); int batch = 16; for (int st = 0; st < steps; st++) { m.ps.zeroGrad(); for (int b = 0; b < batch; b++) { Ep e = gen(r, 2, 4); int qi = r.nextInt(e.n); Tape.reset(); Mat o = m.queryRole(e, e.role[qi]); Mat l = Ops.mse(o, Ops.constant(new double[][] { e.ent[qi] })); int qj = r.nextInt(e.n); Mat l2 = Ops.crossEntropy(m.queryEntity(e, e.ent[qj]), e.role[qj]); Tape.backward(Ops.add(l, Ops.scale(l2, 0.3))); } m.ps.scaleGrad(1.0 / batch); m.ps.clipGlobalNorm(1.0); m.ps.adamStep(2e-3 * Math.min(1.0, (st + 1) / 50.0)); } }
    /** acc[0] : rôle→entité ; acc[1] : entité→rôle. */
    static double[] evalN(BM m, int n, int N, long seed) { Random r = new Random(seed); int a = 0, b = 0; for (int i = 0; i < N; i++) { Ep e = gen(r, n, n); int qi = r.nextInt(e.n); Tape.reset(); if (nearest(m.queryRole(e, e.role[qi]), e) == qi) a++; int qj = r.nextInt(e.n); Tape.reset(); Mat lg = m.queryEntity(e, e.ent[qj]); int bb = 0; for (int k = 1; k < NR; k++) if (lg.get(0, k) > lg.get(0, bb)) bb = k; if (bb == e.role[qj]) b++; } return new double[] { (double) a / N, (double) b / N }; }
    /** Substitution : remplacer l'entité du rôle j ; les autres rôles doivent garder leur sortie et le rôle j doit suivre la nouvelle entité. */
    static double[] substitution(BM m, int n, int N, long seed) { Random r = new Random(seed); int keep = 0, follow = 0, nk = 0; for (int i = 0; i < N; i++) { Ep e = gen(r, n, n); Ep f = new Ep(); f.n = e.n; f.role = e.role.clone(); f.ent = new double[e.n][]; for (int k = 0; k < e.n; k++) f.ent[k] = e.ent[k].clone(); int j = r.nextInt(e.n); Ep g = gen(r, 2, 2); f.ent[j] = g.ent[0].clone();
            for (int k = 0; k < e.n; k++) { Tape.reset(); Mat o1 = m.queryRole(e, e.role[k]).detach(); Tape.reset(); Mat o2 = m.queryRole(f, e.role[k]); if (k == j) { if (nearest(o2, f) == j) follow++; } else { nk++; double d = 0, nn = 0; for (int c = 0; c < DE; c++) { d += (o1.get(0, c) - o2.get(0, c)) * (o1.get(0, c) - o2.get(0, c)); nn += o1.get(0, c) * o1.get(0, c); } if (d / (nn + 1e-12) < 0.05) keep++; } } }
        return new double[] { (double) follow / N, (double) keep / Math.max(1, nk) }; }
    /** Permutation des rôles entre entités : même ensemble d'entités, rôles permutés ; la requête par rôle doit retrouver l'entité qui occupe désormais ce rôle. */
    static double permutation(BM m, int n, int N, long seed) { Random r = new Random(seed); int ok = 0, tot = 0; for (int i = 0; i < N; i++) { Ep e = gen(r, n, n); Ep f = new Ep(); f.n = e.n; f.ent = e.ent; f.role = e.role.clone(); int a = r.nextInt(e.n), b = r.nextInt(e.n); if (a == b) continue; int t = f.role[a]; f.role[a] = f.role[b]; f.role[b] = t; Tape.reset(); if (nearest(m.queryRole(f, f.role[a]), f) == a) ok++; Tape.reset(); if (nearest(m.queryRole(f, f.role[b]), f) == b) ok++; tot += 2; } return (double) ok / Math.max(1, tot); }

    public static void main(String[] a) throws Exception {
        if (a[0].equals("selftest")) { Bind01Test.selftest(); return; }
        String arch = a[0]; long seed = Long.parseLong(a[1]); int steps = Integer.parseInt(a[2]); BM m = new BM(arch, seed); long t0 = System.nanoTime();
        System.out.printf("PARAMS %d arch=%s seed=%d steps=%d dim_etat=%d%n", m.ps.count(), arch, seed, steps, Tpr.dimRecursive(DF, DR, 1));
        train(m, steps, seed); System.out.printf("TRAIN secs=%.0f%n", (System.nanoTime() - t0) / 1e9);
        for (int n = 2; n <= 8; n++) { double[] ac = evalN(m, n, 400, 31 + n); System.out.printf("N=%d role->entite=%.3f entite->role=%.3f %s%n", n, ac[0], ac[1], n <= 4 ? "(entrainement)" : "(hors entrainement)"); }
        for (int n : new int[] { 3, 6 }) { double[] s = substitution(m, n, 200, 77 + n); System.out.printf("SUBSTITUTION n=%d suit_nouvelle_entite=%.3f autres_roles_inchanges=%.3f ; PERMUTATION_ROLES=%.3f%n", n, s[0], s[1], permutation(m, n, 300, 88 + n)); } }
}
