package fr.rcrn.icl;

import fr.rcrn.attention.ContextualAttention;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.io.*;
import java.util.*;

/**
 * V20 — COMP3 : revue de conception de CNet (v2) et ÉCHELLE DE BUDGET avec suivi de la perte d'entraînement (PREREGISTRATION_V20_COMP3.md).
 * Aucune cellule tenue à part n'est évaluée : ce programme ne mesure que la perte/exactitude sur les cellules d'ENTRAÎNEMENT (instances fraîches) et sur les diagnostics élémentaires.
 * CNet v2 : (1) encodeur 2 couches ; (2) regroupement à pooling MULTI-TÊTES (chaque unité garde plusieurs valeurs séparées par tête) ; pour les partitions fixes (rand/impose) : CONCATÉNATION ordonnée des jetons du groupe (au lieu de la moyenne) ;
 * (3) K unités + unité-réponse ; (4) Transformer 2 couches sur les unités ; (5) tête linéaire. Plat de référence à paramètres comparables : flat4 (4 couches, d=64).
 * Entraînement : lr constant après échauffement (chaque préfixe d'un entraînement = un entraînement plus court), perte moyenne journalisée à budgets croissants, règle d'arrêt préenregistrée si la perte ne baisse pas.
 */
public final class RelComp3 {
    static final class CNet2 extends RelComp2.M {
        final int d, K, T, H, UL, EL; final String mode; final Embedding tok, pos, uid; final ContextualAttention[] eAtt, uAtt; final LayerNormLayer[] eL1, eL2, uL1, uL2; final Mlp[] eFf, uFf; final Linear kp, vp, pool, head; final Param slotQ, ansQ; final LayerNormLayer lnf; final int[][] grp;
        CNet2(int d, int K, int T, int dff, int EL, int UL, String mode, long seed) {
            Random rnd = new Random(seed); ps = new ParamStore(); this.d = d; this.K = K; this.T = T; this.H = 4; this.UL = UL; this.EL = EL; this.mode = mode;
            tok = new Embedding(ps, "c.tok", Rel.VOCAB, d, rnd); pos = new Embedding(ps, "c.pos", 16, d, rnd); uid = new Embedding(ps, "c.uid", K, d, rnd);
            eAtt = new ContextualAttention[EL]; eL1 = new LayerNormLayer[EL]; eL2 = new LayerNormLayer[EL]; eFf = new Mlp[EL]; for (int l = 0; l < EL; l++) { eAtt[l] = new ContextualAttention(ps, "c.eatt" + l, d, 4, 0, false, false, rnd); eL1[l] = new LayerNormLayer(ps, "c.el1_" + l, d); eL2[l] = new LayerNormLayer(ps, "c.el2_" + l, d); eFf[l] = new Mlp(ps, "c.eff" + l, d, dff, d, rnd); }
            kp = new Linear(ps, "c.kp", d, d, rnd); vp = new Linear(ps, "c.vp", d, d, rnd); pool = new Linear(ps, "c.pool", 3 * d, d, rnd); slotQ = ps.add(Param.normal("c.slotQ", K, d, 0.5, rnd)); ansQ = ps.add(Param.normal("c.ansQ", 1, d, 0.3, rnd));
            uAtt = new ContextualAttention[UL]; uL1 = new LayerNormLayer[UL]; uL2 = new LayerNormLayer[UL]; uFf = new Mlp[UL]; for (int l = 0; l < UL; l++) { uAtt[l] = new ContextualAttention(ps, "c.uatt" + l, d, 4, 0, false, false, rnd); uL1[l] = new LayerNormLayer(ps, "c.ul1_" + l, d); uL2[l] = new LayerNormLayer(ps, "c.ul2_" + l, d); uFf[l] = new Mlp(ps, "c.uff" + l, d, dff, d, rnd); }
            lnf = new LayerNormLayer(ps, "c.lnf", d); head = new Linear(ps, "c.head", d, Rel.VOCAB, rnd); grp = mode.equals("learn") ? null : groups(mode, seed);
        }
        static int[][] groups(String mode, long seed) { int[] pos = { 1, 2, 3, 4, 5, 6, 7, 8 }; if (mode.equals("rand")) RelComp.shuffle(pos, new Random(seed * 31 + 5)); return new int[][] { { pos[0] }, { pos[1] }, { pos[2], pos[3], pos[4] }, { pos[5], pos[6], pos[7] } }; }
        Mat encode(int[] tokens) {
            int t = tokens.length; Mat x = Ops.add(tok.lookup(tokens), pos.lookup(RelComp2.range(t))); double[][] z = new double[t][t];
            for (int l = 0; l < EL; l++) { Mat h = eL1[l].forward(x); x = Ops.add(x, eAtt[l].forward(h, h, null, null, null, null, z).out); x = Ops.add(x, eFf[l].forward(eL2[l].forward(x))); } return x;
        }
        Mat unitsOf(Mat h) {
            Mat V = vp.forward(h), U;
            if (grp == null) { int dh = d / H; Mat Kp = kp.forward(h); List<Mat> outs = new ArrayList<>(); for (int a = 0; a < H; a++) { Mat Qa = Ops.sliceCols(slotQ, a * dh, (a + 1) * dh), Ka = Ops.sliceCols(Kp, a * dh, (a + 1) * dh), Va = Ops.sliceCols(V, a * dh, (a + 1) * dh); outs.add(Ops.matmul(Ops.softmaxRows(Ops.scale(Ops.matmul(Qa, Ops.transpose(Ka)), 1.0 / Math.sqrt(dh))), Va)); } U = Ops.concatCols(outs); }
            else { Mat Vp = Ops.concatRows(Arrays.asList(V, new Mat(1, d))); int[][] idx = new int[3][K]; for (int j = 0; j < 3; j++) for (int k = 0; k < K; k++) idx[j][k] = j < grp[k].length ? grp[k][j] : V.r; U = pool.forward(Ops.concatCols(Arrays.asList(Ops.gatherRows(Vp, idx[0]), Ops.gatherRows(Vp, idx[1]), Ops.gatherRows(Vp, idx[2])))); }
            return Ops.add(U, uid.lookup(RelComp2.range(K)));
        }
        Mat readout(Mat units) { Mat x = Ops.concatRows(Arrays.asList(units, ansQ)); int n = K + 1; double[][] z = new double[n][n]; for (int l = 0; l < UL; l++) { Mat h = uL1[l].forward(x); x = Ops.add(x, uAtt[l].forward(h, h, null, null, null, null, z).out); x = Ops.add(x, uFf[l].forward(uL2[l].forward(x))); } return head.forward(lnf.forward(Ops.sliceRows(x, K, K + 1))); }
        Mat logits(int[] tok) { return readout(unitsOf(encode(tok))); }
    }
    static java.util.function.BiFunction<String, Long, RelComp2.M> modelHook = null; // COMP3b : permet à RelComp4 de fournir CNet v3 (sans effet si null)
    static RelComp2.M model3(String arch, long seed) {
        long s = seed * 7919 + 13;
        switch (arch) {
            case "flat": return new RelComp2.FlatM(64, 3, 128, s);
            case "flat4": return new RelComp2.FlatM(64, 4, 128, s);
            case "cn2L4": return new CNet2(64, 4, 10, 128, 2, 2, "learn", s);
            case "cn2L6": return new CNet2(64, 6, 10, 128, 2, 2, "learn", s);
            case "cn2I4": return new CNet2(64, 4, 10, 128, 2, 2, "impose", s);
            case "cn2R4": return new CNet2(64, 4, 10, 128, 2, 2, "rand", s);
            default: return RelComp2.model(arch, seed);
        }
    }
    // ---------- tâches (instances fraîches) ----------
    static RelComp2.Src srcFor(String task, double idFirst, int total) {
        if (task.equals("IDENT")) return RelComp2::ident;
        if (task.equals("APPLY")) return r -> RelComp2.apply(r, null);
        List<int[]> cs = task.startsWith("MAIN:") ? RelComp.cells(RelComp.part(task.substring(5)), false) : RelComp2.cellsOf(task); List<int[]> ids = new ArrayList<>(); for (int[] c : cs) if (c[1] == RelComp.ID) ids.add(c);
        final int[] n = { 0 };
        return r -> { n[0]++; List<int[]> pool = (idFirst > 0 && n[0] <= idFirst * total && !ids.isEmpty()) ? ids : cs; int[] c = pool.get(r.nextInt(pool.size())); return RelComp2.fromInst(RelComp.gen(r, c[0], c[1]), false); };
    }
    static void run(String task, String arch, long seed, int total, int batch, double lr, double idFirst, String out) throws IOException {
        if (task.startsWith("MAIN:C")) throw new IllegalStateException("partitions confirmatoires interdites");
        RelComp2.M m = modelHook != null ? modelHook.apply(arch, seed) : model3(arch, seed); RelComp2.Src src = srcFor(task, idFirst, total); Random r = new Random(seed * 104729L + task.hashCode()), er = new Random(777);
        RelComp2.Src evSrc = srcFor(task, 0, total); List<RelComp2.Ex> te = new ArrayList<>(); for (int i = 0; i < 600; i++) te.add(evSrc.next(er));
        int[] marks = { 2000, 5000, 10000, 20000, 50000, 100000, 200000, 400000 }; double[] stopIfAbove = { 9, 9, 9, 9, 0.685, 0.60, 0.45, 9 }; // règle d'arrêt préenregistrée (perte moyenne de la fenêtre) aux budgets 50k, 100k, 200k
        int steps = total / batch; long t0 = System.nanoTime(); double win = 0; int wn = 0; int mi = 0; int ex = 0; List<Double> winLoss = new ArrayList<>();
        System.out.printf("PARAMS %d task=%s arch=%s seed=%d batch=%d lr=%.4g idFirst=%.2f total=%d%n", m.params(), task, arch, seed, batch, lr, idFirst, total);
        for (int st = 0; st < steps; st++) {
            double l = lr * Math.min(1.0, (st + 1) / 100.0); m.ps.zeroGrad(); double bl = 0;
            for (int b = 0; b < batch; b++) { RelComp2.Ex e = src.next(r); Tape.reset(); Mat lg = m.logits(e.tok); Mat loss = Ops.crossEntropyRows(lg, new int[] { e.target }); bl += loss.scalar(); Tape.backward(loss); }
            m.ps.scaleGrad(1.0 / batch); m.ps.clipGlobalNorm(1.0); if (!m.ps.allFinite()) throw new IllegalStateException("non fini"); m.ps.adamStep(l); win += bl / batch; wn++; ex += batch;
            if (mi < marks.length && ex >= marks[mi]) { double wl = win / wn; System.out.printf("LADDER ex=%d secs=%.0f loss_fenetre=%.4f acc=%.3f%n", ex, (System.nanoTime() - t0) / 1e9, wl, RelComp2.accEx(m, te)); win = 0; wn = 0; if (wl > stopIfAbove[mi]) { System.out.printf("STOP_REGLE ex=%d loss_fenetre=%.4f > seuil %.3f%n", ex, wl, stopIfAbove[mi]); break; } mi++; }
        }
        System.out.printf("TRAIN_DONE secs=%.0f%n", (System.nanoTime() - t0) / 1e9); if (out != null) RelLayout.save(m.ps, out);
    }
    static void selftest() {
        int fails = 0; Random r = new Random(3);
        for (String mode : new String[] { "cn2L4", "cn2I4", "cn2R4", "cn2L6" }) { RelComp2.M m = model3(mode, 1); RelComp.Inst s = RelComp.gen(r, 2, 1); int[] t = RelComp.enc(s, 0, false); Tape.reset(); Mat l = m.logits(t); boolean ok = l.r == 1 && l.c == Rel.VOCAB; m.ps.zeroGrad(); Tape.reset(); Mat lg = m.logits(t); Tape.backward(Ops.crossEntropyRows(lg, new int[] { Rel.OK })); ok &= m.ps.gradNorm() > 0; fails += RelComp2.rep(mode + " : sortie 1×V, gradient non nul, params=" + m.params(), ok); }
        // le regroupement fixe concatène (jetons distincts du groupe donnent des unités distinctes) : permuter deux propriétés de x change l'unité x
        { CNet2 c = (CNet2) model3("cn2I4", 1); RelComp.Inst s = RelComp.gen(r, 0, 0); s.x[0] = 1; s.x[1] = 5; s.x[2] = 7; int[] a = RelComp.enc(s, 0, false); s.x[0] = 5; s.x[1] = 1; int[] b = RelComp.enc(s, 0, false); Tape.reset(); Mat ua = c.unitsOf(c.encode(a)); Tape.reset(); Mat ub = c.unitsOf(c.encode(b)); double dd = 0; for (int j = 0; j < c.d; j++) dd = Math.max(dd, Math.abs(ua.get(2, j) - ub.get(2, j))); fails += RelComp2.rep("impose (concaténation) : permuter deux valeurs de propriétés change l'unité x (écart " + String.format("%.3f", dd) + ")", dd > 1e-3); }
        // cellules tenues à part non utilisées : la source ne produit que des cellules d'entraînement
        { RelComp2.Src s = srcFor("MAIN:D1", 0, 1000); boolean ok = true; int p = RelComp.part("D1"); for (int i = 0; i < 3000; i++) { RelComp2.Ex e = s.next(r); RelComp.Inst q = RelComp.dec(Arrays.copyOf(e.tok, 11 > e.tok.length ? e.tok.length : 10), 0); if (e.tok.length == 10 && RelComp.held(p, q.rel, q.op)) ok = false; } fails += RelComp2.rep("MAIN:D1 : aucune cellule tenue à part n'est tirée", ok); }
        boolean refused = false; try { run("MAIN:C1", "flat", 1, 8, 8, 1e-3, 0, null); } catch (IllegalStateException e) { refused = true; } catch (IOException e) { } fails += RelComp2.rep("partitions confirmatoires refusées", refused);
        System.out.println(fails == 0 ? "SELFTEST_OK" : "SELFTEST_ECHEC " + fails);
    }
    public static void main(String[] a) throws Exception {
        if (a[0].equals("selftest")) selftest(); else run(a[0], a[1], Long.parseLong(a[2]), Integer.parseInt(a[3]), Integer.parseInt(a[4]), Double.parseDouble(a[5]), Double.parseDouble(a[6]), a.length > 7 ? a[7] : null);
    }
}
