package fr.rcrn.icl;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.io.*;
import java.util.*;

/**
 * V20 — COMP4 : évaluation de l'étape A1 sur la partition D2 (jamais utilisée pour concevoir), avec le réglage retenu par COMP3 (lot 32, lr 1e-3 constant après échauffement), exemples uniques, évaluation à poids figés :
 * TRAIN, IID, COMP, CF_IID, CF_COMP, transplantation d'opération, analyse des assignations. COMP/CF_COMP ne sont calculés QU'À LA FIN (les jalons intermédiaires ne montrent que TRAIN/IID/CF_IID).
 */
public final class RelComp5 {
    static void run(String pn, String arch, long seed, int total, int pool, int batch, double lr, String out) throws IOException {
        if (pn.startsWith("C")) throw new IllegalStateException("partitions confirmatoires interdites dans ce protocole"); int p = RelComp.part(pn);
        RelComp.Data d = RelComp.data(p, pool, 300); RelComp2.M m = RelComp4.model(arch, seed); List<RelComp2.Ex> tr = new ArrayList<>(); for (RelComp.Inst s : d.train) tr.add(RelComp2.fromInst(s, false));
        Random ev = new Random(4321); List<RelComp.Inst> trS = new ArrayList<>(), iiS = new ArrayList<>(); for (int i : RelComp2.sub(d.train.size(), 1500, ev)) trS.add(d.train.get(i)); for (int i : RelComp2.sub(d.iid.size(), 1200, ev)) iiS.add(d.iid.get(i)); List<RelComp.Inst[]> cfI = d.cfIid.subList(0, Math.min(600, d.cfIid.size()));
        Random r = new Random(seed * 104729L + p); int steps = total / batch; long t0 = System.nanoTime(); int ex = 0, mark = 0; int[] marks = { 50000, 100000, 200000, 300000 }; double win = 0; int wn = 0;
        System.out.printf("PARAMS %d part=%s arch=%s seed=%d total=%d pool=%d batch=%d lr=%.4g%n", m.params(), pn, arch, seed, total, pool, batch, lr);
        for (int st = 0; st < steps; st++) {
            double l = lr * Math.min(1.0, (st + 1) / 100.0); m.ps.zeroGrad(); double bl = 0;
            for (int b = 0; b < batch; b++) { RelComp2.Ex e = tr.get(r.nextInt(tr.size())); Tape.reset(); Mat loss = Ops.crossEntropyRows(m.logits(e.tok), new int[] { e.target }); bl += loss.scalar(); Tape.backward(loss); }
            m.ps.scaleGrad(1.0 / batch); m.ps.clipGlobalNorm(1.0); if (!m.ps.allFinite()) throw new IllegalStateException("non fini"); m.ps.adamStep(l); win += bl / batch; wn++; ex += batch;
            if (mark < marks.length && ex >= marks[mark]) { int ji = 0; for (RelComp.Inst[] q : cfI) if (RelComp2.okI(m, q[0], false) && RelComp2.okI(m, q[1], false)) ji++; System.out.printf("EV ex=%d secs=%.0f loss_fenetre=%.4f TRAIN=%.3f IID=%.3f CF_IID=%.3f%n", ex, (System.nanoTime() - t0) / 1e9, win / wn, RelComp2.accI(m, trS, false), RelComp2.accI(m, iiS, false), (double) ji / cfI.size()); win = 0; wn = 0; mark++; }
        }
        System.out.println("FINAL " + RelComp2.mainEval(m, d.train.subList(0, Math.min(4800, d.train.size())), d.iid, d.comp, d.cfIid, d.cfComp, false)); StringBuilder sb = new StringBuilder();
        for (int[] c : RelComp.cells(p, true)) { int ok = 0, n = 0; for (RelComp.Inst s : d.comp) if (s.rel == c[0] && s.op == c[1]) { n++; if (RelComp2.okI(m, s, false)) ok++; } sb.append(String.format("%s_%s=%.2f ", RelComp.RN[c[0]], RelComp.ON[c[1]], (double) ok / n)); } System.out.println("CELLS " + sb);
        System.out.println("PATCH " + (m instanceof RelComp2.FlatM ? RelComp2.patchEval(m, p, false, 300) : m instanceof RelComp3.CNet2 ? patchUnits((RelComp3.CNet2) m, p, 300) : "transplantation non implémentée pour cette architecture"));
        if (out != null) RelLayout.save(m.ps, out); System.out.printf("TRAIN_DONE secs=%.0f%n", (System.nanoTime() - t0) / 1e9);
    }
    /** Transplantation d'opération sur les unités de CNet v2 (même protocole que RelComp2.patchEval) : succès = suit le donneur / contrôle (donneur ID) conserve la sortie d'origine. */
    static String patchUnits(RelComp3.CNet2 cn, int part, int n) {
        List<int[]> hc = RelComp.cells(part, true); Random r = new Random(2468); int[] succ = new int[cn.K], ctl = new int[cn.K]; int tot = 0; int[] cd = { Rel.OK, Rel.FAIL };
        for (int i = 0; i < n; i++) {
            int[] c = hc.get(r.nextInt(hc.size())); RelComp.Inst a; RelComp.Inst want; do { a = RelComp.gen(r, c[0], RelComp.ID); want = RelComp.copy(a); want.op = c[1]; want.label = RelComp.oracle(want); } while (want.label == a.label);
            List<Integer> rs = new ArrayList<>(); for (int q = 0; q < RelComp.NR; q++) if (q != c[0] && !RelComp.held(part, q, c[1])) rs.add(q); RelComp.Inst dn = RelComp.gen(r, rs.get(r.nextInt(rs.size())), c[1]), dc = RelComp.gen(r, rs.get(r.nextInt(rs.size())), RelComp.ID);
            int target = want.label == 1 ? Rel.OK : Rel.FAIL, orig = a.label == 1 ? Rel.OK : Rel.FAIL; tot++; Tape.reset(); Mat ud = cn.unitsOf(cn.encode(RelComp.enc(dn, 0, false))); double[][] dd = new double[cn.K][]; for (int k = 0; k < cn.K; k++) dd[k] = ud.copyOfRow(k); Tape.reset(); Mat uc = cn.unitsOf(cn.encode(RelComp.enc(dc, 0, false))); double[][] cc = new double[cn.K][]; for (int k = 0; k < cn.K; k++) cc[k] = uc.copyOfRow(k);
            for (int k = 0; k < cn.K; k++) { Tape.reset(); Mat u1 = cn.unitsOf(cn.encode(RelComp.enc(a, 0, false))); if (RelComp2.argmax(cn.readout(patch(u1, k, dd[k])), cd) == target) succ[k]++; Tape.reset(); Mat u2 = cn.unitsOf(cn.encode(RelComp.enc(a, 0, false))); if (RelComp2.argmax(cn.readout(patch(u2, k, cc[k])), cd) == orig) ctl[k]++; }
        }
        StringBuilder sb = new StringBuilder("transplantOp(suit donneur / contrôle ID conserve) "); for (int k = 0; k < cn.K; k++) sb.append(String.format("U%d:%.2f/%.2f ", k, (double) succ[k] / tot, (double) ctl[k] / tot)); return sb.toString();
    }
    static Mat patch(Mat u, int k, double[] row) { double[][] nm = new double[u.r][u.c], R = new double[u.r][u.c]; for (int i = 0; i < u.r; i++) for (int j = 0; j < u.c; j++) { nm[i][j] = i == k ? 0 : 1; R[i][j] = i == k ? row[j] : 0; } return Ops.add(Ops.mul(u, Ops.constant(nm)), Ops.constant(R)); }
    public static void main(String[] a) throws Exception { run(a[0], a[1], Long.parseLong(a[2]), Integer.parseInt(a[3]), Integer.parseInt(a[4]), Integer.parseInt(a[5]), Double.parseDouble(a[6]), a.length > 7 ? a[7] : null); }
}
