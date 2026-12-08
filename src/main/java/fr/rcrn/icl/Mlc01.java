package fr.rcrn.icl;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — MLC-01 : modèles et entraînement épisodique (décodeur causal ; perte sur la réponse seulement).
 * Régimes : L0 jeu statique (monde fixe, sans étude dans l'entrée) ; L1 épisodique avec compositions inédites ; L2 épisodique sans requêtes compositionnelles (ELEM) ; L3 copie (requête = exemple d'étude).
 * Organisations D0–D3 (même pool) et D4 (épisodes ré-échantillonnés). CLI : Mlc01 selftest | audit | &lt;L0|L1|L2|L3&gt; &lt;graine&gt; &lt;épisodes&gt; [org=D0] [dir]
 */
public final class Mlc01 {
    static final int D = 64, MAXLEN = 320;
    static final class Net { final ParamStore ps = new ParamStore(); final Embedding tok, pos; final AbsNet.CBlk[] bl; final LayerNormLayer ln; final Linear head;
        Net(long seed) { Random r = new Random(seed * 7919 + 55); tok = new Embedding(ps, "tok", MlcWorld.VOC, D, r); pos = new Embedding(ps, "pos", MAXLEN, D, r); bl = new AbsNet.CBlk[4]; for (int i = 0; i < 4; i++) bl[i] = new AbsNet.CBlk(ps, "b" + i, 256, r); ln = new LayerNormLayer(ps, "ln", D); head = new Linear(ps, "head", D, MlcWorld.VOC, r); }
        Mat logits(int[] t) { Mat x = Ops.add(tok.lookup(t), pos.lookup(RelComp2.range(t.length))); double[][] mk = AbsNet.causal(t.length); for (AbsNet.CBlk b : bl) x = b.fwd(x, mk); return head.forward(ln.forward(x)); } }
    /** séquence complète et indice de début de la réponse. */
    static int[][] seq(MlcWorld.Episode e, boolean withSupport) { int[] pre = e.tokens(withSupport); int[] full = new int[pre.length + e.answer.size() + 1]; System.arraycopy(pre, 0, full, 0, pre.length); for (int i = 0; i < e.answer.size(); i++) full[pre.length + i] = e.answer.get(i); full[full.length - 1] = MlcWorld.EOS; return new int[][] { full, { pre.length } }; }
    static Mat loss(Net m, MlcWorld.Episode e, boolean withSupport) { int[][] s = seq(e, withSupport); int[] full = s[0]; int st = s[1][0]; if (full.length > MAXLEN) throw new IllegalStateException("séquence trop longue " + full.length); Mat lg = m.logits(Arrays.copyOfRange(full, 0, full.length - 1)); Mat sel = Ops.sliceRows(lg, st - 1, full.length - 1); int[] tg = Arrays.copyOfRange(full, st, full.length); return Ops.crossEntropyRows(sel, tg); }
    static boolean exact(Net m, MlcWorld.Episode e, boolean withSupport) { int[][] s = seq(e, withSupport); int[] full = s[0]; int st = s[1][0]; Tape.reset(); Mat lg = m.logits(Arrays.copyOfRange(full, 0, full.length - 1)); for (int i = st - 1; i < full.length - 1; i++) { int b = 0; for (int v = 1; v < lg.c; v++) if (lg.get(i, v) > lg.get(i, b)) b = v; if (b != full[i + 1]) return false; } return true; }

    // ---- monde statique (L0) : un seul jeu d'associations ----
    static MlcWorld.Episode staticEp(Random r, boolean heldOnly, boolean heldAllowed) {
        int[] primColor = { 0, 1, 2, 3, -1, -1, -1, -1 }; int[] fwOp = new int[MlcWorld.NF]; fwOp[0] = 0; fwOp[1] = 2; fwOp[2] = 3; int[] prims = { 0, 1, 2, 3 }, fws = { 0, 1, 2 };
        while (true) { int d = heldOnly ? 2 : (r.nextInt(3) == 0 ? 0 : 1 + r.nextInt(2)); MlcWorld.Node q = MlcWorld.tree(r, d, prims, fws, fwOp); boolean held = q.depth() == 2 && q.prim < 0 && q.fw == 2 && q.a != null && q.a.prim < 0 && q.a.fw == 0;   // combinaison retenue : f2 appliquée à un résultat de f0
            if (heldOnly != held && (heldOnly || !heldAllowed)) continue; if (heldOnly && !held) continue; MlcWorld.Episode e = new MlcWorld.Episode(); e.primColor = primColor; e.fwOp = fwOp; e.query = q; e.answer = MlcWorld.eval(q, primColor, fwOp); if (e.answer.size() > 24) continue; e.depth = q.depth(); e.kind = "STATIC"; return e; } }

    static MlcWorld.Episode sample(Random r, String regime) { int level = r.nextBoolean() ? 1 : 2; switch (regime) { case "L2": return MlcWorld.gen(r, level, 1, level >= 2); case "L3": return MlcWorld.gen(r, level, 4, level >= 2); default: return MlcWorld.gen(r, level, 0, level >= 2); } }

    public static void main(String[] a) throws Exception {
        if (a[0].equals("selftest")) { MlcTest.selftest(); return; }
        if (a[0].equals("audit")) { System.out.println(MlcTest.audit()); return; }
        String regime = a[0]; long seed = Long.parseLong(a[1]); int episodes = Integer.parseInt(a[2]); String org = "D4"; for (int i = 3; i < a.length; i++) if (a[i].startsWith("org=")) org = a[i].substring(4);
        Net m = new Net(seed); Random r = new Random(seed * 104729L + 9); int batch = 8, steps = episodes / batch, ck = Math.max(1, steps / 6); long t0 = System.nanoTime(); double win = 0; int wn = 0; boolean support = !regime.equals("L0");
        List<MlcWorld.Episode> stream = null; if (!regime.equals("L0") && !org.equals("D4")) { List<MlcWorld.Unit> pool = new ArrayList<>(); Random pr = new Random(seed * 31 + 1); for (int i = 0; i < episodes / 3; i++) pool.add(MlcWorld.unit(pr, i % 2 == 0 ? 1 : 2)); stream = MlcWorld.organize(pool, org, new Random(seed * 17 + 2)); }
        System.out.printf("PARAMS %d regime=%s seed=%d episodes=%d org=%s updates=%d%n", m.ps.count(), regime, seed, episodes, org, steps);
        for (int st = 0; st < steps; st++) { double lr = 1e-3 * Math.min(1.0, (st + 1) / 100.0); m.ps.zeroGrad(); double bl = 0;
            for (int b = 0; b < batch; b++) { MlcWorld.Episode e = stream != null ? stream.get((st * batch + b) % stream.size()) : regime.equals("L0") ? staticEp(r, false, false) : sample(r, regime); Tape.reset(); Mat l = loss(m, e, support); bl += l.scalar(); Tape.backward(l); }
            m.ps.scaleGrad(1.0 / batch); m.ps.clipGlobalNorm(1.0); if (!m.ps.allFinite()) throw new IllegalStateException("non fini"); m.ps.adamStep(lr); win += bl / batch; wn++;
            if ((st + 1) % ck == 0) { System.out.printf("EV ep=%d secs=%.0f loss=%.4f%n", (st + 1) * batch, (System.nanoTime() - t0) / 1e9, win / wn); win = 0; wn = 0; } }
        System.out.printf("FINAL regime=%s params=%d secs=%.0f%n", regime, m.ps.count(), (System.nanoTime() - t0) / 1e9);
        // évaluations : épisodes indépendants (graines fixes)
        String[] kn = { "NEW", "ELEM", "DEEP", "FAM", "COPY" }; int[] kinds = { 0, 1, 2, 3, 4 }; int N = 150;
        for (int ki = 0; ki < kinds.length; ki++) for (int lv = 1; lv <= 2; lv++) { Random q = new Random(1000 + ki * 10 + lv); int ok = 0, base = 0, tot = 0; for (int i = 0; i < N; i++) { MlcWorld.Episode e = MlcWorld.gen(q, lv, kinds[ki], lv >= 2); tot++; if (exact(m, e, support)) ok++; if (MlcWorld.refCopyNearest(e).equals(e.answer)) base++; } System.out.printf("TEST %s niveau=%d exact=%.3f copie_voisine=%.3f%n", kn[ki], lv, (double) ok / tot, (double) base / tot); }
        if (regime.equals("L0")) { Random q = new Random(5); int ok = 0, okS = 0; for (int i = 0; i < 150; i++) { if (exact(m, staticEp(q, true, true), false)) ok++; if (exact(m, staticEp(q, false, false), false)) okS++; } System.out.printf("STATIC combinaisons_retenues=%.3f entrainement_distribution=%.3f%n", (double) ok / 150, (double) okS / 150); } }
}
