package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V20 — pilote latent minimal (diagnostic, pas LAT-01) sur une configuration RelFact : T0 décision directe, T3 réinjection d'états cachés (COCONUT-like, entraînement de bout en bout SANS curriculum multi-étapes),
 * T4 calcul supplémentaire sans réinjection (n jetons de pause). Perte : entropie croisée du libellé sur la dernière position. Mêmes exemples et pas d'optimisation pour toutes les conditions.
 */
public final class RelLat {
    static final int PAUSE = Rel.MASKC;
    static Mat logitsLast(LatTransformer net, int[] prefix, String cond, int n) {
        if (cond.equals("T3")) { LatTransformer.Out o = net.coconut(prefix, n); return Ops.sliceRows(o.logits, o.logits.r - 1, o.logits.r); }
        int[] p = prefix; if (cond.equals("T4")) { p = Arrays.copyOf(prefix, prefix.length + n); Arrays.fill(p, prefix.length, p.length, PAUSE); }
        Mat l = net.forwardTokens(p); return Ops.sliceRows(l, l.r - 1, l.r);
    }
    static double acc(LatTransformer net, String cond, int n, RelFact.Cfg c, RelFact.Var v, long seed, int N) {
        Random r = new Random(seed); int ok = 0; for (int i = 0; i < N; i++) { int[] lab = new int[1]; int[] s = RelFact.r1(r, c, v, lab); Tape.reset(); Mat l = logitsLast(net, Arrays.copyOf(s, s.length - 1), cond, n); if ((l.get(0, Rel.OK) > l.get(0, Rel.FAIL) ? 1 : 0) == lab[0]) ok++; } return (double) ok / N;
    }
    public static void main(String[] a) {
        String cond = a[0]; int n = Integer.parseInt(a[1]); RelFact.Cfg c = RelFact.cfg(a[2]); long seed = Long.parseLong(a[3]); int total = Integer.parseInt(a[4]);
        LatTransformer net = new LatTransformer(Rel.VOCAB, RelFact.D, 4, RelFact.LAYERS, RelFact.DFF, 160, seed * 7919 + 13); Random r = new Random(seed * 104729L + a[2].hashCode()); int batch = 8, steps = total / batch, ck = Math.max(1, steps / 5); long t0 = System.nanoTime();
        System.out.printf("PARAMS %d cond=%s n=%d cfg=%s seed=%d%n", net.ps.count(), cond, n, a[2], seed);
        for (int st = 0; st < steps; st++) {
            double lr = 2e-3 * Math.min(1.0, (st + 1) / 50.0) * (0.1 + 0.9 * 0.5 * (1 + Math.cos(Math.PI * st / steps))); net.ps.zeroGrad();
            for (int b = 0; b < batch; b++) { int[] lab = new int[1]; int[] s = RelFact.r1(r, c, new RelFact.Var(), lab); Tape.reset(); Mat lg = logitsLast(net, Arrays.copyOf(s, s.length - 1), cond, n); Mat l = Ops.crossEntropyRows(lg, new int[] { s[s.length - 1] }); Tape.backward(l); }
            net.ps.scaleGrad(1.0 / batch); net.ps.clipGlobalNorm(1.0); if (!net.ps.allFinite()) throw new IllegalStateException("non fini"); net.ps.adamStep(lr);
            if ((st + 1) % ck == 0) System.out.printf("EV %s n=%d %s seed=%d ex=%d secs=%.0f acc=%.3f%n", cond, n, a[2], seed, (st + 1) * 8, (System.nanoTime() - t0) / 1e9, acc(net, cond, n, c, new RelFact.Var(), 777, st + 1 == steps ? 300 : 100));
        }
        RelFact.Var cv = new RelFact.Var(); cv.combo = true; RelFact.Var nv = new RelFact.Var(); nv.newv = true;
        System.out.printf("FINAL %s n=%d %s seed=%d acc=%.3f combo=%.3f newv=%.3f secs=%.0f%n", cond, n, a[2], seed, acc(net, cond, n, c, new RelFact.Var(), 778, 300), acc(net, cond, n, c, cv, 779, 300), acc(net, cond, n, c, nv, 780, 300), (System.nanoTime() - t0) / 1e9);
    }
}
