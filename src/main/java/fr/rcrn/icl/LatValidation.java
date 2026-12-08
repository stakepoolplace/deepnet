package fr.rcrn.icl;

import fr.rcrn.evaluation.baseline.SequenceTransformer;
import fr.rcrn.neural.ad.*;

import java.util.*;

/** V20 LAT-01 : validation des modifications minimales (LatTransformer) — équivalence avec SequenceTransformer, injection continue, causalité, gradients à travers les étapes latentes, positions, soft embedding, stabilité. */
public final class LatValidation {
    static int pass = 0, fail = 0;
    static void check(String n, boolean ok, String info) { if (ok) pass++; else fail++; System.out.printf("%-92s %s %s%n", n, ok ? "OK" : "ÉCHEC", info); }
    static double ce(Mat logitsRow, int target) { Mat l = Ops.crossEntropy(logitsRow, target); return l.scalar(); }
    public static int run() {
        pass = 0; fail = 0; Random r = new Random(3); int V = 14, D = 16, H = 2, L = 2, F = 32, M = 40;
        SequenceTransformer s = new SequenceTransformer(V, D, H, L, F, M, 9); LatTransformer m = new LatTransformer(V, D, H, L, F, M, 123); m.ps.restore(s.ps.snapshot());
        int[] t = new int[12]; for (int i = 0; i < t.length; i++) t[i] = r.nextInt(V);
        Tape.reset(); Mat a = s.forward(t); Tape.reset(); Mat b = m.forwardTokens(t); double md = 0; for (int i = 0; i < a.v.length; i++) md = Math.max(md, Math.abs(a.v[i] - b.v[i]));
        check("équivalence : mêmes poids ⇒ mêmes logits que SequenceTransformer (entrées par jetons)", md < 1e-12, "écart max " + md);
        Tape.reset(); LatTransformer.Out o = m.forwardEmb(m.embedTokens(t)); check("états cachés accessibles : forme [T × d], finis", o.hidden.r == t.length && o.hidden.c == D && Arrays.stream(o.hidden.v).allMatch(Double::isFinite), o.hidden.r + "×" + o.hidden.c);
        // causalité avec une entrée continue injectée en fin de séquence
        Tape.reset(); Mat x0 = m.embedTokens(t); LatTransformer.Out base = m.forwardEmb(x0); double[] vec = new double[D]; for (int i = 0; i < D; i++) vec[i] = r.nextGaussian(); Mat inj = Ops.add(Mat.row(vec), m.positionRow(t.length));
        Tape.reset(); Mat x1 = Ops.concatRows(List.of(m.embedTokens(t), inj)); LatTransformer.Out ext = m.forwardEmb(x1); double dm = 0; for (int i = 0; i < t.length; i++) for (int j = 0; j < V; j++) dm = Math.max(dm, Math.abs(base.logits.get(i, j) - ext.logits.get(i, j)));
        check("causalité : injecter un vecteur continu à la position T ne change pas les logits des positions < T", dm < 1e-12, "écart max " + dm);
        // positions : une étape COCONUT = h_{T-1} + pos[T]
        Tape.reset(); LatTransformer.Out c1 = m.coconut(t, 1); Tape.reset(); Mat xb = m.embedTokens(t); LatTransformer.Out ob = m.forwardEmb(xb); Mat hrow = Ops.sliceRows(ob.hidden, t.length - 1, t.length); Mat man = Ops.concatRows(List.of(xb, Ops.add(hrow, m.positionRow(t.length)))); LatTransformer.Out om = m.forwardEmb(man);
        double dp = 0; for (int i = 0; i < c1.logits.v.length; i++) dp = Math.max(dp, Math.abs(c1.logits.v[i] - om.logits.v[i])); check("positions des étapes latentes : étape k = position T+k (reconstruction manuelle identique)", dp < 1e-12, "écart " + dp);
        // gradients à travers les étapes latentes : différences finies sur quelques composantes (COCONUT et Soft Thinking, 2 étapes)
        for (String mode : new String[] { "coconut", "soft" }) {
            Tape.reset(); m.ps.zeroGrad(); LatTransformer.Out lo = mode.equals("coconut") ? m.coconut(t, 2) : m.softThinking(t, 2, 6, 1.0); Tape.backward(Ops.crossEntropy(Ops.sliceRows(lo.logits, lo.logits.r - 1, lo.logits.r), 3)); List<Param> ps = m.ps.all(); Map<Param, double[]> an = new HashMap<>(); for (Param p : ps) an.put(p, p.g.clone());
            double worst = 0; for (int k = 0; k < 20; k++) { Param p = ps.get(r.nextInt(ps.size())); int i = r.nextInt(p.v.length); double old = p.v[i], eps = 1e-5;
                p.v[i] = old + eps; Tape.reset(); LatTransformer.Out lp = mode.equals("coconut") ? m.coconut(t, 2) : m.softThinking(t, 2, 6, 1.0); double l1 = ce(Ops.sliceRows(lp.logits, lp.logits.r - 1, lp.logits.r), 3);
                p.v[i] = old - eps; Tape.reset(); LatTransformer.Out lm = mode.equals("coconut") ? m.coconut(t, 2) : m.softThinking(t, 2, 6, 1.0); double l2 = ce(Ops.sliceRows(lm.logits, lm.logits.r - 1, lm.logits.r), 3); p.v[i] = old;
                double num = (l1 - l2) / (2 * eps), ana = an.get(p)[i]; worst = Math.max(worst, Math.abs(num - ana) / Math.max(1e-6, Math.abs(num) + Math.abs(ana))); }
            check("gradients à travers 2 étapes latentes (" + mode + ") = différences finies (20 composantes)" + (mode.equals("soft") ? " [le choix des n meilleurs est un indice discret : gradient du mélange seulement]" : ""), worst < 1e-3, "erreur relative max " + worst);
        }
        // soft embedding : probabilités, convexité, températures
        Tape.reset(); LatTransformer.Out q = m.forwardEmb(m.embedTokens(t)); Mat lr = Ops.sliceRows(q.logits, t.length - 1, t.length); double[] p = m.probs(lr, 4, 1.0); double sum = 0; int nz = 0; for (double x : p) { sum += x; if (x > 0) nz++; }
        check("Soft Thinking : probabilités = softmax tronquée aux n meilleurs puis renormalisée (somme 1, support ≤ n)", Math.abs(sum - 1) < 1e-12 && nz <= 4, "somme " + sum + " ; support " + nz);
        Tape.reset(); Mat e = m.softEmbed(lr, 4, 1.0); Mat all = m.tokenRows(java.util.stream.IntStream.range(0, V).toArray()); double maxNorm = 0; for (int i = 0; i < V; i++) { double n2 = 0; for (int j = 0; j < D; j++) n2 += all.get(i, j) * all.get(i, j); maxNorm = Math.max(maxNorm, Math.sqrt(n2)); }
        double en = 0; for (double x : e.v) en += x * x; en = Math.sqrt(en); check("mélange pondéré : norme ≤ plus grande norme d'embedding de jeton (enveloppe convexe)", en <= maxNorm + 1e-9, String.format("norme du mélange %.3f ≤ %.3f", en, maxNorm));
        Tape.reset(); Mat cold = m.softEmbed(lr, 4, 1e-3); int am = 0; for (int j = 1; j < V; j++) if (lr.get(0, j) > lr.get(0, am)) am = j; double dc = 0; for (int j = 0; j < D; j++) dc = Math.max(dc, Math.abs(cold.get(0, j) - all.get(am, j))); check("température → 0 : le mélange tend vers l'embedding du jeton le plus probable", dc < 1e-6, "écart " + dc);
        // normes et stabilité : état caché (après LayerNorm) vs embedding de jeton ; 8 étapes
        double hn = 0; for (int j = 0; j < D; j++) hn += q.hidden.get(t.length - 1, j) * q.hidden.get(t.length - 1, j); hn = Math.sqrt(hn); double tn = 0; for (int i = 0; i < V; i++) { double n2 = 0; for (int j = 0; j < D; j++) n2 += all.get(i, j) * all.get(i, j); tn += Math.sqrt(n2) / V; }
        System.out.printf("%-92s %s %s%n", "information : norme de l'état caché (après LayerNorm) vs norme moyenne d'un embedding de jeton (écart d'échelle attendu à l'entraînement)", "—", String.format("%.2f contre %.2f (rapport %.1f)", hn, tn, hn / tn));
        boolean fin = true; Tape.reset(); LatTransformer.Out c8 = m.coconut(t, 8); fin &= Arrays.stream(c8.logits.v).allMatch(Double::isFinite); Tape.reset(); LatTransformer.Out s8 = m.softThinking(t, 8, 6, 1.0); fin &= Arrays.stream(s8.logits.v).allMatch(Double::isFinite);
        check("stabilité numérique : 8 étapes latentes (COCONUT et Soft Thinking), logits finis", fin, "");
        // action discrète finale
        int[] allowed = { 4, 5 }; Tape.reset(); LatTransformer.Out fo = m.coconut(t, 2); int best = allowed[0]; for (int a2 : allowed) if (fo.logits.get(fo.logits.r - 1, a2) > fo.logits.get(fo.logits.r - 1, best)) best = a2; check("action discrète finale : argmax restreint aux actions légales après les étapes latentes", best == 4 || best == 5, "action " + best);
        return fail;
    }
    public static void main(String[] a) { int f = run(); System.out.println("TESTS LAT : " + pass + " OK, " + f + " échec"); System.exit(f == 0 ? 0 : 1); }
}
