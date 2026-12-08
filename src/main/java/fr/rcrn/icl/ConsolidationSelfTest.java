package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;

import java.io.File;
import java.util.*;

/** Tests techniques obligatoires du composant de consolidation (addendum EWC §16) : modèle softmax linéaire minuscule à solution analytique + réseau réel (RelLayout.Net) pour l'invariance des poids. */
public final class ConsolidationSelfTest {
    static int fails = 0, passes = 0;
    static void check(String n, boolean ok, String d) { if (ok) passes++; else fails++; System.out.println((ok ? "PASS " : "FAIL ") + n + (d.isEmpty() ? "" : " : " + d)); }

    /** logits = X W + b ; deux « têtes » (lignes) en option pour le masque de perte. */
    static final class Tiny {
        final ParamStore ps = new ParamStore(); final Param W, b; final int in, V;
        Tiny(int in, int V, long seed) { this.in = in; this.V = V; Random r = new Random(seed); W = ps.add(Param.normal("t.W", in, V, 0.7, r)); b = ps.add(Param.normal("t.b", 1, V, 0.3, r)); }
        Mat logits(double[] x) { return Ops.addRow(Ops.matmul(Mat.of(new double[][] { x }), W), b); }
    }
    static Consolidation.FisherData data(Tiny m, double[][] xs, int[] ys) {
        return new Consolidation.FisherData() { public int size() { return xs.length; } public Mat logits(int i) { return m.logits(xs[i]); } public int[] rows(int i) { return new int[] { 0 }; } public int[] observed(int i) { return new int[] { ys[i] }; } };
    }
    static double[] softmax(double[] z) { double mx = Double.NEGATIVE_INFINITY; for (double v : z) mx = Math.max(mx, v); double s = 0; double[] p = new double[z.length]; for (int i = 0; i < z.length; i++) { p[i] = Math.exp(z[i] - mx); s += p[i]; } for (int i = 0; i < p.length; i++) p[i] /= s; return p; }
    static double maxDiff(Map<String, double[]> a, Map<String, double[]> b) { double d = 0; for (String k : a.keySet()) for (int i = 0; i < a.get(k).length; i++) d = Math.max(d, Math.abs(a.get(k)[i] - b.get(k)[i])); return d; }

    public static void main(String[] args) throws Exception {
        Random r = new Random(7);
        // 1. pénalité et gradient nuls au point d'ancrage
        Tiny m = new Tiny(3, 4, 1); double[][] xs = { { 1, 0.5, -1 }, { -0.5, 2, 0.3 } }; int[] ys = { 1, 3 }; Consolidation c = new Consolidation(m.ps).lambda(5.0);
        Map<String, double[]> F = c.estimateFisher(data(m, xs, ys), 200, Consolidation.Estimator.SAMPLED, Consolidation.Unit.TOKEN, 3); c.consolidate(F, "A");
        check("pénalité nulle au point d'ancrage", c.penalty() == 0.0, "");
        m.ps.zeroGrad(); c.addGradient(); check("gradient EWC nul au point d'ancrage", m.ps.gradNorm() == 0.0, "");
        // 2. différences finies du gradient analytique (λ par groupe inclus)
        c.groupMultiplier("t.b", 0.3); for (Param p : m.ps.all()) for (int i = 0; i < p.v.length; i++) p.v[i] += 0.4 * r.nextGaussian();
        m.ps.zeroGrad(); c.addGradient(); double worst = 0; double h = 1e-6; for (Param p : m.ps.all()) for (int i = 0; i < p.v.length; i++) { double v0 = p.v[i]; p.v[i] = v0 + h; double pp = c.penalty(); p.v[i] = v0 - h; double pm = c.penalty(); p.v[i] = v0; double num = (pp - pm) / (2 * h); worst = Math.max(worst, Math.abs(num - p.g[i]) / (1e-9 + Math.abs(num) + Math.abs(p.g[i]))); }
        check("gradient analytique = différences finies (erreur relative max)", worst < 1e-5, String.format("%.2e", worst));
        // 3. λ = 0 équivalent à l'apprentissage normal
        { Tiny a = new Tiny(3, 4, 5), b2 = new Tiny(3, 4, 5); Consolidation z = new Consolidation(b2.ps).lambda(0.0); z.consolidate(z.estimateFisher(data(b2, xs, ys), 50, Consolidation.Estimator.EMPIRICAL, Consolidation.Unit.TOKEN, 1), "A"); for (Param p : b2.ps.all()) for (int i = 0; i < p.v.length; i++) p.v[i] += 0.3;
          for (Param p : a.ps.all()) for (int i = 0; i < p.v.length; i++) p.v[i] += 0.3;
          for (int s = 0; s < 30; s++) for (Tiny t : new Tiny[] { a, b2 }) { t.ps.zeroGrad(); for (int k = 0; k < 2; k++) { Tape.reset(); Tape.backward(Ops.crossEntropyRows(t.logits(xs[k]), new int[] { ys[k] })); } t.ps.scaleGrad(0.5); if (t == b2) z.addGradient(); t.ps.clipGlobalNorm(1.0); t.ps.adamStep(1e-2); }
          boolean same = true; for (int k = 0; k < a.ps.all().size(); k++) if (!Arrays.equals(a.ps.all().get(k).v, b2.ps.all().get(k).v)) same = false; check("λ = 0 : trajectoire identique à l'apprentissage sans consolidation", same, ""); }
        // 4. la Fisher ne modifie ni les poids ni les gradients présents
        { Tiny t = new Tiny(3, 4, 9); t.ps.zeroGrad(); Tape.reset(); Tape.backward(Ops.crossEntropyRows(t.logits(xs[0]), new int[] { 2 })); List<double[]> w0 = t.ps.snapshot(); double[] g0 = t.W.g.clone(); Consolidation z = new Consolidation(t.ps); z.estimateFisher(data(t, xs, ys), 100, Consolidation.Estimator.SAMPLED, Consolidation.Unit.SEQUENCE, 2);
          boolean wsame = true; List<double[]> w1 = t.ps.snapshot(); for (int k = 0; k < w0.size(); k++) if (!Arrays.equals(w0.get(k), w1.get(k))) wsame = false; check("estimation de Fisher : poids inchangés", wsame, ""); check("estimation de Fisher : gradients préexistants conservés", Arrays.equals(g0, t.W.g), ""); }
        // 5. Fisher finie et ≥ 0 ; estimateur SAMPLED = valeur analytique x_i² p_j (1 − p_j) pour un softmax linéaire ; EMPIRICAL ≠ SAMPLED
        { Tiny t = new Tiny(3, 4, 11); double[][] x1 = { { 1.0, -0.5, 2.0 } }; Consolidation z = new Consolidation(t.ps); Map<String, double[]> Fs = z.estimateFisher(data(t, x1, new int[] { 0 }), 40000, Consolidation.Estimator.SAMPLED, Consolidation.Unit.TOKEN, 5); Map<String, double[]> Fe = z.estimateFisher(data(t, x1, new int[] { 0 }), 200, Consolidation.Estimator.EMPIRICAL, Consolidation.Unit.TOKEN, 5);
          boolean fin = true; for (double[] a : Fs.values()) for (double v : a) if (v < 0 || Double.isNaN(v) || Double.isInfinite(v)) fin = false; check("Fisher finie et non négative", fin, "");
          Tape.reset(); double[] p = softmax(t.logits(x1[0]).v.clone()); double err = 0; for (int i = 0; i < 3; i++) for (int j = 0; j < 4; j++) { double an = x1[0][i] * x1[0][i] * p[j] * (1 - p[j]); err = Math.max(err, Math.abs(Fs.get("t.W")[i * 4 + j] - an) / (an + 1e-6)); }
          check("Fisher échantillonnée = Fisher analytique du softmax linéaire (40 000 tirages, erreur relative max)", err < 0.06, String.format("%.3f", err)); check("Fisher empirique ≠ Fisher échantillonnée (même modèle, une cible observée)", maxDiff(Fs, Fe) > 1e-3, String.format("écart %.3f", maxDiff(Fs, Fe)));
          // 6. carrés par échantillon, pas carré du gradient moyen : deux exemples de gradients opposés
          Tiny u = new Tiny(1, 2, 13); u.W.v[0] = 0; u.W.v[1] = 0; u.b.v[0] = 0; u.b.v[1] = 0; double[][] xo = { { 1.0 }, { -1.0 } }; int[] yo = { 0, 0 }; Consolidation zz = new Consolidation(u.ps); Map<String, double[]> Fo = zz.estimateFisher(data(u, xo, yo), 2, Consolidation.Estimator.EMPIRICAL, Consolidation.Unit.TOKEN, 1);
          boolean nonzero = Fo.get("u.W".replace("u.", "t.") ).length > 0 && Fo.get("t.W")[0] > 0; check("carré par échantillon : gradients opposés ne s'annulent pas (F > 0)", nonzero, String.format("F=%.4f", Fo.get("t.W")[0])); }
        // 7. Online EWC : F* = γ F* + F ; ancre mise à jour ; stockage constant
        { Tiny t = new Tiny(3, 4, 15); Consolidation z = new Consolidation(t.ps).mode(Consolidation.Mode.ONLINE, 0.9).lambda(1.0).normalization(Consolidation.Norm.NONE); Map<String, double[]> F1 = z.estimateFisher(data(t, xs, ys), 100, Consolidation.Estimator.SAMPLED, Consolidation.Unit.TOKEN, 1); z.consolidate(F1, "A"); long mem1 = z.memoryDoubles();
          for (Param p : t.ps.all()) for (int i = 0; i < p.v.length; i++) p.v[i] += 0.2; Map<String, double[]> F2 = z.estimateFisher(data(t, xs, ys), 100, Consolidation.Estimator.SAMPLED, Consolidation.Unit.TOKEN, 2); z.consolidate(F2, "B"); z.consolidate(F2, "C"); // C : F* = γ(γF1+F2)+F2
          Map<String, double[]> cum = z.cumulativeFisher(); double err = 0; for (String k : F1.keySet()) for (int i = 0; i < F1.get(k).length; i++) { double exp = 0.9 * (0.9 * F1.get(k)[i] + F2.get(k)[i]) + F2.get(k)[i]; err = Math.max(err, Math.abs(cum.get(k)[i] - exp)); }
          check("Online EWC : accumulation exacte F* = γ F* + F (erreur max)", err < 1e-12, String.format("%.1e", err)); check("Online EWC : stockage constant (1 enregistrement, mémoire identique après 3 consolidations)", z.records() == 1 && z.memoryDoubles() == mem1, z.memoryDoubles() + " doubles"); Consolidation cl = new Consolidation(t.ps).mode(Consolidation.Mode.CLASSIC, 1.0); cl.consolidate(F1, "A"); cl.consolidate(F2, "B"); cl.consolidate(F2, "C"); check("EWC classique : stockage linéaire en nombre de tâches (3 enregistrements)", cl.records() == 3 && cl.memoryDoubles() == 3 * mem1, ""); }
        // 8. sauvegarde / restauration reproductibles
        { Tiny t = new Tiny(3, 4, 17); Consolidation z = new Consolidation(t.ps).mode(Consolidation.Mode.ONLINE, 0.8).lambda(3.0).normalization(Consolidation.Norm.MEAN).groupMultiplier("t.b", 2.0); z.consolidate(z.estimateFisher(data(t, xs, ys), 60, Consolidation.Estimator.SAMPLED, Consolidation.Unit.TOKEN, 4), "A");
          File f = File.createTempFile("cons", ".bin"); z.save(f); Tiny t2 = new Tiny(3, 4, 17); Consolidation z2 = new Consolidation(t2.ps); z2.restore(f); for (Param p : t.ps.all()) for (int i = 0; i < p.v.length; i++) p.v[i] += 0.25; for (int k = 0; k < t.ps.all().size(); k++) System.arraycopy(t.ps.all().get(k).v, 0, t2.ps.all().get(k).v, 0, t.ps.all().get(k).v.length);
          t.ps.zeroGrad(); t2.ps.zeroGrad(); z.addGradient(); z2.addGradient(); boolean same = Math.abs(z.penalty() - z2.penalty()) < 1e-12; for (int k = 0; k < t.ps.all().size(); k++) if (!Arrays.equals(t.ps.all().get(k).g, t2.ps.all().get(k).g)) same = false; check("sauvegarde/restauration : pénalité et gradient identiques", same && z2.lambdaFor("t.b") == z.lambdaFor("t.b"), ""); f.delete(); }
        // 9. paramètres partagés (même objet ajouté deux fois) : pas de double comptage ; paramètres gelés ; masque de perte ; nouveaux paramètres
        { ParamStore ps = new ParamStore(); Param p = ps.add(Param.constant("s.p", 1, 3, 1.0)); ps.add(p); Consolidation z = new Consolidation(ps).lambda(2.0); Map<String, double[]> Fx = new LinkedHashMap<>(); Fx.put("s.p", new double[] { 1, 1, 1 }); z.consolidate(Fx, "A"); p.v[0] += 1.0; check("paramètre partagé (ajouté 2 fois) compté une seule fois : pénalité ½·2·1·1² = 1", Math.abs(z.penalty() - 1.0) < 1e-12, String.format("%.4f", z.penalty()));
          ps.zeroGrad(); z.addGradient(); check("paramètre partagé : gradient EWC = λ F Δ = 2 (non doublé)", Math.abs(p.g[0] - 2.0) < 1e-12, String.format("%.4f", p.g[0]));
          z.freeze("s."); p.v[1] += 5; ps.zeroGrad(); z.addGradient(); check("paramètres gelés : pas de gradient EWC et gradients masqués", p.g[1] == 0.0 && z.penalty() == 0.0, ""); z.enforceFrozen(); check("paramètres gelés : valeurs restaurées par enforceFrozen", Math.abs(p.v[1] - 1.0) < 1e-12, ""); z.unfreezeAll();
          ParamStore ps2 = new ParamStore(); Param a = ps2.add(Param.constant("m.a", 1, 2, 0.0)); Consolidation z3 = new Consolidation(ps2).lambda(1.0); Map<String, double[]> Fa = new LinkedHashMap<>(); Fa.put("m.a", new double[] { 1, 1 }); z3.consolidate(Fa, "A"); a.v[0] = 1.0; double before = z3.penalty(); Param nw = ps2.add(Param.constant("m.new", 1, 2, 3.0)); nw.v[0] = 7.0; check("nouveaux paramètres (architecture enrichie) : pénalité inchangée, non pénalisés avant consolidation", Math.abs(z3.penalty() - before) < 1e-12, ""); ps2.zeroGrad(); z3.addGradient(); check("nouveaux paramètres : gradient EWC nul", nw.g[0] == 0.0 && nw.g[1] == 0.0, ""); }
        { Tiny t = new Tiny(2, 3, 21); // masque de perte : seule la ligne 1 est supervisée ; la ligne 0 dépend d'autres paramètres
          ParamStore ps = new ParamStore(); Param W0 = ps.add(Param.normal("k.W0", 2, 3, 0.5, new Random(1))), W1 = ps.add(Param.normal("k.W1", 2, 3, 0.5, new Random(2))); Consolidation z = new Consolidation(ps);
          Consolidation.FisherData d = new Consolidation.FisherData() { public int size() { return 1; } public Mat logits(int i) { Mat x = Mat.of(new double[][] { { 1, 2 } }); return Ops.concatRows(Arrays.asList(Ops.matmul(x, W0), Ops.matmul(x, W1))); } public int[] rows(int i) { return new int[] { 1 }; } public int[] observed(int i) { return new int[] { 0 }; } };
          Map<String, double[]> Fm = z.estimateFisher(d, 50, Consolidation.Estimator.SAMPLED, Consolidation.Unit.TOKEN, 1); double s0 = 0, s1 = 0; for (double v : Fm.get("k.W0")) s0 += v; for (double v : Fm.get("k.W1")) s1 += v; check("masque de perte : Fisher nulle pour les paramètres de la ligne non supervisée", s0 == 0.0 && s1 > 0, String.format("W0=%.3g W1=%.3g", s0, s1)); }
        // 10. normalisation et contrôles (uniforme, permutée)
        { Tiny t = new Tiny(3, 4, 23); Consolidation z = new Consolidation(t.ps).normalization(Consolidation.Norm.MEAN).lambda(1.0); Map<String, double[]> F0 = z.estimateFisher(data(t, xs, ys), 100, Consolidation.Estimator.SAMPLED, Consolidation.Unit.TOKEN, 1); z.consolidate(F0, "A"); Map<String, double[]> cf = z.cumulativeFisher(); double s = 0; long n = 0; for (double[] a : cf.values()) for (double v : a) { s += v; n++; } check("normalisation MEAN : Fisher moyenne = 1", Math.abs(s / n - 1.0) < 1e-12, ""); Map<String, double[]> pm = z.permutedFisher(F0, 3); double sa = 0, sb = 0; for (double[] a : F0.values()) for (double v : a) sa += v; for (double[] a : pm.values()) for (double v : a) sb += v; check("Fisher permutée : même somme, association détruite", Math.abs(sa - sb) < 1e-12 && maxDiff(F0, pm) > 0, ""); }
        // 11. stabilité numérique : λ et F très grands, écarts grands
        { Tiny t = new Tiny(3, 4, 25); Consolidation z = new Consolidation(t.ps).lambda(1e9); Map<String, double[]> Fb = new LinkedHashMap<>(); for (Param p : t.ps.all()) { double[] f = new double[p.v.length]; Arrays.fill(f, 1e6); Fb.put(p.name, f); } z.consolidate(Fb, "A"); for (Param p : t.ps.all()) for (int i = 0; i < p.v.length; i++) p.v[i] += 1e3; t.ps.zeroGrad(); z.addGradient(); boolean fin = Double.isFinite(z.penalty()) && t.ps.allFinite(); t.ps.clipGlobalNorm(1.0); t.ps.adamStep(1e-3); check("stabilité numérique (λ=1e9, F=1e6, Δ=1e3) : finis ; clipping + Adam bornent le pas", fin && t.ps.allFinite(), ""); }
        // 12. sur un réseau réel : l'estimation de Fisher ne modifie pas les poids (RelLayout.Net, tâche REL_ID)
        { RelComp2.M net = RelComp3.model3("flat", 1); Random rr = new Random(1); List<RelComp2.Ex> ex = new ArrayList<>(); for (int i = 0; i < 30; i++) ex.add(RelComp2.fromInst(RelComp.gen(rr, rr.nextInt(6), 0), false)); List<double[]> w0 = net.ps.snapshot(); Consolidation z = new Consolidation(net.ps);
          Map<String, double[]> Fr = z.estimateFisher(new Consolidation.FisherData() { public int size() { return ex.size(); } public Mat logits(int i) { return net.logits(ex.get(i).tok); } public int[] rows(int i) { return new int[] { 0 }; } public int[] observed(int i) { return new int[] { ex.get(i).target }; } }, 30, Consolidation.Estimator.SAMPLED, Consolidation.Unit.SEQUENCE, 3);
          boolean same = true; List<double[]> w1 = net.ps.snapshot(); for (int k = 0; k < w0.size(); k++) if (!Arrays.equals(w0.get(k), w1.get(k))) same = false; boolean fin = true; double tot = 0; for (double[] a : Fr.values()) for (double v : a) { if (!(v >= 0) || Double.isInfinite(v)) fin = false; tot += v; } check("réseau réel (flat, 118 917 paramètres) : poids inchangés, Fisher finie ≥ 0, non nulle (somme " + String.format("%.3g", tot) + ")", same && fin && tot > 0, ""); }
        System.out.println(fails == 0 ? "SELFTEST_OK (" + passes + " contrôles)" : "SELFTEST_ECHEC (" + fails + " échecs sur " + (fails + passes) + ")");
    }
}
