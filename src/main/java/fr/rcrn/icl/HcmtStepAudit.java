package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;
import java.util.*;

/**
 * §9 de la directive V21 du 2026-12-08 — audit des pas d'optimisation EN COURS d'entraînement, avec l'état RÉEL d'Adam (moments m1, m2, compteur global),
 * sur un JUMEAU du modèle (le modèle entraîné, son générateur et son état auxiliaire ne sont pas touchés ; vérifié bit à bit par HcmtStepAuditTest).
 *
 * Pour chaque type A ∈ {COMP, ASSOC, CTX} : K = 4 lots indépendants de 16 épisodes (générateur propre à l'audit) ; b0 = lot « propre » qui produit le pas.
 *  - gradients : norme, cosinus intra-type (6 paires de lots), cosinus inter-types (16 paires), échelle de bruit simple B_bruit = 16·σ²/|ḡ|²
 *    (σ² = variance du gradient d'un lot de 16 entre les K lots ; B_bruit ≫ 16 : le gradient d'un lot est surtout du bruit) ;
 *  - domination d'objectif : norme du gradient de la seule perte « tok » contre la seule perte « ans » (lot b0, tous paramètres et lv1.tree) ;
 *  - pas hypothétiques d'Adam au compteur réel t+1, gradient écrêté à la norme 1 comme à l'entraînement : Δ0 (moments seuls, g = 0) et Δ_A (g = g_A(b0)) ;
 *    la part attribuable au lot est Δ_A − Δ0 ; témoin SGD : −g_A normalisé à |Δ_A − Δ0| ;
 *  - ΔL (perte totale et perte « ans ») après chaque pas, sur le lot propre b0 et sur les lots indépendants b1–b3 de chaque type.
 * Référence de bruit (préenregistrée dans PREREGISTRATION_V21_HCMT_GRADDIAG.md) : pour une paire (A, B), cos_bruit = moyenne des cosinus intra-type de A et de B.
 */
public final class HcmtStepAudit {
    private HcmtStepAudit() { }
    static final String[] T = { HcmtWorld.COMP, HcmtWorld.ASSOC, HcmtWorld.CTX };
    static final int K = 4, NB = 16;

    static Hcmt twin(Hcmt m) { Hcmt t = new Hcmt(m.cfg, m.seed); Hcmt.copyParams(m, t); t.ema = m.ema; for (double[] v : m.bank) t.bank.addLast(v.clone()); return t; }

    static double[][] grad(Hcmt t, Object[] aux, List<Hcmt.In> b, boolean[] only) { List<Param> ps = t.ps.all(); t.ps.zeroGrad();
        for (Hcmt.In e : b) { t.restoreAux(aux); Tape.reset(); Mat l = t.loss(e, new Random(1), null, only); if (l != null) Tape.backward(l); }
        double[][] g = new double[ps.size()][]; for (int i = 0; i < ps.size(); i++) { g[i] = ps.get(i).g.clone(); for (int k = 0; k < g[i].length; k++) g[i][k] /= b.size(); } t.ps.zeroGrad(); Tape.reset(); return g; }
    /** {perte totale, perte ans} moyennes sur le lot. */
    static double[] lossOf(Hcmt t, Object[] aux, List<Hcmt.In> b) { double tot = 0, ans = 0; for (Hcmt.In e : b) { t.restoreAux(aux); Tape.reset(); double[] c = new double[Hcmt.COMP.length]; Mat l = t.loss(e, new Random(1), c); tot += l == null ? 0 : l.scalar(); ans += c[4]; }
        Tape.reset(); return new double[] { tot / b.size(), ans / b.size() }; }
    static double dot(double[][] a, double[][] b, List<Param> ps, String pre) { double s = 0; for (int i = 0; i < a.length; i++) if (pre == null || ps.get(i).name.startsWith(pre)) for (int k = 0; k < a[i].length; k++) s += a[i][k] * b[i][k]; return s; }
    static double norm(double[][] a, List<Param> ps, String pre) { return Math.sqrt(dot(a, a, ps, pre)); }
    static double cos(double[][] a, double[][] b) { return dot(a, b, null, null) / Math.sqrt(dot(a, a, null, null) * dot(b, b, null, null) + 1e-30); }

    /** pas d'Adam hypothétique (g = null : moments seuls) au compteur t1 = t + 1, gradient écrêté à la norme 1 ; paramètres gelés : pas nul. */
    static double[][] adam(Hcmt m, double[][] g, int t1, double lr) { List<Param> ps = m.ps.all(); double sc = 1; if (g != null) { double n = Math.sqrt(dot(g, g, null, null)); if (n > 1) sc = 1 / n; }
        double c1 = 1 - Math.pow(0.9, t1), c2 = 1 - Math.pow(0.999, t1); double[][] d = new double[ps.size()][];
        for (int i = 0; i < ps.size(); i++) { Param p = ps.get(i); d[i] = new double[p.v.length]; if (m.frozen.contains(p)) continue;
            for (int k = 0; k < d[i].length; k++) { double gi = g == null ? 0 : g[i][k] * sc; double m1 = 0.9 * AdamState.m1(p, k) + 0.1 * gi, m2 = 0.999 * AdamState.m2(p, k) + 0.001 * gi * gi; d[i][k] = -lr * (m1 / c1) / (Math.sqrt(m2 / c2) + 1e-8); } }
        return d; }
    static void apply(Hcmt t, double[][] base, double[][] d) { List<Param> ps = t.ps.all(); for (int i = 0; i < ps.size(); i++) for (int k = 0; k < base[i].length; k++) ps.get(i).v[k] = base[i][k] + (d == null ? 0 : d[i][k]); }

    public static String audit(Hcmt m, HcmtWorld w, int t, double lr, long seed) {
        Hcmt tw = twin(m); Object[] aux = tw.auxState(); List<Param> ps = tw.ps.all(); double[][] base = new double[ps.size()][]; for (int i = 0; i < ps.size(); i++) base[i] = ps.get(i).v.clone();
        Random r = new Random(seed); List<List<List<Hcmt.In>>> B = new ArrayList<>();
        for (String k : T) { List<List<Hcmt.In>> bs = new ArrayList<>(); for (int j = 0; j < K; j++) { List<Hcmt.In> b = new ArrayList<>(); for (int i = 0; i < NB; i++) b.add(HcmtRun.toIn(w.gen(r, HcmtWorld.Split.TRAIN, k))); bs.add(b); } B.add(bs); }
        StringBuilder sb = new StringBuilder("STEPAUDIT maj=" + t + " lr=" + lr);
        double[][][][] G = new double[T.length][K][][]; for (int a = 0; a < T.length; a++) for (int j = 0; j < K; j++) G[a][j] = grad(tw, aux, B.get(a).get(j), null);
        double[] intra = new double[T.length];
        for (int a = 0; a < T.length; a++) { double cs = 0, mn = 1; int n = 0; for (int i = 0; i < K; i++) for (int j = i + 1; j < K; j++) { double c = cos(G[a][i], G[a][j]); cs += c; mn = Math.min(mn, c); n++; } intra[a] = cs / n;
            double[][] mean = new double[ps.size()][]; for (int i = 0; i < ps.size(); i++) { mean[i] = new double[base[i].length]; for (int j = 0; j < K; j++) for (int k = 0; k < mean[i].length; k++) mean[i][k] += G[a][j][i][k] / K; }
            double var = 0, gn = 0; for (int j = 0; j < K; j++) { double s = 0; for (int i = 0; i < ps.size(); i++) for (int k = 0; k < mean[i].length; k++) { double d = G[a][j][i][k] - mean[i][k]; s += d * d; } var += s / (K - 1); gn += norm(G[a][j], ps, null) / K; }
            double mg = dot(mean, mean, null, null); boolean[] oTok = new boolean[Hcmt.COMP.length], oAns = new boolean[Hcmt.COMP.length]; oTok[0] = true; oAns[4] = true; double[][] gt = grad(tw, aux, B.get(a).get(0), oTok), ga = grad(tw, aux, B.get(a).get(0), oAns);
            sb.append(" | ").append(T[a]).append(": |g|=").append(Hcmt.f3(gn)).append(" cos_intra=").append(Hcmt.f3(intra[a])).append(" (min ").append(Hcmt.f3(mn)).append(") B_bruit=").append(Hcmt.f3(16 * var / Math.max(mg, 1e-30)))
              .append(" |g_tok|/|g_ans|=").append(Hcmt.f3(norm(gt, ps, null) / Math.max(1e-30, norm(ga, ps, null)))).append(" (lv1.tree ").append(Hcmt.f3(norm(gt, ps, "lv1.tree") / Math.max(1e-30, norm(ga, ps, "lv1.tree")))).append(")"); }
        sb.append(" | inter");
        for (int a = 0; a < T.length; a++) for (int b = a + 1; b < T.length; b++) { double cs = 0; for (int i = 0; i < K; i++) for (int j = 0; j < K; j++) cs += cos(G[a][i], G[b][j]); cs /= K * K;
            sb.append(" ").append(T[a]).append("·").append(T[b]).append("=").append(Hcmt.f3(cs)).append(" (bruit ").append(Hcmt.f3((intra[a] + intra[b]) / 2)).append(")"); }
        // pas hypothétiques et ΔL
        double[][][] L0 = new double[T.length][K][]; for (int a = 0; a < T.length; a++) for (int j = 0; j < K; j++) L0[a][j] = lossOf(tw, aux, B.get(a).get(j));
        double[][] d0 = adam(m, null, t + 1, lr); String[] names = { "moments", "COMP", "ASSOC", "CTX", "SGD_COMP" }; double[][][] D = new double[5][][]; D[0] = d0;
        for (int a = 0; a < T.length; a++) D[a + 1] = adam(m, G[a][0], t + 1, lr);
        double[][] mg = new double[ps.size()][]; double lot = 0; for (int i = 0; i < ps.size(); i++) { mg[i] = new double[base[i].length]; for (int k = 0; k < mg[i].length; k++) { double x = D[1][i][k] - D[0][i][k]; lot += x * x; } } lot = Math.sqrt(lot);
        double gnc = norm(G[0][0], ps, null); for (int i = 0; i < ps.size(); i++) for (int k = 0; k < mg[i].length; k++) mg[i][k] = m.frozen.contains(m.ps.all().get(i)) ? 0 : -G[0][0][i][k] / gnc * lot; D[4] = mg;
        sb.append(" | pas |Δ0|=").append(String.format(Locale.ROOT, "%.4g", norm(d0, ps, null)));
        for (int a = 0; a < T.length; a++) { double[][] x = new double[ps.size()][]; for (int i = 0; i < ps.size(); i++) { x[i] = new double[base[i].length]; for (int k = 0; k < x[i].length; k++) x[i][k] = D[a + 1][i][k] - D[0][i][k]; }
            double[][] ng = new double[ps.size()][]; for (int i = 0; i < ps.size(); i++) { ng[i] = G[a][0][i].clone(); for (int k = 0; k < ng[i].length; k++) ng[i][k] = -ng[i][k]; }
            sb.append(" |Δ_").append(T[a]).append("−Δ0|=").append(String.format(Locale.ROOT, "%.4g", norm(x, ps, null))).append(" (lv1.tree ").append(String.format(Locale.ROOT, "%.3g", norm(x, ps, "lv1.tree"))).append(", ans. ").append(String.format(Locale.ROOT, "%.3g", norm(x, ps, "ans.")))
              .append(") cos(Δ_").append(T[a]).append("−Δ0,−g)=").append(Hcmt.f3(cos(x, ng))); }
        sb.append(" | dL(total/ans) [propre b0 ; COMP indep ; ASSOC indep ; CTX indep]");
        for (int s = 0; s < 5; s++) { apply(tw, base, D[s]); sb.append(" ").append(names[s]).append(":");
            int own = s >= 1 && s <= 3 ? s - 1 : (s == 4 ? 0 : -1);
            if (own >= 0) { double[] l = lossOf(tw, aux, B.get(own).get(0)); sb.append(String.format(Locale.ROOT, "%+.5f/%+.5f", l[0] - L0[own][0][0], l[1] - L0[own][0][1])); } else sb.append("—");
            for (int a = 0; a < T.length; a++) { double dt = 0, da = 0; for (int j = 1; j < K; j++) { double[] l = lossOf(tw, aux, B.get(a).get(j)); dt += (l[0] - L0[a][j][0]) / (K - 1); da += (l[1] - L0[a][j][1]) / (K - 1); }
                sb.append(String.format(Locale.ROOT, " ;%+.5f/%+.5f", dt, da)); } }
        apply(tw, base, null); Tape.reset(); return sb.toString(); }
}
