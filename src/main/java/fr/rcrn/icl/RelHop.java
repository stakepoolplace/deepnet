package fr.rcrn.icl;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.io.*;
import java.util.*;

/**
 * V21 — Instrument diagnostique minimal du calcul latent multi-étapes (PREREGISTRATION_V21_LATHOP.md) : « HOP ». Une permutation π de 6 symboles est donnée en contexte sous forme de paires (a, π(a)) en ordre aléatoire ; on demande π^K(s) (K = 3 sauts) à partir d'un symbole s.
 * Chaque saut est une recherche en contexte ; un Transformer à 2 couches peut en effectuer environ deux en une passe, le troisième exige du calcul supplémentaire séquentiel.
 * Conditions : T0 décision directe ; DISC étapes intermédiaires discrètes supervisées (cibles intermédiaires privilégiées) ; SOFT n étapes Soft Thinking entraînées de bout en bout (réponse seule) ; COCO n étapes COCONUT de bout en bout (sans curriculum) ;
 * CUR COCONUT avec curriculum multi-étapes (étape j : j sauts latents puis K−1−j sauts discrets supervisés) ; PAUSE n jetons constants (calcul supplémentaire sans réinjection) ; ST_INF = Soft Thinking à l'inférence sur le modèle DISC (sans réentraînement).
 */
public final class RelHop {
    static final int NS = 6;
    static int sym(int v) { return Rel.val(0, v); }
    static final class Ex { int[] prefix; int[] chain; int answer; }
    static Ex gen(Random r, int K) {
        int[] pi = new int[NS]; for (int i = 0; i < NS; i++) pi[i] = i; RelComp.shuffle(pi, r); int[] ord = new int[NS]; for (int i = 0; i < NS; i++) ord[i] = i; RelComp.shuffle(ord, r); List<Integer> t = new ArrayList<>(); t.add(Rel.BOS); for (int i : ord) { t.add(sym(i)); t.add(sym(pi[i])); }
        int s = r.nextInt(NS); t.add(Rel.QRY); t.add(sym(s)); t.add(Rel.MASKC); Ex e = new Ex(); e.prefix = Rel.arr(t); e.chain = new int[K]; int c = s; for (int k = 0; k < K; k++) { c = pi[c]; e.chain[k] = sym(c); } e.answer = e.chain[K - 1]; return e;
    }
    static List<LatentReasoning.Item> plan(String cond, int n, int K, Ex e, int stage) {
        List<LatentReasoning.Item> p = new ArrayList<>();
        switch (cond) {
            case "T0": break;
            case "DISC": for (int k = 0; k < K - 1; k++) p.add(LatentReasoning.Item.token(e.chain[k], true)); break;
            case "SOFT": case "COCO": for (int k = 0; k < n; k++) p.add(LatentReasoning.Item.latent()); break;
            case "PAUSE": for (int k = 0; k < n; k++) p.add(LatentReasoning.Item.token(Rel.MASKC, false)); break;
            case "CUR": for (int k = 0; k < stage; k++) p.add(LatentReasoning.Item.latent()); for (int k = stage; k < K - 1; k++) p.add(LatentReasoning.Item.token(e.chain[k], true)); break;
            default: throw new IllegalArgumentException(cond);
        } return p;
    }
    static LatentReasoning.Mode mode(String cond) { return cond.equals("SOFT") ? LatentReasoning.Mode.SOFT : LatentReasoning.Mode.COCONUT; }
    static int argmaxSym(Mat l) { int b = sym(0); for (int v = 1; v < NS; v++) if (l.get(0, sym(v)) > l.get(0, b)) b = sym(v); return b; }
    static Mat loss(LatTransformer net, String cond, int n, int K, Ex e, int stage) {
        LatentReasoning.Roll R = LatentReasoning.rollout(net, e.prefix, plan(cond, n, K, e, stage), mode(cond), 8, 1.0, (List<Mat>) null); Mat l = Ops.crossEntropyRows(R.answer, new int[] { e.answer }); for (Mat q : R.losses) l = Ops.add(l, q); return l;
    }
    /** Exactitude de la réponse. variante : "normal" ; "shuffle" (états latents d'un autre exemple, intervention causale) ; "stinf" (Soft Thinking à l'inférence). */
    static double acc(LatTransformer net, String cond, int n, int K, int N, long seed, String variant) {
        Random r = new Random(seed); Random r2 = new Random(seed + 1); int ok = 0; for (int i = 0; i < N; i++) { Ex e = gen(r, K); Tape.reset(); int pred;
            if (cond.equals("DISC") && variant.equals("normal")) pred = LatentReasoning.generateDiscrete(net, e.prefix, K - 1)[K - 1];
            else if (variant.equals("stinf")) { Mat l = LatentReasoning.softInference(net, e.prefix, K - 1, 8, 1.0); pred = argmaxSym(Ops.sliceRows(l, l.r - 1, l.r)); }
            else { List<Mat> ov = null; if (variant.equals("shuffle")) { Ex o = gen(r2, K); LatentReasoning.Roll Ro = LatentReasoning.rollout(net, o.prefix, plan(cond, n, K, o, cond.equals("CUR") ? n : 99), mode(cond), 8, 1.0, (List<Mat>) null); ov = Ro.latentStates; Tape.reset(); }
                LatentReasoning.Roll R = LatentReasoning.rollout(net, e.prefix, plan(cond, n, K, e, cond.equals("CUR") ? n : 99), mode(cond), 8, 1.0, ov); pred = argmaxSym(R.answer); }
            if (pred == e.answer) ok++; } return (double) ok / N;
    }
    static void run(String cond, int n, int K, long seed, int total, String out) throws IOException {
        LatTransformer net = new LatTransformer(Rel.VOCAB, 64, 4, 2, 128, 64, seed * 7919 + 13); Random r = new Random(seed * 104729L + 17); int batch = 32, steps = total / batch, ck = Math.max(1, steps / 5); long t0 = System.nanoTime(); double win = 0; int wn = 0; int nLat = cond.equals("T0") || cond.equals("DISC") ? 0 : n;
        System.out.printf("PARAMS %d cond=%s n=%d K=%d seed=%d total=%d%n", net.ps.count(), cond, nLat, K, seed, total);
        for (int st = 0; st < steps; st++) {
            int stage = cond.equals("CUR") ? Math.min(n, (int) ((long) st * (n + 1) / steps)) : 0; double lr = 1e-3 * Math.min(1.0, (st + 1) / 100.0); net.ps.zeroGrad(); double bl = 0;
            for (int b = 0; b < batch; b++) { Ex e = gen(r, K); Tape.reset(); Mat l = loss(net, cond, n, K, e, stage); bl += l.scalar(); Tape.backward(l); }
            net.ps.scaleGrad(1.0 / batch); net.ps.clipGlobalNorm(1.0); if (!net.ps.allFinite()) throw new IllegalStateException("non fini"); net.ps.adamStep(lr); win += bl / batch; wn++;
            if ((st + 1) % ck == 0) { System.out.printf("EV ex=%d secs=%.0f loss=%.4f ACC_train_dist=%.3f%n", (st + 1) * batch, (System.nanoTime() - t0) / 1e9, win / wn, acc(net, cond, n, K, 300, 5000 + st, "normal")); win = 0; wn = 0; } }
        String c = cond.equals("CUR") ? "CUR" : cond; System.out.printf("FINAL cond=%s n=%d ACC=%.3f", cond, nLat, acc(net, cond.equals("CUR") ? "CUR" : cond, n, K, 1000, 777, "normal"));
        if (cond.equals("SOFT") || cond.equals("COCO") || cond.equals("CUR")) System.out.printf(" ACC_ETATS_LATENTS_D_UN_AUTRE_EXEMPLE=%.3f", acc(net, cond, n, K, 1000, 777, "shuffle"));
        if (cond.equals("DISC")) System.out.printf(" ACC_SOFT_THINKING_INFERENCE=%.3f", acc(net, cond, n, K, 1000, 777, "stinf")); System.out.printf(" secs=%.0f%n", (System.nanoTime() - t0) / 1e9);
        long ti = System.nanoTime(); for (int i = 0; i < 300; i++) { Ex e = gen(r, K); Tape.reset(); if (cond.equals("DISC")) LatentReasoning.generateDiscrete(net, e.prefix, K - 1); else LatentReasoning.rollout(net, e.prefix, plan(cond, n, K, e, cond.equals("CUR") ? n : 99), mode(cond), 8, 1.0, (List<Mat>) null); } System.out.printf("COUT_INFERENCE_ms_par_exemple=%.2f mises_a_jour=%d%n", (System.nanoTime() - ti) / 1e6 / 300, steps);
        if (out != null) RelLayout.save(net.ps, out);
    }
    static void selftest() {
        int fails = 0; Random r = new Random(2); boolean ok = true; for (int i = 0; i < 300; i++) { Ex e = gen(r, 3); int[] pt = e.prefix; Map<Integer, Integer> pi = new HashMap<>(); for (int j = 0; j < NS; j++) pi.put(pt[1 + 2 * j], pt[2 + 2 * j]); int s = pt[pt.length - 2]; int c = s; for (int k = 0; k < 3; k++) { c = pi.get(c); if (c != e.chain[k]) ok = false; } if (pi.size() != NS || e.answer != c) ok = false; }
        System.out.println((ok ? "PASS " : "FAIL ") + "HOP : la chaîne et la réponse sont π^k(s) lus dans le contexte ; π est une permutation (6 paires distinctes)"); if (!ok) fails++;
        int[] cnt = new int[NS]; Random q = new Random(3); int shortcut = 0, N = 3000; for (int i = 0; i < N; i++) { Ex e = gen(q, 3); cnt[e.answer - sym(0)]++; int s = e.prefix[e.prefix.length - 2]; if (e.answer == s) shortcut++; } boolean bal = true; for (int c : cnt) if (Math.abs((double) c / N - 1.0 / NS) > 0.05) bal = false;
        System.out.println((bal ? "PASS " : "FAIL ") + "HOP : réponses équilibrées sur les 6 symboles (chance 0,167) ; part de réponses = symbole de départ " + String.format("%.2f", (double) shortcut / N)); if (!bal) fails++;
        // pas de raccourci sans contexte : meilleur prédicteur sachant seulement s
        int[][] tab = new int[NS][NS]; Random z = new Random(4); for (int i = 0; i < 6000; i++) { Ex e = gen(z, 3); tab[e.prefix[e.prefix.length - 2] - sym(0)][e.answer - sym(0)]++; } double best = 0; for (int[] row : tab) { int m = 0; for (int v : row) m = Math.max(m, v); best += m; } best /= 6000; System.out.println((best < 0.40 ? "PASS " : "FAIL ") + "HOP : exactitude maximale sachant le seul symbole de départ = " + String.format("%.3f", best) + " (aucun raccourci sans contexte)"); if (best >= 0.40) fails++;
        LatTransformer net = new LatTransformer(Rel.VOCAB, 16, 2, 1, 32, 64, 1); Ex e = gen(r, 3); for (String cnd : new String[] { "T0", "DISC", "SOFT", "COCO", "CUR", "PAUSE" }) { Tape.reset(); Mat l = loss(net, cnd, 2, 3, e, 1); boolean fin = !Double.isNaN(l.scalar()); net.ps.zeroGrad(); Tape.backward(l); fin &= net.ps.gradNorm() > 0; System.out.println((fin ? "PASS " : "FAIL ") + "condition " + cnd + " : perte finie, gradient non nul"); if (!fin) fails++; }
        System.out.println(fails == 0 ? "SELFTEST_HOP_OK" : "SELFTEST_HOP_ECHEC " + fails);
    }
    public static void main(String[] a) throws Exception { if (a[0].equals("selftest")) { selftest(); return; } run(a[0], Integer.parseInt(a[1]), Integer.parseInt(a[2]), Long.parseLong(a[3]), Integer.parseInt(a[4]), a.length > 5 ? a[5] : null); }
}
