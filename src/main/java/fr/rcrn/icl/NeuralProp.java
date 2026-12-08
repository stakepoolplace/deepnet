package fr.rcrn.icl;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — proposition NEURONALE de fragments (préparation, directive §3 ; exploratoire, aucune décision). La référence statistique (variété d'accesseurs) reste la référence forte.
 * Mécanisme minimal : un modèle de langage récurrent sur les lettres (plongement + RNN tanh + lecture), entraîné à PRÉDIRE la lettre suivante sur des flux non délimités
 * (régularités prédictives ; aucune frontière ni identité fournie). Changements de prédictibilité : la surprise −log p(lettre | préfixe) mesurée en deux directions
 * (modèles avant et arrière) ; une frontière est proposée là où la surprise dépasse le quantile q du flux (paramètre fixé a priori). Les fragments entre frontières proposées sont
 * comptés sur le corpus ; les N plus fréquents (longueur 2–8) sont proposés.
 * Distinction : la DÉCOUVERTE est autonome (pas de frontières fournies) ; le MÉCANISME de découverte (règle « pic de surprise ») est conçu, non appris.
 * Évaluation (vérité utilisée seulement pour mesurer) : AUC de la surprise aux vraies frontières, rappel des vrais mots parmi les N propositions (comparé à statCandidates).
 */
public final class NeuralProp {
    static final int H = 48;
    final ParamStore ps = new ParamStore(); final Embedding emb; final Linear wx, wh, out; final boolean reverse;
    NeuralProp(long seed, boolean reverse) { this.reverse = reverse; Random r = new Random(seed * 17 + (reverse ? 5 : 3)); emb = new Embedding(ps, "lm.emb", Seg05.NLET + 1, 16, r); wx = new Linear(ps, "lm.wx", 16, H, r); wh = new Linear(ps, "lm.wh", H, H, r); out = new Linear(ps, "lm.out", H, Seg05.NLET, r); }
    static int[] rev(int[] L) { int[] o = new int[L.length]; for (int i = 0; i < L.length; i++) o[i] = L[L.length - 1 - i]; return o; }
    /** logits de la lettre i à partir du préfixe L[0..i) (jeton de début = NLET). */
    List<Mat> logits(int[] L) { List<Mat> o = new ArrayList<>(); Mat h = Ops.constant(new double[1][H]); int prev = Seg05.NLET; for (int i = 0; i < L.length; i++) { h = Ops.tanh(Ops.add(wx.forward(emb.lookup(prev)), wh.forward(h))); o.add(out.forward(h)); prev = L[i]; } return o; }
    Mat loss(int[] L0) { int[] L = reverse ? rev(L0) : L0; List<Mat> lg = logits(L); Mat l = null; for (int i = 0; i < L.length; i++) { Mat c = Ops.crossEntropyRows(lg.get(i), new int[] { L[i] }); l = l == null ? c : Ops.add(l, c); } return Ops.scale(l, 1.0 / L.length); }
    double train(List<int[]> corpus, int upd, long seed) { Random r = new Random(seed); double last = 0; for (int st = 0; st < upd; st++) { ps.zeroGrad(); double s = 0; for (int b = 0; b < 16; b++) { int[] L = corpus.get(r.nextInt(corpus.size())); Tape.reset(); Mat l = loss(L); s += l.get(0, 0); Tape.backward(l); } ps.scaleGrad(1.0 / 16); ps.clipGlobalNorm(1.0); ps.adamStep(3e-3 * Math.min(1.0, (st + 1) / 50.0)); last = s / 16; } return last; }
    /** surprise de chaque lettre (sens du modèle, réalignée sur l'ordre original). */
    double[] surprisal(int[] L0) { int[] L = reverse ? rev(L0) : L0; Tape.reset(); List<Mat> lg = logits(L); double[] s = new double[L.length]; for (int i = 0; i < L.length; i++) { Mat p = Ops.softmaxRows(lg.get(i)); s[i] = -Math.log(Math.max(1e-12, p.get(0, L[i]))); } if (!reverse) return s; double[] o = new double[s.length]; for (int i = 0; i < s.length; i++) o[i] = s[s.length - 1 - i]; return o; }
    /** score de frontière APRÈS la lettre j (j = 0…n−2) : surprise avant de la lettre j+1 + surprise arrière de la lettre j. */
    static double[] boundaryScore(NeuralProp fw, NeuralProp bw, int[] L) { double[] f = fw.surprisal(L), b = bw.surprisal(L); double[] s = new double[L.length - 1]; for (int j = 0; j + 1 < L.length; j++) s[j] = f[j + 1] + b[j]; return s; }
    /** propositions : frontières là où le score dépasse le quantile q du flux ; fragments comptés ; N plus fréquents de longueur 2–8. */
    static List<int[]> propose(NeuralProp fw, NeuralProp bw, List<int[]> corpus, double q, int N) { Map<String, int[]> cnt = new HashMap<>(); Map<String, int[]> seqOf = new HashMap<>();
        for (int[] L : corpus) { if (L.length < 2) continue; double[] s = boundaryScore(fw, bw, L); double[] srt = s.clone(); Arrays.sort(srt); double th = srt[Math.min(srt.length - 1, (int) Math.floor(q * srt.length))]; List<Integer> cuts = new ArrayList<>(); cuts.add(0); for (int j = 0; j < s.length; j++) if (s[j] >= th) cuts.add(j + 1); cuts.add(L.length);
            for (int k = 0; k + 1 < cuts.size(); k++) { int a = cuts.get(k), b = cuts.get(k + 1); if (b - a < 2 || b - a > 8) continue; int[] f = Arrays.copyOfRange(L, a, b); String key = Arrays.toString(f); seqOf.putIfAbsent(key, f); cnt.computeIfAbsent(key, z -> new int[1])[0]++; } }
        List<String> keys = new ArrayList<>(cnt.keySet()); keys.sort((x, y) -> cnt.get(y)[0] != cnt.get(x)[0] ? cnt.get(y)[0] - cnt.get(x)[0] : x.compareTo(y)); List<int[]> out = new ArrayList<>(); for (int i = 0; i < Math.min(N, keys.size()); i++) out.add(seqOf.get(keys.get(i))); return out; }
    /** AUC du score de frontière aux vraies frontières (évaluation seulement). */
    static double boundaryAUC(Seg05 W, NeuralProp fw, NeuralProp bw, int n, long seed) { Random r = new Random(seed); List<double[]> d = new ArrayList<>(); for (int i = 0; i < n; i++) { AbsWorld.Ex e = W.trainable(W.w.gen(r, 0, 2, 4)); int[] L = Seg05.letters(e); boolean[] tb = Seg05.trueEnds(e); double[] s = boundaryScore(fw, bw, L); for (int j = 0; j < s.length; j++) d.add(new double[] { s[j], tb[j] ? 1 : 0 }); }
        Collections.shuffle(d, new Random(1)); if (d.size() > 3000) d = d.subList(0, 3000); return Seg05.auc(d); }
    static String f3(double x) { return String.format(Locale.US, "%.3f", x); }

    public static void main(String[] a) { long lex = Long.parseLong(a[0]); long seed = Long.parseLong(a[1]); int upd = Integer.parseInt(a[2]); double q = Double.parseDouble(a[3]); long t0 = System.currentTimeMillis();
        Seg05 W = new Seg05(lex); Random rp = new Random(lex * 1000 + 1); List<int[]> corpus = new ArrayList<>(); for (int i = 0; i < 2000; i++) corpus.add(Seg05.letters(W.trainable(W.w.gen(rp, 0, 1, 4))));
        NeuralProp fw = new NeuralProp(seed, false), bw = new NeuralProp(seed, true); double l0 = fw.train(corpus, 1, seed); NeuralProp fw0 = new NeuralProp(seed, false), bw0 = new NeuralProp(seed, true);
        double lf = fw.train(corpus, upd, seed + 1), lb = bw.train(corpus, upd, seed + 2);
        System.out.println("NEURALPROP monde=" + lex + " graine=" + seed + " upd=" + upd + " q=" + q + " perte_LM avant/arriere=" + f3(lf) + "/" + f3(lb) + " (initiale " + f3(l0) + ", entropie uniforme " + f3(Math.log(Seg05.NLET)) + ")");
        System.out.println("AUC_frontieres (evaluation) entraine=" + f3(boundaryAUC(W, fw, bw, 300, 77)) + " non_entraine=" + f3(boundaryAUC(W, fw0, bw0, 300, 77)));
        StringBuilder sb = new StringBuilder("RAPPEL_VRAIS_MOTS"); for (int N : new int[] { 15, 30, 60, 120 }) sb.append(" N").append(N).append(" neuronal=").append(f3(W.recall(propose(fw, bw, corpus, q, N)))).append(" statistique=").append(f3(W.recall(Seg05.statCandidates(corpus, N)))).append(" non_entraine=").append(f3(W.recall(propose(fw0, bw0, corpus, q, N)))); System.out.println(sb);
        System.out.println("TOTAL_SECS " + (System.currentTimeMillis() - t0) / 1000); }
}
