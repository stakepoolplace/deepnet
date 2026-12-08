package fr.rcrn.icl;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — SEG-NEURAL (PREREGISTRATION_V21_SEGNEURAL.md) : proposition des unités intégrée à SEG-05 (monde, modèle, bibliothèque, sélection, fusion, subdivision, révision et
 * modification : Seg05/Seg06, inchangés). Seule la SOURCE des propositions initiales change, à budget de candidats égal (N) :
 *  N0  aléatoire (sous-chaînes du corpus, longueurs appariées à N1) ; N0n aléatoire apparié aux longueurs de N2 (contrôle de distribution de longueurs) ;
 *  N1  statistique symbolique (variété d'accesseurs) ;
 *  N2  neuronale : modèles de langage avant/arrière sur les lettres (NeuralProp), règle de découpage CONÇUE (pic de surprise, quantile q = 0,65) ;
 *  N3  neuronale à décision de découpage APPRISE : politique p(coupure | caractéristiques de surprise locales) entraînée par REINFORCE ; récompense = part des lettres
 *      couvertes par des fragments (2–8 lettres) dont l'application isolée après le préfixe égale la conséquence en contexte (expériences d'exécution, comptées).
 *      Aucune frontière fournie. Test technique seulement (directive §3).
 * Unité VALIDE (évaluation, non limitée aux mots exacts) : suite décomposable exactement en mots de code entiers (mot exact OU regroupement de mots) ; fragment sinon.
 */
public final class Seg07 {
    static String f3(double x) { return String.format(Locale.US, "%.3f", x); }
    static List<int[]> corpus(Seg05 W, long seed, int n) { Random rp = new Random(seed); List<int[]> c = new ArrayList<>(); for (int i = 0; i < n; i++) c.add(Seg05.letters(W.trainable(W.w.gen(rp, 0, 1, 4)))); return c; }

    // ================================================================ catégories fonctionnelles (évaluation)
    /** 0 = mot exact, 1 = regroupement de ≥ 2 mots entiers, 2 = fragment (non décomposable). */
    static int category(Seg05 W, int[] s) { if (W.isTrueWord(s)) return 0; int n = s.length; int[] best = new int[n + 1]; Arrays.fill(best, -1); best[0] = 0;
        for (int i = 0; i < n; i++) { if (best[i] < 0) continue; for (int ci = 0; ci < W.w.lex.code.size(); ci++) { if (W.w.lex.motifOfCode.get(ci) < 0) continue; int[] c = W.w.lex.code.get(ci); if (i + c.length > n) continue; boolean eq = true; for (int k = 0; k < c.length; k++) if (s[i + k] != c[k]) { eq = false; break; } if (eq) best[i + c.length] = Math.max(best[i + c.length], best[i] + 1); } }
        return best[n] >= 2 ? 1 : best[n] == 1 ? 0 : 2; }
    static String describe(Seg05 W, List<int[]> cands) { int[] cat = new int[3]; int[] len = new int[9]; for (int[] s : cands) { cat[category(W, s)]++; len[Math.min(8, s.length)]++; } StringBuilder sb = new StringBuilder(); int n = Math.max(1, cands.size());
        sb.append("n=").append(cands.size()).append(" rappel_vrais_mots=").append(f3(W.recall(cands))).append(" mots_exacts=").append(cat[0]).append(" regroupements=").append(cat[1]).append(" fragments=").append(cat[2]).append(" precision_valide=").append(f3((cat[0] + cat[1]) / (double) n)).append(" longueurs[2..8]=");
        for (int l = 2; l <= 8; l++) sb.append(len[l]).append(l < 8 ? "," : ""); return sb.toString(); }
    static String libraryCategories(Seg05 W, Seg05.Model m) { List<int[]> a = new ArrayList<>(); for (int x = 0; x < m.lib.seq.size(); x++) if (!m.lib.isLetter(x) && m.lib.active.get(x)) a.add(m.lib.seq.get(x)); return describe(W, a); }

    // ================================================================ N2 / N3
    static final class Neural { NeuralProp fw, bw; long lmUpd; }
    static Neural trainLM(List<int[]> corpus, long seed, int upd) { Neural n = new Neural(); n.fw = new NeuralProp(seed, false); n.bw = new NeuralProp(seed, true); n.fw.train(corpus, upd, seed + 1); n.bw.train(corpus, upd, seed + 2); n.lmUpd = 2L * upd; return n; }

    /** politique de découpage apprise (N3) : caractéristiques locales de surprise → p(coupure après la lettre j). */
    static final class CutPolicy { final ParamStore ps = new ParamStore(); final Mlp f; long queries = 0; final List<String> curve = new ArrayList<>();
        CutPolicy(long seed) { f = new Mlp(ps, "cut", 7, 16, 1, new Random(seed * 37 + 5)); }
        /** caractéristiques après la lettre j : score de frontière centré-réduit (j−1, j, j+1), surprise avant de j+1 et arrière de j (réduites), position relative, biais. */
        static double[][] features(Neural nn, int[] L) { double[] s = NeuralProp.boundaryScore(nn.fw, nn.bw, L), f = nn.fw.surprisal(L), b = nn.bw.surprisal(L); int n = s.length; double mu = 0, sd = 0; for (double v : s) mu += v / n; for (double v : s) sd += (v - mu) * (v - mu) / n; sd = Math.sqrt(sd) + 1e-6;
            double[][] x = new double[n][7]; for (int j = 0; j < n; j++) { x[j][0] = (s[j] - mu) / sd; x[j][1] = j > 0 ? (s[j - 1] - mu) / sd : 0; x[j][2] = j + 1 < n ? (s[j + 1] - mu) / sd : 0; x[j][3] = f[j + 1] / 3; x[j][4] = b[j] / 3; x[j][5] = (j + 1.0) / L.length; x[j][6] = 1; } return x; }
        Mat logits(double[][] x) { return f.forward(Ops.constant(x)); }
        double[] probs(double[][] x) { Tape.reset(); Mat lg = logits(x); double[] p = new double[x.length]; for (int j = 0; j < p.length; j++) p[j] = 1 / (1 + Math.exp(-lg.get(j, 0))); return p; }
        /** récompense : part des lettres couvertes par des fragments de 2–8 lettres cohérents (application isolée après le préfixe = conséquence en contexte), état de départ tiré. */
        double reward(Seg05 W, int[] L, boolean[] cut, Random r) { int x0 = r.nextInt(6), st = 0, covered = 0; for (int j = 0; j <= cut.length; j++) { if (j < cut.length && !cut[j]) continue; int en = j + 1; int len = en - st;
                if (len >= 2 && len <= 8) { int pre = W.exec(x0, L, 0, st); boolean ok = W.exec(pre, L, st, en) == W.exec(x0, L, 0, en); queries += 2; if (ok) covered += len; } st = en; } return covered / (double) L.length; }
        void train(Seg05 W, Neural nn, List<int[]> corpus, int upd, long seed) { Random r = new Random(seed); double base = 0.3; Map<String, double[][]> cache = new HashMap<>();
            for (int st = 0; st < upd; st++) { ps.zeroGrad(); double meanR = 0; int nb = 16;
                for (int b = 0; b < nb; b++) { int[] L = corpus.get(r.nextInt(corpus.size())); if (L.length < 3) { b--; continue; } double[][] x = cache.computeIfAbsent(Arrays.toString(L), k -> features(nn, L));
                    Tape.reset(); Mat lg = logits(x); boolean[] cut = new boolean[x.length]; double[] gl = new double[x.length]; for (int j = 0; j < x.length; j++) { double p = 1 / (1 + Math.exp(-lg.get(j, 0))); cut[j] = r.nextDouble() < p; gl[j] = (cut[j] ? 1 : 0) - p; }
                    double R = reward(W, L, cut, r); meanR += R / nb; double adv = R - base; double[][] w = new double[x.length][1]; for (int j = 0; j < x.length; j++) w[j][0] = -adv * gl[j];
                    // REINFORCE : ∇ −adv·log π = −adv·(a − p)·∇logit
                    Tape.backward(Ops.sumAll(Ops.mul(lg, Ops.constant(w)))); }
                base = 0.9 * base + 0.1 * meanR; ps.scaleGrad(1.0 / nb); ps.clipGlobalNorm(1.0); ps.adamStep(3e-3); if ((st + 1) % 50 == 0) curve.add(f3(meanR)); } }
        List<int[]> propose(Neural nn, List<int[]> corpus, int N) { Map<String, int[]> cnt = new HashMap<>(); Map<String, int[]> seqOf = new HashMap<>();
            for (int[] L : corpus) { if (L.length < 2) continue; double[] p = probs(features(nn, L)); List<Integer> cuts = new ArrayList<>(); cuts.add(0); for (int j = 0; j < p.length; j++) if (p[j] > 0.5) cuts.add(j + 1); cuts.add(L.length);
                for (int k = 0; k + 1 < cuts.size(); k++) { int a = cuts.get(k), b = cuts.get(k + 1); if (b - a < 2 || b - a > 8) continue; int[] f = Arrays.copyOfRange(L, a, b); String key = Arrays.toString(f); seqOf.putIfAbsent(key, f); cnt.computeIfAbsent(key, z -> new int[1])[0]++; } }
            List<String> keys = new ArrayList<>(cnt.keySet()); keys.sort((x, y) -> cnt.get(y)[0] != cnt.get(x)[0] ? cnt.get(y)[0] - cnt.get(x)[0] : x.compareTo(y)); List<int[]> out = new ArrayList<>(); for (int i = 0; i < Math.min(N, keys.size()); i++) out.add(seqOf.get(keys.get(i))); return out; }
        double auc(Seg05 W, Neural nn, int n, long seed) { Random r = new Random(seed); List<double[]> d = new ArrayList<>(); for (int i = 0; i < n; i++) { AbsWorld.Ex e = W.trainable(W.w.gen(r, 0, 2, 4)); int[] L = Seg05.letters(e); boolean[] tb = Seg05.trueEnds(e); double[] p = probs(features(nn, L)); for (int j = 0; j < p.length; j++) d.add(new double[] { p[j], tb[j] ? 1 : 0 }); } Collections.shuffle(d, new Random(1)); if (d.size() > 3000) d = d.subList(0, 3000); return Seg05.auc(d); } }

    // ================================================================ propositions par source
    static final class Prop { List<int[]> cands; String cost; }
    static final int LM_UPD = 1500; static final double Q = 0.65;
    static Prop propose(Seg05 W, String src, long init, long lex, int N) { long t0 = System.nanoTime(); List<int[]> corp = corpus(W, lex * 1000 + 1, 2000); Prop p = new Prop(); List<int[]> stat = Seg05.statCandidates(corp, N);
        switch (src) {
            case "N1": p.cands = stat; p.cost = "operations=comptage_sous_chaines"; break;
            case "N0": p.cands = Seg05.randCandidates(corp, stat, new Random(lex * 1000 + init + 2)); p.cost = "operations=tirage"; break;
            case "N2": case "N0n": { Neural nn = trainLM(corp, lex * 10 + init, LM_UPD); List<int[]> neur = NeuralProp.propose(nn.fw, nn.bw, corp, Q, N);
                if (src.equals("N2")) { p.cands = neur; p.cost = "maj_modeles_langage=" + nn.lmUpd; } else { p.cands = Seg05.randCandidates(corp, neur, new Random(lex * 1000 + init + 2)); p.cost = "operations=tirage(longueurs_N2)"; } break; }
            default: throw new IllegalArgumentException(src); }
        p.cost += " secs_proposition=" + f3((System.nanoTime() - t0) / 1e9); return p; }

    /** généralisation à un NOUVEAU lexique après une courte expérience (200 flux) : rappel/précision des propositions (niveau proposition seulement). */
    static String newLexicon(long lex, long init, int N) { Seg05 A = new Seg05(lex), B = new Seg05(lex + 500); List<int[]> cA = corpus(A, lex * 1000 + 1, 2000), cB = corpus(B, (lex + 500) * 1000 + 3, 200);
        List<int[]> st = Seg05.statCandidates(cB, N); List<int[]> rd = Seg05.randCandidates(cB, st, new Random(lex + init)); Neural fresh = trainLM(cB, lex * 10 + init + 7, LM_UPD); Neural pre = trainLM(cA, lex * 10 + init, LM_UPD); pre.fw.train(cB, 300, lex + 11); pre.bw.train(cB, 300, lex + 12);
        return "NOUVEAU_LEXIQUE (200 flux d'experience) N1 " + describe(B, st) + " | N0 " + describe(B, rd) + " | N2_neuf " + describe(B, NeuralProp.propose(fresh.fw, fresh.bw, cB, Q, N)) + " | N2_transfere(+300maj) " + describe(B, NeuralProp.propose(pre.fw, pre.bw, cB, Q, N)); }

    // ================================================================ exécution du pilote (N0–N2) : même pipeline que SEG-05
    static void run(String src, String sched, long init, long lex, int upd, int N) { long t0 = System.currentTimeMillis(); Seg05 W = new Seg05(lex); Seg06 x = new Seg06(W);
        Prop p = propose(W, src, init, lex, N); Seg05.Model m = new Seg05.Model(W, "S2", init); for (int[] c : p.cands) m.lib.add(c, src);
        System.out.println("SEGNEURAL src=" + src + " sched=" + sched + " init=" + init + " lex=" + lex + " upd=" + upd + " N=" + N + " candidats_initiaux=" + m.lib.activeCandidates() + " vrais_mots=" + x.trueActive(m));
        System.out.println("PROPOSITION_INITIALE " + describe(W, p.cands) + " | cout " + p.cost);
        Seg06.Opts o = new Seg06.Opts(); int rounds; if (sched.equals("single")) { rounds = 2; o.valPerRound = 400; } else { rounds = 5; o.valPerRound = 160; } if (sched.equals("reorg")) { o.merge = o.split = o.domain = o.modify = true; }
        Random r = new Random(init * 104729L + lex); int blocks = rounds + 1, per = upd / blocks; Map<Integer, Integer> validatedAt = new HashMap<>(); int done = 0; long valQ = 0;
        for (int k = 0; k < blocks; k++) { int u = k == blocks - 1 ? upd - done : per; W.train(m, u, r, done, false, null); done += u; if (k < rounds) { Set<Integer> before = new HashSet<>(validatedAt.keySet()); System.out.println("RONDE " + (k + 1) + " apres_maj=" + done + " " + x.reorgRound(m, lex * 100 + init * 10 + k, o, before)); valQ += o.valPerRound; for (int a : x.activeSet(m)) validatedAt.putIfAbsent(a, k + 1); for (int a : new ArrayList<>(validatedAt.keySet())) if (!m.lib.active.get(a)) validatedAt.remove(a); } }
        System.out.println("COUTS secs_entrainement=" + (System.currentTimeMillis() - t0) / 1000 + " requetes_env=" + m.envQueries + " requetes_validation=" + valQ + " requetes_experiences_reorganisation=" + x.expQueries + " compositions=" + m.compose + " | proposition " + p.cost);
        System.out.println("BIBLIOTHEQUE_FINALE " + libraryCategories(W, m));
        System.out.print(x.evalAll(m)); System.out.println("REUTILISATION ACC_T1 K2=" + f3(W.accT1(m, 2, 0, 200, 1002, false)) + " K3=" + f3(W.accT1(m, 3, 0, 200, 1003, false)) + " inedites_K3=" + f3(W.accT1(m, 3, 1, 200, 1031, false)));
        System.out.println(W.fewShot(m, 20, 200, lex * 10 + 5));
        x.worldChange(m, sched, init, lex, o); System.out.println(newLexicon(lex, init, N)); System.out.println("TOTAL_SECS " + (System.currentTimeMillis() - t0) / 1000); }

    /** N3 : test technique (aucune décision de pilote). */
    static void n3tech(long lex, long init, int policyUpd, int N) { long t0 = System.currentTimeMillis(); Seg05 W = new Seg05(lex); List<int[]> corp = corpus(W, lex * 1000 + 1, 2000); Neural nn = trainLM(corp, lex * 10 + init, LM_UPD);
        CutPolicy cp = new CutPolicy(init); double auc0 = cp.auc(W, nn, 300, 77); List<int[]> p0 = cp.propose(nn, corp, N); cp.train(W, nn, corp, policyUpd, lex * 31 + init);
        System.out.println("N3_TECH lex=" + lex + " init=" + init + " maj_politique=" + policyUpd + " requetes_experiences=" + cp.queries + " recompense(par 50 maj)=" + String.join(",", cp.curve));
        System.out.println("AUC_coupure_apprise (evaluation) avant=" + f3(auc0) + " apres=" + f3(cp.auc(W, nn, 300, 77)) + " | score_concu(N2)=" + f3(NeuralProp.boundaryAUC(W, nn.fw, nn.bw, 300, 77)));
        System.out.println("PROPOSITIONS N3_avant " + describe(W, p0)); System.out.println("PROPOSITIONS N3_apres " + describe(W, cp.propose(nn, corp, N))); System.out.println("PROPOSITIONS N2 " + describe(W, NeuralProp.propose(nn.fw, nn.bw, corp, Q, N))); System.out.println("PROPOSITIONS N1 " + describe(W, Seg05.statCandidates(corp, N)));
        System.out.println("TOTAL_SECS " + (System.currentTimeMillis() - t0) / 1000); }

    public static void main(String[] a) { if (a[0].equals("run")) run(a[1], a[2], Long.parseLong(a[3]), Long.parseLong(a[4]), Integer.parseInt(a[5]), Integer.parseInt(a[6]));
        else if (a[0].equals("n3tech")) n3tech(Long.parseLong(a[1]), Long.parseLong(a[2]), Integer.parseInt(a[3]), Integer.parseInt(a[4])); else throw new IllegalArgumentException(a[0]); }
}
