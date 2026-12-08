package fr.rcrn.icl;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — SEG-05 phase 0 : localisation des erreurs longues de SEG-04 (PREREGISTRATION_V21_SEG05.md §phase 0). Diagnostic, n'entraîne rien de nouveau :
 * reconstruit À L'IDENTIQUE les modèles du pilote P1 (même code Seg05, mêmes graines ; reproduction vérifiée sur ACC « K8 »), puis sépare les sources d'erreur :
 *  (1) présence de candidats incorrects (composition de la bibliothèque : vrais mots / regroupements de mots entiers / fragments chevauchants) ;
 *  (2) sélection (ce que S2 retire par rapport à S1) ;
 *  (3) frontières : classe du découpage de chaque flux (exact / regroupements seulement / chevauchant) et ORACLE DE FRONTIÈRES (découpage forcé aux vrais mots, mêmes plongements) ;
 *  (4) représentation fonctionnelle : exactitude de chaque unité appliquée seule depuis les 6 états (pondérée par l'usage) ;
 *  (5) accumulation de composition : exactitude par profondeur exacte K = 1…8 (pli gauche, équilibré, aléatoire), décodage des états intermédiaires du pli gauche, et
 *      ORACLE DE COMPOSITION INTERMÉDIAIRE (état intermédiaire remplacé par la représentation propre de l'état vrai à la profondeur d, puis poursuite).
 * Sélections oracles (sans réentraînement) : retrait des fragments chevauchants, retrait des regroupements.
 */
public final class Seg05Diag {
    static String f3(double x) { return String.format(Locale.US, "%.3f", x); }

    /** reconstruit le modèle exactement comme Seg05.main (sans les évaluations ni la phase d'expérience). */
    static Seg05.Model build(Seg05 W, String cond, long init, long lex, int upd, int N, StringBuilder log) { Seg05.Model m = new Seg05.Model(W, cond, init);
        Random rp = new Random(lex * 1000 + 1); List<int[]> prop = new ArrayList<>(); for (int i = 0; i < 2000; i++) prop.add(Seg05.letters(W.trainable(W.w.gen(rp, 0, 1, 4))));
        List<int[]> stat = Seg05.statCandidates(prop, N); List<int[]> rand = Seg05.randCandidates(prop, stat, new Random(lex * 1000 + init + 2));
        switch (cond) { case "S1": case "S2": for (int[] c : stat) m.lib.add(c, "statistique"); break; case "S3": for (int[] c : rand) m.lib.add(c, "aleatoire"); break; case "S4": for (int[] t : W.trueWords) m.lib.add(t, "privilegie"); break; case "S0": break; default: throw new IllegalArgumentException(cond); }
        Random r = new Random(init * 104729L + lex); boolean select = cond.equals("S2") || cond.equals("S3"); int rounds = 3, per = upd / rounds;
        for (int k = 0; k < rounds; k++) { W.train(m, per, r, k * per, false, null); if (select && k < rounds - 1) log.append("SELECTION ronde=").append(k + 1).append(" ").append(W.selectRound(m, lex * 10 + k, true)).append('\n'); }
        return m; }

    // ---------------------------------------------------------------- catégories d'unités
    final Seg05 W; final Set<String> words = new HashSet<>(); final List<int[]> wordList = new ArrayList<>();
    Seg05Diag(Seg05 W) { this.W = W; for (int[] t : W.trueWords) { words.add(Arrays.toString(t)); wordList.add(t); } for (int[] t : W.heldWords) { words.add(Arrays.toString(t)); wordList.add(t); } }
    /** 0 lettre (non-mot), 1 vrai mot, 2 regroupement de ≥ 2 mots entiers, 3 fragment chevauchant. */
    int category(int[] s) { if (words.contains(Arrays.toString(s))) return 1; if (s.length == 1) return 0; boolean[] ok = new boolean[s.length + 1]; int[] cnt = new int[s.length + 1]; ok[0] = true;
        for (int i = 0; i < s.length; i++) if (ok[i]) for (int[] t : wordList) if (i + t.length <= s.length && Arrays.equals(Arrays.copyOfRange(s, i, i + t.length), t)) { ok[i + t.length] = true; cnt[i + t.length] = Math.max(cnt[i + t.length], cnt[i] + 1); }
        return ok[s.length] && cnt[s.length] >= 2 ? 2 : 3; }
    static final String[] CAT = { "lettre", "mot", "regroupement", "chevauchant" };

    // ---------------------------------------------------------------- composition avec parenthésage et oracles
    /** représentations [x0, feuilles...] pour une liste d'unités. */
    static List<Mat> leaves(Seg05.Model m, int x0, int[] units) { List<Mat> xs = new ArrayList<>(); xs.add(Seg05.lnc(m.X0.lookup(x0))); for (int u : units) xs.add(m.leaf(u)); return xs; }
    static int argmax(Mat lg) { int b = 0; for (int j = 1; j < 6; j++) if (lg.get(0, j) > lg.get(0, b)) b = j; return b; }
    /** 0 aléatoire (rb), 1 pli gauche, 2 équilibré. */
    static int predictUnits(Seg05.Model m, int x0, int[] units, int br, Random rb) { Tape.reset(); List<Mat> xs = leaves(m, x0, units); Mat h;
        if (br == 1) { h = xs.get(0); for (int i = 1; i < xs.size(); i++) h = m.comp(h, xs.get(i)); } else h = m.tree(xs, 0, xs.size(), br == 0 ? rb : null); return argmax(m.out.forward(h)); }
    /** pli gauche : décodage de l'état après chaque unité ; restart ≥ 0 : à cette profondeur, l'état intermédiaire est remplacé par la représentation propre de l'état vrai. */
    static int[] leftChain(Seg05.Model m, int x0, int[] units, int[] trueStates, int restart) { Tape.reset(); int[] dec = new int[units.length]; Mat h = Seg05.lnc(m.X0.lookup(x0));
        for (int d = 0; d < units.length; d++) { if (restart >= 0 && d == restart) h = Seg05.lnc(m.X0.lookup(trueStates[d])); h = m.comp(h, m.leaf(units[d])); dec[d] = argmax(m.out.forward(h)); } return dec; }

    /** même tirage que Model.tree (aléatoire) ; renvoie la profondeur de l'arbre (nombre maximal de compositions emboîtées). */
    static int treeDepth(int lo, int hi, Random r) { if (hi - lo == 1) return 0; int k = lo + 1 + r.nextInt(hi - lo - 1); int a = treeDepth(lo, k, r), b = treeDepth(k, hi, r); return 1 + Math.max(a, b); }
    int[] oracleUnits(Seg05.Model m, AbsWorld.Ex e) { int[] u = new int[e.K]; for (int k = 0; k < e.K; k++) { Integer id = m.lib.idx.get(Arrays.toString(W.w.lex.code.get(e.variantCode[k]))); if (id == null || !m.lib.active.get(id)) return null; u[k] = id; } return u; }

    /** diagnostic complet d'un modèle. */
    String run(Seg05.Model m, int N) { StringBuilder sb = new StringBuilder();
        // (1) bibliothèque
        int[] libCat = new int[4]; for (int x = 0; x < m.lib.seq.size(); x++) if (m.lib.active.get(x) && !m.lib.isLetter(x)) libCat[category(m.lib.seq.get(x))]++;
        sb.append("BIBLIOTHEQUE_ACTIVE mots=").append(libCat[1]).append(" regroupements=").append(libCat[2]).append(" chevauchants=").append(libCat[3]).append('\n');
        // (5) profondeur exacte K = 1…8
        int[] byDepOk = new int[12], byDepN = new int[12]; for (int K = 1; K <= 10; K++) { Random r = new Random(5000 + K), rb = new Random(6000 + K); int[] okOwn = new int[3], okOr = new int[3]; int nOr = 0; int[] cls = new int[3], clsOk = new int[3]; double unitsPerWord = 0;
            int[] depOk = new int[K], depN = new int[K]; int restLast = 0, restMid = 0, chainLastGivenPrev = 0, prevOk = 0; double[] tokCat = new double[4];
            for (int i = 0; i < N; i++) { AbsWorld.Ex e = W.trainable(W.w.gen(r, 0, K, K)); int[] L = Seg05.letters(e); int x0 = r.nextInt(6); int tgt = W.exec(x0, L, 0, L.length);
                List<Integer> ends = new ArrayList<>(); int[] own = m.lib.parse(L, 0, L.length, ends, -1); unitsPerWord += (double) own.length / K; for (int u : own) tokCat[category(m.lib.seq.get(u))]++;
                boolean[] tb = Seg05.trueEnds(e); Set<Integer> tset = new HashSet<>(); for (int j = 0; j < tb.length; j++) if (tb[j]) tset.add(j + 1); tset.add(L.length);
                boolean crossing = false; for (int x : ends) if (!tset.contains(x)) crossing = true; int c = crossing ? 2 : ends.size() == K ? 0 : 1; cls[c]++;
                long seedB = rb.nextLong(); for (int br = 0; br < 3; br++) { boolean ok = predictUnits(m, x0, own, br, new Random(seedB)) == tgt; if (ok) okOwn[br]++; if (br == 0 && ok) clsOk[c]++; }
                int[] or = oracleUnits(m, e); if (or == null) continue; nOr++; for (int br = 0; br < 3; br++) { boolean ok = predictUnits(m, x0, or, br, new Random(seedB)) == tgt; if (ok) okOr[br]++; if (br == 0) { int dp = Math.min(11, treeDepth(0, or.length + 1, new Random(seedB))); byDepN[dp]++; if (ok) byDepOk[dp]++; } }
                int[] ts = new int[K + 1]; ts[0] = x0; for (int k = 0; k < K; k++) ts[k + 1] = AbsWorld.COMP[ts[k]][W.w.lex.effect[e.motifs[k]]]; int[] trueAfter = Arrays.copyOfRange(ts, 0, K); // trueAfter[d] = état AVANT l'unité d
                int[] dec = leftChain(m, x0, or, trueAfter, -1); for (int d = 0; d < K; d++) { depN[d]++; if (dec[d] == ts[d + 1]) depOk[d]++; }
                if (K >= 2) { boolean prev = dec[K - 2] == ts[K - 1]; if (prev) { prevOk++; if (dec[K - 1] == ts[K]) chainLastGivenPrev++; } if (leftChain(m, x0, or, trueAfter, K - 1)[K - 1] == ts[K]) restLast++; if (leftChain(m, x0, or, trueAfter, K / 2)[K - 1] == ts[K]) restMid++; } }
            sb.append("PROFONDEUR K=").append(K).append(" propre[aleatoire/gauche/equilibre]=").append(f3(okOwn[0] / (double) N)).append("/").append(f3(okOwn[1] / (double) N)).append("/").append(f3(okOwn[2] / (double) N))
              .append(" oracle_frontieres[a/g/e]=").append(nOr == 0 ? "NA" : f3(okOr[0] / (double) nOr) + "/" + f3(okOr[1] / (double) nOr) + "/" + f3(okOr[2] / (double) nOr)).append(" (n=").append(nOr).append(")")
              .append(" classes[exact/regroupe/chevauchant]=").append(cls[0]).append("/").append(cls[1]).append("/").append(cls[2])
              .append(" exactitude_par_classe(aleatoire)=").append(cls[0] == 0 ? "NA" : f3(clsOk[0] / (double) cls[0])).append("/").append(cls[1] == 0 ? "NA" : f3(clsOk[1] / (double) cls[1])).append("/").append(cls[2] == 0 ? "NA" : f3(clsOk[2] / (double) cls[2]))
              .append(" unites/mot=").append(f3(unitsPerWord / N));
            double tt = tokCat[0] + tokCat[1] + tokCat[2] + tokCat[3]; sb.append(" jetons_unites[lettre/mot/regroupement/chevauchant]=").append(f3(tokCat[0] / tt)).append("/").append(f3(tokCat[1] / tt)).append("/").append(f3(tokCat[2] / tt)).append("/").append(f3(tokCat[3] / tt)).append('\n');
            if (nOr > 0) { sb.append("  PLI_GAUCHE_ORACLE K=").append(K).append(" decodage_intermediaire_par_profondeur="); for (int d = 0; d < K; d++) sb.append(d == 0 ? "" : ",").append(f3(depOk[d] / (double) Math.max(1, depN[d])));
                if (K >= 2) sb.append(" derniere_etape|precedent_correct=").append(prevOk == 0 ? "NA" : f3(chainLastGivenPrev / (double) prevOk)).append(" oracle_intermediaire[d=K-1]=").append(f3(restLast / (double) nOr)).append(" oracle_intermediaire[d=K/2]=").append(f3(restMid / (double) nOr)); sb.append('\n'); } }
        sb.append("ORACLE_FRONTIERES_PARENTHESAGE_ALEATOIRE exactitude_par_profondeur_d_arbre (entrainement K<=4 -> profondeur <= 4)"); for (int d = 1; d < 12; d++) if (byDepN[d] > 0) sb.append(" p").append(d).append("=").append(f3(byDepOk[d] / (double) byDepN[d])).append("(n").append(byDepN[d]).append(")"); sb.append('\n');
        // (4) représentation fonctionnelle des unités (seules, depuis les 6 états), pondérée par l'usage sur des flux K = 8
        Map<Integer, Integer> use = new HashMap<>(); Random ru = new Random(7008); for (int i = 0; i < N; i++) { int[] L = Seg05.letters(W.trainable(W.w.gen(ru, 0, 8, 8))); for (int u : m.lib.parse(L, 0, L.length, null, -1)) use.merge(u, 1, Integer::sum); }
        double[] wOk = new double[4], wN = new double[4]; int[] nUnits = new int[4], nPerfect = new int[4]; Random rb = new Random(7100);
        for (Map.Entry<Integer, Integer> en : use.entrySet()) { int u = en.getKey(); int[] s = m.lib.seq.get(u); int c = category(s); int ok = 0; for (int x0 = 0; x0 < 6; x0++) if (predictUnits(m, x0, new int[] { u }, 1, rb) == W.exec(x0, s, 0, s.length)) ok++; wOk[c] += en.getValue() * ok / 6.0; wN[c] += en.getValue(); nUnits[c]++; if (ok == 6) nPerfect[c]++; }
        sb.append("REPRESENTATION_UNITES_SEULES (6 etats, ponderee par l'usage K=8)"); for (int c = 0; c < 4; c++) sb.append(" ").append(CAT[c]).append("=").append(wN[c] == 0 ? "NA" : f3(wOk[c] / wN[c])).append("(unites ").append(nUnits[c]).append(", parfaites ").append(nPerfect[c]).append(")"); sb.append('\n');
        // sélections oracles : retirer les chevauchants / les regroupements (sans réentraînement)
        for (int drop : new int[] { 3, 2 }) { List<Integer> off = new ArrayList<>(); for (int x = 0; x < m.lib.seq.size(); x++) if (m.lib.active.get(x) && !m.lib.isLetter(x) && category(m.lib.seq.get(x)) == drop) { off.add(x); m.lib.active.set(x, false); }
            StringBuilder s2 = new StringBuilder(); for (int K : new int[] { 3, 8 }) { Random r = new Random(5000 + K), rb2 = new Random(6000 + K); int ok = 0; for (int i = 0; i < N; i++) { AbsWorld.Ex e = W.trainable(W.w.gen(r, 0, K, K)); int[] L = Seg05.letters(e); int x0 = r.nextInt(6); long sd = rb2.nextLong(); if (predictUnits(m, x0, m.lib.parse(L, 0, L.length, null, -1), 0, new Random(sd)) == W.exec(x0, L, 0, L.length)) ok++; } s2.append(" K").append(K).append("=").append(f3(ok / (double) N)); }
            for (int x : off) m.lib.active.set(x, true); sb.append("SELECTION_ORACLE sans_").append(CAT[drop]).append(" (").append(off.size()).append(" retires)").append(s2).append('\n'); }
        return sb.toString(); }

    public static void main(String[] a) { String cond = a[0]; long init = Long.parseLong(a[1]); long lex = Long.parseLong(a[2]); int upd = Integer.parseInt(a[3]); int N = Integer.parseInt(a[4]); int nd = a.length > 5 ? Integer.parseInt(a[5]) : 200;
        long t0 = System.currentTimeMillis(); Seg05 W = new Seg05(lex); StringBuilder log = new StringBuilder(); Seg05.Model m = build(W, cond, init, lex, upd, N, log);
        System.out.println("SEG05DIAG cond=" + cond + " init=" + init + " lex=" + lex + " upd=" + upd + " N=" + N + " n_diag=" + nd); System.out.print(log);
        System.out.println("REPRODUCTION ACC_T1 LONG(\"K8\", K uniforme 6-11)=" + f3(W.accT1(m, 8, 2, 200, 1008, false)) + " LONG(\"K6\")=" + f3(W.accT1(m, 6, 2, 200, 1006, false)) + " K3=" + f3(W.accT1(m, 3, 0, 200, 1003, false)));
        System.out.print(new Seg05Diag(W).run(m, nd)); System.out.println("TOTAL_SECS " + (System.currentTimeMillis() - t0) / 1000); }
}
