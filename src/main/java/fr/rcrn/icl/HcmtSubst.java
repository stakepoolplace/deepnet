package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — substituabilité corrigée (directive « Fermeture fonctionnelle… » §7 ; audit Codex R5). Remplace, dans un cadre DÉCLARÉ et sans réécrire le pilote 1,
 * la mesure `HcmtRun.substitution` dont la « réponse inchangée sous synonyme » est satisfaite par un modèle constant.
 * Paires contrefactuelles (COMP, VAL), même épisode, un mot remplacé :
 *  - SYNONYME (même fonction ; réponse oracle inchangée) : réussite = réponses JUSTES sur les deux épisodes ;
 *  - AUTRE FONCTION choisie pour que la réponse oracle CHANGE (discriminant) : réussite = réponses justes sur les deux ;
 *    un modèle constant échoue (au plus une des deux réponses est juste).
 * Identité des représentations (modèles hiérarchiques) : cosinus de E entre l'unité d'origine et l'unité substituée, seulement si le modèle a découpé
 * EXACTEMENT la plage du mot dans les deux épisodes (alignement par plages ; frontières découvertes) ; la couverture de l'alignement est rapportée.
 */
public final class HcmtSubst {
    static String f3(double x) { return Hcmt.f3(x); }
    /** plages [a, b) des unités du modèle (positions de jetons) d'après ends1. */
    static List<int[]> spans(Hcmt.In x, boolean[] ends) { List<int[]> l = new ArrayList<>(); int st = 0; for (int t = 0; t < ends.length; t++) if (ends[t] || t == ends.length - 1) { l.add(new int[] { x.from + st, x.from + t + 1 }); st = t + 1; } return l; }
    static int spanIndex(List<int[]> sp, int a, int b) { for (int j = 0; j < sp.size(); j++) if (sp.get(j)[0] == a && sp.get(j)[1] == b) return j; return -1; }
    static int oracleAfterSwap(HcmtWorld w, HcmtWorld.Episode e, int pos, int w2) { int x = e.x0; // suite des fonctions recalculée depuis les mots (fseq non utilisé)
        List<Integer> fs = new ArrayList<>(); int t = 0; while (t < e.length()) { int wid = e.wordIds[t]; if (wid >= 0 && (t == 0 || e.wordIds[t - 1] != wid || e.unitEnds[t - 1] == 1)) { fs.add(t == pos ? w.wordF[w2] : w.wordF[wid]); t += w.words[wid].length; } else t++; }
        for (int f : fs) x = w.apply(f, x); return x; }

    public static String subst(Hcmt m, HcmtWorld w, int N, long seed) { Random r = new Random(seed); int nS = 0, okS = 0, nO = 0, okO = 0, cohS = 0; int align = 0, alignTry = 0; double cS = 0, cO = 0; int nCS = 0, nCO = 0, oracleOk = 0;
        while (nS < N && nO < 4 * N) { HcmtWorld.Episode e = w.gen(r, HcmtWorld.Split.VAL, HcmtWorld.COMP); int pos = -1, syn = -1;
            for (int t = 1; t < e.length() && pos < 0; t++) if (e.wordIds[t] >= 0 && (e.wordIds[t - 1] != e.wordIds[t] || e.unitEnds[t - 1] == 1)) { int f = w.wordF[e.wordIds[t]]; if (w.fWords[f].length > 1 && r.nextBoolean()) { pos = t; syn = w.fWords[f][0] == e.wordIds[t] ? w.fWords[f][1] : w.fWords[f][0]; } }
            if (pos < 0) continue; int wid = e.wordIds[pos]; if (oracleAfterSwap(w, e, pos, wid) == e.answer) oracleOk++;
            int other = -1; for (int tries = 0; tries < 40; tries++) { int c = r.nextInt(HcmtWorld.NW); if (w.wordF[c] != w.wordF[wid] && oracleAfterSwap(w, e, pos, c) != e.answer) { other = c; break; } }
            Hcmt.In x = HcmtRun.toIn(e), xs = HcmtRun.swapWord(w, e, pos, syn); int ys = oracleAfterSwap(w, e, pos, syn); xs.answer = ys;
            Tape.reset(); Hcmt.R R0 = m.fwd(x, null, null); int a0 = argmax(R0.ans); Tape.reset(); Hcmt.R Rs = m.fwd(xs, null, null); int as = argmax(Rs.ans);
            nS++; if (a0 == e.answer && as == ys) okS++; if (a0 == as) cohS++;
            if (!m.cfg.flat) { alignTry++; List<int[]> sp0 = spans(x, R0.ends1), sps = spans(xs, Rs.ends1); int j0 = spanIndex(sp0, pos, pos + w.words[wid].length), js = spanIndex(sps, pos, pos + w.words[syn].length);
                if (j0 >= 0 && js >= 0) { align++; cS += HcmtRun.cos(R0.outs.get(0).E.copyOfRow(j0), Rs.outs.get(0).E.copyOfRow(js)); nCS++; } }
            if (other >= 0) { Hcmt.In xo = HcmtRun.swapWord(w, e, pos, other); int yo = oracleAfterSwap(w, e, pos, other); Tape.reset(); Hcmt.R Ro = m.fwd(xo, null, null); int ao = argmax(Ro.ans); nO++; if (a0 == e.answer && ao == yo) okO++;
                if (!m.cfg.flat) { List<int[]> sp0 = spans(x, R0.ends1), spo = spans(xo, Ro.ends1); int j0 = spanIndex(sp0, pos, pos + w.words[wid].length), jo = spanIndex(spo, pos, pos + w.words[other].length); if (j0 >= 0 && jo >= 0) { cO += HcmtRun.cos(R0.outs.get(0).E.copyOfRow(j0), Ro.outs.get(0).E.copyOfRow(jo)); nCO++; } } } }
        return "SUBSTITUTION2(COMP) oracle_coherent=" + oracleOk + "/" + nS + " | synonyme_deux_justes=" + f3(okS / (double) Math.max(1, nS)) + " (reponse_inchangee=" + f3(cohS / (double) Math.max(1, nS)) + ", n=" + nS + ")"
            + " autre_fonction_discriminante_deux_justes=" + f3(okO / (double) Math.max(1, nO)) + " (n=" + nO + ")"
            + (m.cfg.flat ? "" : " | alignement_plages=" + f3(align / (double) Math.max(1, alignTry)) + " cos_E_synonyme_aligne=" + f3(nCS == 0 ? Double.NaN : cS / nCS) + " cos_E_autre_aligne=" + f3(nCO == 0 ? Double.NaN : cO / nCO)); }
    static int argmax(Mat m) { int b = 0; for (int j = 1; j < m.c; j++) if (m.get(0, j) > m.get(0, b)) b = j; return b; }
}
