package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;

import java.util.*;

/** Contrôles techniques de l'option « idiomes » de {@link HcmtWorld} et du niveau 2 à frontières de phrases fournies (directive §10). */
public final class HcmtIdiomTest {
    static int ok = 0, fail = 0;
    static void check(String m, boolean c) { System.out.println((c ? "OK   " : "FAIL ") + m); if (c) ok++; else fail++; }

    /** solveur exact depuis les seuls jetons : lexique (code sans préfixe) → fids, puis règle d'idiome sur les paires consécutives. */
    static int solve(HcmtWorld w, int[] tok, boolean idioms) { int x = -1; List<Integer> fids = new ArrayList<>(); int i = 0;
        while (i < tok.length) { int t = tok[i]; if (t >= HcmtWorld.TOK_STATE && t < HcmtWorld.TOK_STATE + HcmtWorld.NS) { x = t - HcmtWorld.TOK_STATE; i++; continue; } if (t >= HcmtWorld.NL) { i++; continue; }
            int found = -1; for (int k = 0; k < w.words.length && found < 0; k++) { int[] s = w.words[k]; if (i + s.length <= tok.length) { boolean eq = true; for (int j = 0; j < s.length; j++) if (tok[i + j] != s[j]) eq = false; if (eq) found = k; } }
            fids.add(w.wordF[found]); i += w.words[found].length; }
        for (int j = 0; j < fids.size(); j++) { int d = idioms && j + 1 < fids.size() ? w.idiomOf(fids.get(j), fids.get(j + 1)) : -1; if (d >= 0) { x = w.applyIdiom(d, x); j++; } else x = w.apply(fids.get(j), x); } return x; }

    public static void main(String[] a) { long t0 = System.currentTimeMillis();
        for (long ws = 0; ws < 4; ws++) { HcmtWorld w = new HcmtWorld(ws);
            boolean disjoint = true, notHeld = true, differ = true; Set<Integer> u = new HashSet<>();
            for (int i = 0; i < HcmtWorld.NIDIOM; i++) { if (!u.add(w.idF[i]) || !u.add(w.idG[i])) disjoint = false; if (w.heldBi[w.idF[i]][w.idG[i]]) notHeld = false; for (int x = 0; x < HcmtWorld.NS; x++) if (w.applyIdiom(i, x) == w.apply(w.idG[i], w.apply(w.idF[i], x))) differ = false; }
            check("monde " + ws + " : idiomes sans fid commun, hors bigrammes retenus, effet ≠ composition pour tout x", disjoint && notHeld && differ);
            // taux 0 : instrument d'origine (mêmes épisodes qu'un monde neuf, champ phraseEnds = fins de mots)
            HcmtWorld w0 = new HcmtWorld(ws); Random r1 = new Random(3), r2 = new Random(3); boolean same = true, pe = true;
            for (int i = 0; i < 300; i++) { HcmtWorld.Episode e1 = w.gen(r1, HcmtWorld.Split.TRAIN), e2 = w0.gen(r2, HcmtWorld.Split.TRAIN); if (!Arrays.equals(e1.tokens, e2.tokens) || e1.answer != e2.answer) same = false; if (!Arrays.equals(e1.phraseEnds, e1.unitEnds)) pe = false; }
            check("monde " + ws + " : taux 0 → épisodes identiques à l'instrument d'origine ; fins de phrases = fins d'unités", same && pe);
            w.idiomRate = 0.3; int n = 0, okS = 0, withId = 0, compWrong = 0; boolean ends2ok = true;
            for (HcmtWorld.Split sp : new HcmtWorld.Split[] { HcmtWorld.Split.TRAIN, HcmtWorld.Split.VAL, HcmtWorld.Split.TEST_STRUCT, HcmtWorld.Split.NEW_REALIZ, HcmtWorld.Split.NEW_WORLD }) { Random r = new Random(11 + sp.ordinal()); HcmtWorld ww = w.worldFor(sp);
                for (int i = 0; i < 600; i++) { HcmtWorld.Episode e = w.gen(r, sp, HcmtWorld.COMP); n++; if (solve(ww, e.tokens, true) == e.answer) okS++; int units = 0, phrases = 0; for (int t = 1; t < e.length() - 1; t++) { units += e.unitEnds[t]; phrases += e.phraseEnds[t]; } if (phrases < units) withId++; if (solve(ww, e.tokens, false) != e.answer) compWrong++;
                    Hcmt.In x = HcmtRun.toIn(e); int J = 0; for (boolean b : x.ends) if (b) J++; int J2 = 0; for (boolean b : x.ends2) if (b) J2++; if (x.ends2.length != J || J2 != phrases) ends2ok = false; } }
            check("monde " + ws + " : idiomes (taux 0,3) — solveur exact depuis les jetons " + okS + "/" + n + " ; épisodes COMP avec idiome " + String.format(Locale.ROOT, "%.2f", withId / (double) n) + " ; solveur compositionnel faux " + String.format(Locale.ROOT, "%.2f", compWrong / (double) n), okS == n && withId > 0.25 * n && compWrong > 0.2 * n);
            check("monde " + ws + " : frontières de niveau 2 (ends2) alignées sur les unités de niveau 1 ; nombre de phrases exact", ends2ok); }
        // niveau 2 à frontières fournies : unités consommées, attention et prédiction propres
        HcmtWorld w = new HcmtWorld(0); w.idiomRate = 0.3; Random r = new Random(5); HcmtWorld.Episode e = null; while (e == null) { HcmtWorld.Episode c = w.gen(r, HcmtWorld.Split.TRAIN, HcmtWorld.COMP); int u = 0, p = 0; for (int t = 1; t < c.length() - 1; t++) { u += c.unitEnds[t]; p += c.phraseEnds[t]; } if (p < u && u >= 4) e = c; }
        Hcmt m = HcmtRun.make("H3+local+lv2p", "PROVIDED", 1); m.initEma(); Hcmt.In x = HcmtRun.toIn(e); Tape.reset(); Hcmt.R R = m.fwd(x, null, null); int J1 = R.outs.get(0).J, J2 = R.outs.get(1).J; int ph = 0; for (boolean b : x.ends2) if (b) ph++;
        check("niveau 2 (frontières de phrases fournies) : J1 = " + J1 + " → J2 = " + J2 + " = nombre de phrases " + ph, J2 == ph && J2 < J1);
        Map<String, Double> g = m.gradNorms(x, 2, "lv2.pred", "lv2.st", "lv1.st"); check("niveau 2 : la perte conceptuelle entraîne sa propre prédiction et sa propre attention (pred " + Hcmt.f3(g.get("lv2.pred")) + ", st " + Hcmt.f3(g.get("lv2.st")) + ")", g.get("lv2.pred") > 0 && g.get("lv2.st") > 0);
        Map<String, Double> ga = m.gradNorms(x, 4, "lv2.tree", "lv2.st", "lv1.st", "s0."); check("niveau 2 : la réponse (lue au niveau 2, TREE du niveau 2) entraîne niveau 2, niveau 1 et niveau 0", ga.get("lv2.tree") > 0 && ga.get("lv2.st") > 0 && ga.get("lv1.st") > 0 && ga.get("s0.") > 0);
        Hcmt.Interv t = new Hcmt.Interv(); t.ovLevel = 1; t.ovIdx = J2 - 1; t.ovRow = Ops.constant(new double[][] { HcmtAudit.randVec(new Random(2)) }); Tape.reset(); Hcmt.R R2 = m.fwd(x, null, t);
        check("niveau 2 : attention causale (transplanter la dernière phrase ne change pas C2 des précédentes) et réponse modifiée", HcmtAudit.rowsDiff(R2.outs.get(1).C, R.outs.get(1).C, 0, J2 - 1) == 0 && HcmtAudit.diff(R2.ans, R.ans) > 0);
        System.out.println("TOTAL ok=" + ok + " echecs=" + fail + " secs=" + (System.currentTimeMillis() - t0) / 1000); }
}
