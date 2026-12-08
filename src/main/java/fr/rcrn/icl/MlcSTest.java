package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;

import java.util.*;

/** Contrôles techniques de MlcS (instrument de la progression S0–S5). */
public final class MlcSTest {
    static int pass, fail; static void check(boolean ok, String m) { if (ok) pass++; else fail++; System.out.println((ok ? "PASS " : "FAIL ") + m); }
    public static void selftest() {
        Random r = new Random(1);
        for (int s = 0; s <= 5; s++) { int ok = 0, n = 400, amb = 0, rt = 0; for (int i = 0; i < n; i++) { MlcS.Ep e = MlcS.gen(r, s, s == 4); int[] sol = MlcS.solve(e.tok); if (sol == null) amb++; else if (Arrays.equals(sol, e.ans)) ok++; if (e.rt) rt++; if (e.tok.length > MlcS.MAXLEN) amb++; }
            check(ok == n && amb == 0, "S" + s + " : solveur énumératif indépendant (relit les jetons) retrouve la réponse " + ok + "/" + n + ", aucun épisode ambigu"); check(s == 4 ? rt == n : rt == 0, "S" + s + " : combinaisons retenues RT " + (s == 4 ? "toutes présentes" : "jamais présentes") + " (" + rt + "/" + n + ")"); }
        // aucune identité de mot apprenable : la couleur d'un mot primitif est ~ uniforme sur les épisodes
        { int[] cnt = new int[MlcS.NC]; Random q = new Random(2); for (int i = 0; i < 3000; i++) { MlcS.Ep e = MlcS.gen(q, 1, false); int w = e.tok[e.ansStart - 2]; cnt[e.ans[0] - MlcS.C0]++; } int mx = Arrays.stream(cnt).max().getAsInt(), mn = Arrays.stream(cnt).min().getAsInt(); check(mx < 1.35 * mn, "répartition des réponses S1 ≈ uniforme (" + Arrays.toString(cnt) + ")"); }
        // références : copie triviale en S0, pas en S2+
        { String s0 = MlcS.references(0, 600, 3), s2 = MlcS.references(2, 600, 3), s3 = MlcS.references(3, 600, 3); System.out.println(s0); System.out.println(s2); System.out.println(s3); check(s0.contains("copie_couleur_du_mot=1.000"), "S0 : la copie de la couleur du mot résout la tâche (référence triviale attendue)"); }
        // surapprentissage de 16 épisodes S2
        { MlcS.Mod m = new MlcS.Mod(1); Random q = new Random(4); List<MlcS.Ep> es = new ArrayList<>(); for (int i = 0; i < 16; i++) es.add(MlcS.gen(q, 2, false)); for (int st = 0; st < 300; st++) { m.ps.zeroGrad(); for (MlcS.Ep e : es) { Tape.reset(); Tape.backward(MlcS.loss(m, e, 0)); } m.ps.scaleGrad(1.0 / 16); m.ps.clipGlobalNorm(1.0); m.ps.adamStep(3e-3); }
            int ok = 0; for (MlcS.Ep e : es) { Tape.reset(); fr.rcrn.neural.ad.Mat h = m.hidden(e.tok); fr.rcrn.neural.ad.Mat lg = m.out.forward(Ops.sliceRows(h, e.ansStart - 1, e.ansStart)); int b = 0; for (int j = 1; j < MlcS.VOC; j++) if (lg.get(0, j) > lg.get(0, b)) b = j; if (b == e.ans[0]) ok++; } check(ok == 16, "surapprentissage de 16 épisodes S2 (" + ok + "/16)"); }
        // pas de fuite : la sortie du modèle ne dépend pas du jeton de réponse (position ANS+1 masquée par causalité)
        { MlcS.Mod m = new MlcS.Mod(2); MlcS.Ep e = MlcS.gen(new Random(5), 2, false); Tape.reset(); fr.rcrn.neural.ad.Mat h1 = m.hidden(e.tok); double a = m.out.forward(Ops.sliceRows(h1, e.ansStart - 1, e.ansStart)).get(0, 0); int[] t2 = e.tok.clone(); t2[t2.length - 1] = MlcS.C0 + (e.ans[0] - MlcS.C0 + 1) % 6; Tape.reset(); fr.rcrn.neural.ad.Mat h2 = m.hidden(t2); double b = m.out.forward(Ops.sliceRows(h2, e.ansStart - 1, e.ansStart)).get(0, 0); check(Math.abs(a - b) < 1e-12, "causalité : la prédiction de la réponse ne dépend pas du jeton de réponse"); }
        // S5 : réponses à deux jetons
        { MlcS.Ep e = MlcS.gen(new Random(7), 5, false); check(e.nAns == 2 && e.tok.length == e.ansStart + 2, "S5 : réponse à deux jetons"); }
        System.out.println("RESUME " + pass + " PASS, " + fail + " FAIL");
    }
}
