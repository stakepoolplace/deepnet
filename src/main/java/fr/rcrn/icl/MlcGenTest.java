package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;

import java.util.*;

/** Contrôles techniques de MlcGen : longueurs construites, invariance NOPE au décalage, sensibilité ABS, apprentissage, bornes de position. */
public final class MlcGenTest {
    static int ok = 0, ko = 0;
    static void check(String n, boolean c) { System.out.println((c ? "OK   " : "FAIL ") + n); if (c) ok++; else ko++; }
    public static void main(String[] a) { Random r = new Random(3);
        MlcGen.Ep e = MlcGen.build(r, 4, 2, 5, 0); check("longueur = 1 + np(4 + d) + f + 3 (" + e.tok.length + ")", e.tok.length == 1 + 4 * (4 + 2) + 5 + 3); check("réponse = couleur liée au mot interrogé", e.tok[e.ansPos] == MlcS1Rep.ANS && e.ans >= MlcS1Rep.C0);
        MlcGen n = new MlcGen("NOPE", 1), ab = new MlcGen("ABS", 1); MlcGen.Ep e0 = MlcGen.build(new Random(5), 3, 0, 0, 0), e1 = MlcGen.build(new Random(5), 3, 0, 0, 20);
        Tape.reset(); double h0 = n.hidden(e0).get(e0.ansPos, 0); Tape.reset(); double h1 = n.hidden(e1).get(e1.ansPos, 0); check("NOPE : invariant au décalage de position", h0 == h1);
        Tape.reset(); double a0 = ab.hidden(e0).get(e0.ansPos, 0); Tape.reset(); double a1 = ab.hidden(e1).get(e1.ansPos, 0); check("ABS : sensible au décalage de position", a0 != a1);
        MlcGen m = new MlcGen("ABS", 2); Random rt = new Random(1); double l0 = 0, l1 = 0; for (int i = 0; i < 20; i++) { Tape.reset(); l0 += m.loss(m.trainEp(new Random(100 + i), "BASE")).get(0, 0); } m.train("BASE", 60, 2, 1000); for (int i = 0; i < 20; i++) { Tape.reset(); l1 += m.loss(m.trainEp(new Random(100 + i), "BASE")).get(0, 0); } check("apprentissage : la perte baisse (" + l0 / 20 + " → " + l1 / 20 + ")", l1 < l0);
        check("évaluation hors bornes de position → NA", Double.isNaN(m.acc(8, 3, 0, 80, 5, 1)));
        MlcGen o = new MlcGen("OFF", 1); boolean varied = false; Random ro = new Random(2); int first = o.trainEp(ro, "BASE").offset; for (int i = 0; i < 20; i++) if (o.trainEp(ro, "BASE").offset != first) varied = true; check("OFF : décalages de départ variés à l'entraînement", varied);
        System.out.println("TOTAL ok=" + ok + " echecs=" + ko); }
}
