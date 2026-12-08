package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;

import java.util.*;

public final class Bind02Test {
    static int pass, fail; static void check(boolean ok, String m) { if (ok) pass++; else fail++; System.out.println((ok ? "PASS " : "FAIL ") + m); }
    public static void selftest() {
        double[][] voc = Bind02.vocab(1); Random r = new Random(2);
        { int amb = 0, multi = 0; for (int i = 0; i < 2000; i++) { Bind02.Ep e = Bind02.gen(r, false, voc, 2, 8); int c = 0; for (boolean b : e.target) if (b) c++; if (c != 1) amb++; } check(amb == 0, "UNIQ : la réponse inverse est toujours un singleton (" + amb + " ambiguïtés)"); for (int i = 0; i < 2000; i++) { Bind02.Ep e = Bind02.gen(r, true, voc, 2, 8); int c = 0; for (boolean b : e.target) if (b) c++; if (c >= 2) multi++; } check(multi > 300, "MULTI : l'entité interrogée occupe ≥ 2 rôles dans une fraction notable des épisodes (" + multi + "/2000) ; réponse = ensemble"); }
        { Bind02.Mod m = new Bind02.Mod("TPRO", "BIL", 1); Random q = new Random(3); for (int st = 0; st < 400; st++) { m.ps.zeroGrad(); for (int b = 0; b < 16; b++) { Bind02.Ep e = Bind02.gen(q, false, voc, 2, 4); Tape.reset(); Tape.backward(Bind02.loss(m, e, false)); } m.ps.scaleGrad(1.0 / 16); m.ps.clipGlobalNorm(1.0); m.ps.adamStep(2e-3 * Math.min(1.0, (st + 1) / 50.0)); } double a = Bind02.eval(m, false, voc, 3, 300, 5); check(a >= 0.9, "TPRO + tête bilinéaire (biais fourni) : lecture entité→rôle apprise rapidement (" + a + " à 400 pas, n=3)"); }
        { Bind02.Mod m = new Bind02.Mod("TPRO", "MLP", 1); Tape.reset(); Bind02.Ep e = Bind02.gen(new Random(4), false, voc, 3, 3); Mat lg = m.logits(e); check(lg.r == 1 && lg.c == Bind02.NR, "tête MLP de référence : logits [1×8]"); }
        System.out.println("RESUME " + pass + " PASS, " + fail + " FAIL"); }
}
