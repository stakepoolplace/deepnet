package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;

import java.util.*;

/** Contrôles techniques de Seg04 (SEG-03) : causalité du segmenteur, non-usage des frontières hors A, variantes retenues absentes du flux, gradient vers le segmenteur, apprenabilité. */
public final class Seg04Test {
    static int ok = 0, ko = 0;
    static void check(String n, boolean c) { System.out.println((c ? "OK   " : "FAIL ") + n); if (c) ok++; else ko++; }
    static Seg04 model(String arm) { Seg04.Opt o = new Seg04.Opt(); o.arm = arm; return new Seg04(o, new AbsWorld(17), 5); }
    static AbsWorld.Ex copy(AbsWorld.Ex e) { AbsWorld.Ex f = new AbsWorld.Ex(); f.tok = e.tok.clone(); f.end = e.end.clone(); f.motifs = e.motifs; f.state = e.state; f.answer = e.answer; f.K = e.K; f.variantCode = e.variantCode; f.type = e.type; return f; }
    public static void main(String[] a) {
        AbsWorld w = new AbsWorld(17); Random r = new Random(3);
        for (String arm : new String[] { "S0", "S1", "S2", "S3", "S1o" }) { Seg04 m = model(arm); boolean causal = true; for (int t = 0; t < 40; t++) { AbsWorld.Ex e = m.trainable(w.gen(r, 0, 3, 5)); int[] L = Seg04.letters(e); int j = r.nextInt(L.length - 1); int[] L2 = L.clone(); for (int k = j + 1; k < L.length; k++) L2[k] = r.nextInt(AbsWorld.NL);
                Tape.reset(); boolean[] h1 = m.scan(L, null, m.z0(0), false, null).hard; Tape.reset(); boolean[] h2 = m.scan(L2, null, m.z0(0), false, null).hard; for (int k = 0; k <= j; k++) if (h1[k] != h2[k]) causal = false; } check(arm + " : décisions de frontière k<=j inchangées si lettres > j modifiées", causal); }
        for (String arm : new String[] { "S0", "S3", "D", "N" }) { Seg04 m = model(arm); boolean same = true; for (int t = 0; t < 20; t++) { AbsWorld.Ex e = m.trainable(w.gen(r, 0, 2, 4)); AbsWorld.Ex f = copy(e); Arrays.fill(f.end, false); f.end[3] = true; if (m.predict(e, 2) != m.predict(f, 2)) same = false; Tape.reset(); Mat z1 = m.run(e, 2, null).z; Tape.reset(); Mat z2 = m.run(f, 2, null).z; for (int k = 0; k < z1.c; k++) if (Math.abs(z1.get(0, k) - z2.get(0, k)) > 1e-12) same = false; } check(arm + " : sortie identique si les étiquettes de frontières sont corrompues", same); }
        { Seg04 m = model("A"); boolean diff = false; for (int t = 0; t < 20 && !diff; t++) { AbsWorld.Ex e = m.trainable(w.gen(r, 0, 3, 4)); AbsWorld.Ex f = copy(e); Arrays.fill(f.end, false); f.end[f.end.length - 2] = true; Tape.reset(); Mat z1 = m.run(e, 2, null).z; Tape.reset(); Mat z2 = m.run(f, 2, null).z; for (int k = 0; k < z1.c; k++) if (Math.abs(z1.get(0, k) - z2.get(0, k)) > 1e-9) diff = true; } check("contrôle positif : A utilise les frontières fournies", diff); }
        { Seg04 m = model("S0"); int held = 0, any = 0; for (int i = 0; i < 20000; i++) { AbsWorld.Ex e = w.gen(r, 0, 1, 4); if (m.usesHeld(e)) any++; if (m.usesHeld(m.trainable(e))) held++; } check("variantes retenues : présentes dans le générateur brut (" + any + ") et absentes après filtrage (" + held + ")", any > 0 && held == 0); }
        { Seg04 m = model("S0"); m.psS.zeroGrad(); Tape.reset(); Tape.backward(m.t1Loss(m.trainable(w.gen(r, 0, 3, 3)), 1)); check("S0 : gradient non nul vers le segmenteur", m.psS.gradNorm() > 0); }
        { Seg04 m = model("S2"); m.psS.zeroGrad(); Tape.reset(); Tape.backward(m.t3Loss(new Random(4))); check("T3 (candidats isolés, prior déclaré) : aucun gradient vers le segmenteur", m.psS.gradNorm() == 0); }
        { Seg04 m = model("A"); List<AbsWorld.Ex> set = new ArrayList<>(); int[] x0 = new int[16]; for (int i = 0; i < 16; i++) { set.add(m.trainable(w.gen(r, 0, 2, 3))); x0[i] = r.nextInt(6); } for (int st = 0; st < 300; st++) { m.psO.zeroGrad(); for (int i = 0; i < 16; i++) { Tape.reset(); Tape.backward(m.t1Loss(set.get(i), x0[i])); } Seg04.step(m.psO, 16, 3e-3); }
            int c = 0; for (int i = 0; i < 16; i++) if (m.predict(set.get(i), x0[i]) == AbsWorld.COMP[x0[i]][Seg04.prod(w, set.get(i))]) c++; check("A : surapprentissage de 16 exemples (" + c + "/16)", c == 16); }
        System.out.println("TOTAL ok=" + ok + " echecs=" + ko); }
}
