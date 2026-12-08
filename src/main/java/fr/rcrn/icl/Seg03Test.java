package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;

import java.util.*;

/** Contrôles techniques de Seg03 (SEG-01) : non-fuite d'avenir, non-usage des étiquettes, gel, comptes de frontières. */
public final class Seg03Test {
    static int ok = 0, ko = 0;
    static void check(String n, boolean c) { System.out.println((c ? "OK   " : "FAIL ") + n); if (c) ok++; else ko++; }
    static Seg03.M model(String cond, int look) { Seg03.Opt o = Seg03.Opt.parse(cond, new String[] { "look=" + look }, 0); return new Seg03.M(o, new AbsWorld(17), 5); }
    static AbsWorld.Ex withLetters(AbsWorld.Ex e, int from, Random r) { AbsWorld.Ex f = new AbsWorld.Ex(); f.tok = e.tok.clone(); f.end = e.end.clone(); f.motifs = e.motifs; f.state = e.state; f.answer = e.answer; f.K = e.K; f.variantCode = e.variantCode; for (int i = from + 2; i < f.tok.length - 1; i++) f.tok[i] = r.nextInt(AbsWorld.NL); return f; }

    public static void main(String[] a) {
        AbsWorld w = new AbsWorld(17); Random r = new Random(3);
        // 1. causalité du segmentateur appris (look=0) : p_j ne dépend pas des lettres > j ; look=1 dépend de la lettre suivante (contrôle positif)
        { Seg03.M m = model("F", 0), m1 = model("F", 1); boolean causal = true, leak1 = false; for (int t = 0; t < 50; t++) { AbsWorld.Ex e = w.gen(r, 0, 3, 5); int T = e.n() - 3; int j = r.nextInt(T - 1); AbsWorld.Ex f = withLetters(e, j + 1, r);
                Seg03.Fwd fe = m.run(e, new Random(1), false), ff = m.run(f, new Random(1), false); for (int k = 0; k <= j; k++) if (Math.abs(fe.p[k] - ff.p[k]) > 1e-12) causal = false;
                Seg03.Fwd ge = m1.run(e, new Random(1), false), gf = m1.run(f, new Random(1), false); if (Math.abs(ge.p[j] - gf.p[j]) > 1e-9) leak1 = true; }
            check("segmentateur causal (look=0) : p_k, k<=j, inchangé si lettres > j modifiées", causal); check("contrôle positif : look=1 voit la lettre suivante", leak1); }
        // 2. étiquettes de frontières non utilisées hors A
        for (String c : new String[] { "B", "C", "N", "D", "E", "E2", "F" }) { Seg03.M m = model(c, 0); boolean same = true; for (int t = 0; t < 20; t++) { AbsWorld.Ex e = w.gen(r, 0, 2, 4); AbsWorld.Ex f = withLetters(e, 1000, r); Arrays.fill(f.end, false); f.end[3] = true;
                Seg03.Fwd fe = m.run(e, new Random(9), false), ff = m.run(f, new Random(9), false); for (int k = 0; k < 6; k++) if (Math.abs(fe.logits.get(0, k) - ff.logits.get(0, k)) > 1e-12) same = false; } check("cond " + c + " : sorties identiques si les étiquettes de frontières sont corrompues", same); }
        { Seg03.M m = model("A", 0); boolean diff = false; for (int t = 0; t < 20 && !diff; t++) { AbsWorld.Ex e = w.gen(r, 0, 3, 4); AbsWorld.Ex f = withLetters(e, 1000, r); Arrays.fill(f.end, false); f.end[f.end.length - 2] = true; Seg03.Fwd fe = m.run(e, new Random(9), false), ff = m.run(f, new Random(9), false); for (int k = 0; k < 6; k++) if (Math.abs(fe.logits.get(0, k) - ff.logits.get(0, k)) > 1e-9) diff = true; } check("contrôle positif : A utilise les frontières fournies", diff); }
        // 3. modèle de lettres (D) causal
        { Seg03.M m = model("D", 0); boolean causal = true; for (int t = 0; t < 30; t++) { AbsWorld.Ex e = w.gen(r, 0, 3, 5); int[] L = Seg03.M.letters(e); int j = r.nextInt(L.length - 1); int[] L2 = L.clone(); for (int k = j + 1; k < L.length; k++) L2[k] = r.nextInt(AbsWorld.NL); double[] s1 = m.surprisal(L), s2 = m.surprisal(L2); for (int k = 0; k <= j; k++) if (Math.abs(s1[k] - s2[k]) > 1e-12) causal = false; } check("D : surprise en j indépendante des lettres > j", causal); }
        // 4. comptes de frontières
        { Seg03.M mb = model("B", 0), mn = model("N", 0); boolean okb = true, okn = true; for (int t = 0; t < 30; t++) { AbsWorld.Ex e = w.gen(r, 0, 2, 5); boolean[] b = mb.fixedBounds(e, new Random(1)), n = mn.fixedBounds(e, new Random(1)); int T = b.length; for (int j = 0; j < T - 1; j++) { if (b[j] != ((j + 1) % 3 == 0)) okb = false; if (n[j]) okn = false; } if (!b[T - 1] || !n[T - 1]) { okb = false; okn = false; } } check("B : largeur 3 + fin forcée", okb); check("N : un seul segment", okn); }
        // 5. gel de l'opérateur en phase 1 (E) ; segmentateur mis à jour
        { Seg03.Opt o = Seg03.Opt.parse("E", new String[] { "batch=4" }, 0); Seg03.M m = new Seg03.M(o, w, 5); double[] before = snap(m.psO), hb = snap(m.psS); Seg03.trainAnswer(m, w, 5, 5, 1, 77, o); double[] after = snap(m.psO), ha = snap(m.psS);
            check("E phase 1 : paramètres de l'opérateur inchangés", Arrays.equals(before, after)); check("E phase 1 : segmentateur mis à jour", !Arrays.equals(hb, ha)); }
        // 6. gradient vers le segmentateur (estimateur direct) non nul en F
        { Seg03.M m = model("F", 0); m.psS.zeroGrad(); AbsWorld.Ex e = w.gen(r, 0, 3, 3); Seg03.Fwd f = m.run(e, new Random(1), false); Tape.backward(Ops.crossEntropyRows(f.logits, new int[] { e.answer })); check("F : gradient non nul vers le segmentateur", m.psS.gradNorm() > 0); }
        // 7. surapprentissage d'un petit ensemble en A (instrument apprenable)
        { Seg03.Opt o = Seg03.Opt.parse("A", new String[0], 0); Seg03.M m = new Seg03.M(o, w, 5); List<AbsWorld.Ex> set = new ArrayList<>(); for (int i = 0; i < 16; i++) set.add(w.gen(r, 0, 2, 3)); for (int st = 0; st < 300; st++) { m.psO.zeroGrad(); for (AbsWorld.Ex e : set) { Seg03.Fwd f = m.run(e, new Random(1), false); Tape.backward(Ops.crossEntropyRows(f.logits, new int[] { e.answer })); } Seg03.step(m.psO, st, set.size(), 3e-3); }
            int c = 0; for (AbsWorld.Ex e : set) if (m.predict(e, new Random(1)) == e.answer) c++; check("A : surapprentissage de 16 exemples (" + c + "/16)", c == 16); }
        System.out.println("TOTAL ok=" + ok + " echecs=" + ko); }
    static double[] snap(ParamStore ps) { List<Double> v = new ArrayList<>(); for (Param p : ps.all()) for (double x : p.v) v.add(x); double[] o = new double[v.size()]; for (int i = 0; i < o.length; i++) o[i] = v.get(i); return o; }
}
