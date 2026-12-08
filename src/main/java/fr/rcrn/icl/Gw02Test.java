package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;

import java.io.*;
import java.util.*;

/** V21 — GW-02 : contrôles techniques des régimes (aucun entraînement long). */
public final class Gw02Test {
    static int pass = 0, fail = 0; static StringBuilder log = new StringBuilder();
    static void check(boolean ok, String what) { if (ok) pass++; else fail++; String s = (ok ? "PASS " : "FAIL ") + what; System.out.println(s); log.append(s).append('\n'); }
    static double gn(ParamStore ps, String prefix) { double s = 0; for (Param p : ps.all()) if (p.name.startsWith(prefix)) for (double g : p.g) s += g * g; return Math.sqrt(s); }
    public static void selftest() throws IOException {
        Random r = new Random(4); boolean ok = true, okT = true, okE = true, okLF = true, okLG = true; for (int i = 0; i < 2000; i++) { Gw01.Ex e = Gw01.gen(r, 0); Gw02.Smp o = Gw02.oracle(e); if (o.target != e.answer) ok = false; int s = e.s; for (int k = 1; k < 7; k++) if (o.tok[k] != e.f[s]) okT = false; for (int k = 7; k < 13; k++) if (o.tok[k] != e.g[s]) okT = false;
            Gw02.Smp lf = Gw02.lookF(e), lg = Gw02.lookG(e); if (lf.target != e.f[s] || lg.target != e.g[s]) okE = false; for (int k = 7; k < 13; k++) if (lf.tok[k] != Gw01.MASK) okLF = false; for (int k = 1; k < 7; k++) if (lg.tok[k] != Gw01.MASK) okLG = false;
            for (int lv = 0; lv < 3; lv++) { Gw02.Smp c = Gw02.stage(e, r, lv); int a = c.tok[1 + s], b = c.tok[7 + s]; if (a != e.f[s] || b != e.g[s] || c.target != e.answer) ok = false; } }
        check(ok, "oracle/curriculum : la réponse et f[s], g[s] sont préservés"); check(okT, "oracle : tables constantes égales à f[s], g[s]"); check(okE && okLF && okLG, "fonctions élémentaires : cibles exactes, vues non pertinentes masquées");
        int[] distinct = new int[3]; for (int i = 0; i < 500; i++) { Gw01.Ex e = Gw01.gen(r, 0); for (int lv = 0; lv < 3; lv++) { Gw02.Smp c = Gw02.stage(e, r, lv); Set<Integer> st = new HashSet<>(); for (int k = 1; k < 7; k++) st.add(c.tok[k]); distinct[lv] += st.size(); } }
        check(distinct[0] == 500 && distinct[1] < distinct[2] && distinct[1] > distinct[0], "curriculum : nombre de valeurs distinctes croissant (" + Arrays.toString(distinct) + ")");
        boolean heldFree = true; for (int i = 0; i < 3000; i++) { Gw01.Ex e = Gw01.gen(r, 0); if (Gw01.held(e.op, e.s)) heldFree = false; } check(heldFree, "aucune cellule retenue dans les échantillons d'entraînement");
        // gradients et têtes auxiliaires
        for (String arch : new String[] { "G0", "G3" }) { Gw02.Mod m = new Gw02.Mod(Gw01.build(arch, 1), true, 1); Gw01.Ex e = Gw01.gen(r, 0); Gw02.Smp s = Gw02.fromEx(e); m.net.ps.zeroGrad(); Tape.reset(); Mat l = m.auxLoss0(s); Tape.backward(l);
            double auxG = gn(m.net.ps, "aux"); boolean up = arch.equals("G0") ? gn(m.net.ps, "m.b0") > 0 : gn(m.net.ps, "s0") > 0 && gn(m.net.ps, "s1") > 0; check(auxG > 0 && up, arch + " : la perte auxiliaire atteint les têtes auxiliaires et les encodeurs correspondants"); }
        { Gw02.Mod m = new Gw02.Mod(Gw01.build("G3", 1), true, 1); Gw02.Smp s = Gw02.fromEx(Gw01.gen(r, 0)); m.net.ps.zeroGrad(); Tape.reset(); Mat l = Ops.crossEntropyRows(m.logits(s.tok), new int[] { s.target }); Tape.backward(l); check(gn(m.net.ps, "aux") == 0 && gn(m.net.ps, "s2") > 0 && gn(m.net.ps, "gw") > 0, "régime FINAL (G3) : aucun gradient dans les têtes auxiliaires, gradients dans C et l'espace de travail"); }
        // gel
        check(Gw02.frozen("m.b0.l1") && Gw02.frozen("s1.tok") && !Gw02.frozen("m.head.W") && !Gw02.frozen("gw.wr") && !Gw02.frozen("head.W"), "ensemble gelé : encodeurs et blocs, pas les têtes ni l'espace de travail");
        // équivalence des deux écritures de logits : le Mod doit reproduire Gw01.Net.logits
        for (String arch : new String[] { "G0", "G3" }) { Gw01.Net n = Gw01.build(arch, 2); Gw02.Mod m = new Gw02.Mod(n, false, 2); Gw01.Ex e = Gw01.gen(r, 0); Tape.reset(); double[] a = m.logits(e.tok()).copyOfRow(0); Tape.reset(); double[] b = n.logits(e.tok(), null, null).copyOfRow(0); double d = 0; for (int i = 0; i < a.length; i++) d = Math.max(d, Math.abs(a[i] - b[i])); check(d < 1e-12, arch + " : logits instrumentés identiques à Gw01 (écart " + d + ")"); }
        // surapprentissage d'une tâche élémentaire (apprenabilité technique) : LOOKF, COMBINE
        for (String t : new String[] { "E1a", "E1c" }) { Gw02.Mod m = new Gw02.Mod(Gw01.build("G0", 3), false, 3); Random q = new Random(5); List<Gw02.Smp> ss = new ArrayList<>(); for (int i = 0; i < 16; i++) ss.add(Gw02.sample(t, "FINAL", q, 1.0)); for (int st = 0; st < 250; st++) { m.net.ps.zeroGrad(); for (Gw02.Smp s : ss) { Tape.reset(); Tape.backward(Ops.crossEntropyRows(m.logits(s.tok), new int[] { s.target })); } m.net.ps.scaleGrad(1.0 / 16); m.net.ps.clipGlobalNorm(1.0); m.net.ps.adamStep(2e-3 * Math.min(1, (st + 1) / 20.0)); }
            int c = 0; for (Gw02.Smp s : ss) { Tape.reset(); if (Gw01.argmax(m.logits(s.tok)) == s.target) c++; } check(c >= 15, t + " : surapprentissage de 16 exemples (" + c + "/16)"); }
        String s = "RESUME " + pass + " PASS, " + fail + " FAIL"; System.out.println(s); log.append(s).append('\n');
        try (PrintWriter pw = new PrintWriter("experiments/benchmarks/cog-20261202/v20/gw02/selftest-gw02.txt")) { pw.print(log); } if (fail > 0) System.exit(1); }
}
