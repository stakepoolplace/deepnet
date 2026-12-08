package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;

import java.io.*;
import java.util.*;

/** Contrôles techniques de GlobalWorkspace et de l'instrument GW-01 (disponibilité technique seulement ; aucun résultat comportemental). Sortie : gw01/selftest-gw01.txt. */
final class Gw01Test {
    static final StringBuilder LOG = new StringBuilder(); static int fails = 0;
    static void chk(String m, boolean ok) { LOG.append(ok ? "PASS " : "FAIL ").append(m).append('\n'); System.out.println((ok ? "PASS " : "FAIL ") + m); if (!ok) fails++; }
    static double maxDiff(Mat a, Mat b) { double d = 0; for (int i = 0; i < a.v.length; i++) d = Math.max(d, Math.abs(a.v[i] - b.v[i])); return d; }
    static double[] gradByPrefix(ParamStore ps, String... pre) { double[] g = new double[pre.length]; for (Param p : ps.all()) for (int i = 0; i < pre.length; i++) if (p.name.startsWith(pre[i])) for (double x : p.g) g[i] += x * x; return g; }
    static void selftest() throws IOException {
        Random r = new Random(5); String[] archs = { "G0", "G0x", "G1", "G1x3", "G2", "G3", "G3x3", "G4" };
        // 1. instrument
        String au = Gw01.audit(); LOG.append(au); System.out.println(au);
        chk("aucune cellule retenue dans l'entraînement/IID", au.contains("présentes à l'entraînement : 0"));
        { Random q = new Random(2); boolean ok = true; for (int i = 0; i < 2000; i++) { Gw01.Ex e = Gw01.gen(q, 2); ok &= e.answer == Gw01.ans(e.op, e.f[e.s], e.g[e.s]); int[] t = e.tok(); ok &= t[13] == e.s && t.length == 16; } chk("oracle = recalcul de la réponse (2000 exemples), jetons alignés", ok); }
        { Random q = new Random(3); int[] cnt = new int[6]; for (int i = 0; i < 12000; i++) cnt[Gw01.gen(q, 0).answer]++; int mx = 0, mn = 99999; for (int c : cnt) { mx = Math.max(mx, c); mn = Math.min(mn, c); } chk("réponses équilibrées (écart max/min < 1,12)", (double) mx / mn < 1.12); }
        { Random q = new Random(4); boolean ok = true; for (int i = 0; i < 500; i++) { Gw01.Ex e = Gw01.gen(q, 1); ok &= Gw01.held(e.op, e.s); } chk("mode cellules retenues ne produit que des cellules retenues", ok); }
        // paires contrefactuelles : changer un seul jeton de vue change la réponse attendue quand elle est utilisée
        { Random q = new Random(6); int changed = 0, tot = 0; for (int i = 0; i < 400; i++) { Gw01.Ex e = Gw01.gen(q, 0); Gw01.Ex f = new Gw01.Ex(); f.f = e.f.clone(); f.g = e.g.clone(); f.s = e.s; f.op = e.op; f.f[e.s] = (f.f[e.s] + 1) % 6; f.answer = Gw01.ans(f.op, f.f[f.s], f.g[f.s]); tot++; if (f.answer != e.answer) changed++; } chk("changer f[s] change toujours la réponse (" + changed + "/" + tot + ")", changed == tot); }
        // 2. composant
        { ParamStore ps = new ParamStore(); Random q = new Random(7); GlobalWorkspace g = new GlobalWorkspace(ps, "w", 16, 4, 3, 2, 2, GlobalWorkspace.Write.COMPETITIVE, false, 32, q); Mat M = g.init(); Mat[] pr = new Mat[3]; for (int k = 0; k < 3; k++) { pr[k] = new Mat(2, 16); for (int i = 0; i < pr[k].v.length; i++) pr[k].v[i] = q.nextGaussian(); }
            GlobalWorkspace.Trace tr = new GlobalWorkspace.Trace(); Mat Mn = g.write(M, pr, null, tr); chk("écriture : forme nSlots×d (capacité limitée)", Mn.r == 4 && Mn.c == 16);
            double kept = 0; for (double x : tr.keptMass.get(0)) kept += x; chk("top-k : exactement k propositions autorisées à écrire (k=2 sur 6)", Math.abs(kept - 2) < 1e-9);
            // une proposition exclue n'influence pas l'état (compétition dure)
            double[] sc = tr.keptMass.get(0); int ex = -1; for (int j = 0; j < 6; j++) if (sc[j] == 0) { ex = j; break; } Mat[] pr2 = new Mat[3]; for (int k = 0; k < 3; k++) pr2[k] = pr[k].detach(); int kk = ex / 2, rr = ex % 2; for (int c = 0; c < 16; c++) { double mm = 0; for (int i = 0; i < 4; i++) mm += M.get(i, c) / 4; pr2[kk].set(rr, c, pr2[kk].get(rr, c) - 5.0 * mm); } Mat Mn2 = g.write(M, pr2, null, null); chk("top-k : une proposition exclue ne modifie pas l'état écrit (diff " + String.format("%.2e", maxDiff(Mn, Mn2)) + ")", maxDiff(Mn, Mn2) < 1e-9); }
        { ParamStore ps = new ParamStore(); Random q = new Random(8); GlobalWorkspace g = new GlobalWorkspace(ps, "w", 16, 4, 3, 2, 0, GlobalWorkspace.Write.COMPETITIVE, true, 32, q); Mat M = g.init(); Mat[] gm = new Mat[1]; double[] gt = g.gatesOf(M, gm); boolean in01 = gt.length == 3; for (double x : gt) in01 &= x > 0 && x < 1; chk("routeur : une porte (0,1) par système, fonction de l'état du workspace", in01); }
        // 3. architectures
        for (String a : archs) { Gw01.Net m = Gw01.build(a, 1); Gw01.Ex e = Gw01.gen(r, 0); Tape.reset(); Mat l = m.logits(e.tok(), null, null); boolean ok = l.r == 1 && l.c == Gw01.VOC; m.ps.zeroGrad(); Tape.reset(); Tape.backward(Ops.crossEntropyRows(m.logits(e.tok(), null, null), new int[] { e.answer })); ok &= m.ps.gradNorm() > 0 && m.ps.allFinite(); chk(a + " : sortie 1×V, gradient fini non nul, params=" + m.params() + ", cycles=" + m.cycles, ok); }
        // 4. rétropropagation vers chaque composant
        for (String a : new String[] { "G1", "G2", "G3", "G4" }) { Gw01.Net m = Gw01.build(a, 2); Gw01.Ex e = Gw01.gen(r, 0); m.ps.zeroGrad(); Tape.reset(); Tape.backward(Ops.crossEntropyRows(m.logits(e.tok(), null, null), new int[] { e.answer }));
            double[] g = gradByPrefix(m.ps, "s0", "s1", "s2", a.equals("G1") ? "dp0" : "gw.pr0", a.equals("G1") ? "dp1" : "gw.pr1", a.equals("G1") ? "dp2" : "gw.pr2", a.equals("G1") ? "dr0" : "gw.rd0", a.equals("G1") ? "dr2" : a.equals("G2") ? "gw.acc" : "gw.wr", a.equals("G4") ? "gw.route" : "head");
            boolean ok = true; for (double x : g) ok &= x > 0; chk(a + " : gradient non nul dans encodeurs A/B/C, propositions, lectures, écriture/routeur (" + Arrays.toString(Arrays.stream(g).mapToObj(x -> String.format("%.0e", x)).toArray()) + ")", ok); }
        // 5. interventions
        for (String a : new String[] { "G1", "G2", "G3", "G4" }) { Gw01.Net m = Gw01.build(a, 3); Gw01.Ex e = Gw01.gen(r, 0); Tape.reset(); Mat base = m.logits(e.tok(), null, null).detach(); Tape.reset(); Mat base2 = m.logits(e.tok(), null, null).detach(); boolean ok = maxDiff(base, base2) < 1e-12; chk(a + " : déterministe", ok);
            for (int k = 0; k < 3; k++) { GlobalWorkspace.Iv iv = new GlobalWorkspace.Iv(); iv.ablate = new boolean[3]; iv.ablate[k] = true; Tape.reset(); chk(a + " : l'ablation du système " + k + " modifie la sortie", maxDiff(base, m.logits(e.tok(), iv, null)) > 1e-9); }
            GlobalWorkspace.Iv iv = new GlobalWorkspace.Iv(); iv.cycles = 1; Tape.reset(); chk(a + " : 1 cycle au lieu de " + m.cycles + " modifie la sortie", maxDiff(base, m.logits(e.tok(), iv, null)) > 1e-9);
            // donneur = soi-même : sortie inchangée (le remplacement est une identité)
            GlobalWorkspace.Trace tr = new GlobalWorkspace.Trace(); Tape.reset(); m.logits(e.tok(), null, tr); GlobalWorkspace.Iv dv = new GlobalWorkspace.Iv(); dv.donor = new Mat[tr.props.size()][]; for (int c = 0; c < dv.donor.length; c++) { dv.donor[c] = new Mat[3]; dv.donor[c][0] = tr.props.get(c)[0]; } Tape.reset(); chk(a + " : donneur = soi-même ne change pas la sortie", maxDiff(base, m.logits(e.tok(), dv, null)) < 1e-9);
            if (!a.equals("G1")) { GlobalWorkspace.Iv rv = new GlobalWorkspace.Iv(); rv.resetEachCycle = true; Tape.reset(); chk(a + " : réinitialisation du workspace à chaque cycle modifie la sortie", maxDiff(base, m.logits(e.tok(), rv, null)) > 1e-9); GlobalWorkspace.Iv fv = new GlobalWorkspace.Iv(); fv.freezeWorkspace = true; Tape.reset(); chk(a + " : lecture nulle du workspace modifie la sortie", maxDiff(base, m.logits(e.tok(), fv, null)) > 1e-9); } }
        // 6. contrôle du contournement : aucun chemin direct d'un système vers la tête en G2–G4 (la tête ne lit que le workspace)
        { Gw01.Net m = Gw01.build("G3", 4); Gw01.Ex e = Gw01.gen(r, 0), e2 = Gw01.gen(r, 0); GlobalWorkspace.Iv fv = new GlobalWorkspace.Iv(); fv.freezeWorkspace = true; fv.cycles = 0; Tape.reset(); Mat a1 = m.logits(e.tok(), fv, null).detach(); Tape.reset(); Mat a2 = m.logits(e2.tok(), fv, null).detach(); chk("G3 : avec 0 cycle (workspace jamais écrit) la sortie ne dépend plus de l'entrée (aucun contournement)", maxDiff(a1, a2) < 1e-9); }
        // 7. sur-apprentissage de 16 exemples fixes
        for (String a : archs) { Gw01.Net m = Gw01.build(a, 5); Random q = new Random(11); List<Gw01.Ex> fx = new ArrayList<>(); for (int i = 0; i < 16; i++) fx.add(Gw01.gen(q, 0)); for (int st = 0; st < 500; st++) { m.ps.zeroGrad(); for (Gw01.Ex e : fx) { Tape.reset(); Tape.backward(Ops.crossEntropyRows(m.logits(e.tok(), null, null), new int[] { e.answer })); } m.ps.scaleGrad(1.0 / 16); m.ps.clipGlobalNorm(1.0); m.ps.adamStep(2e-3); }
            int ok = 0; for (Gw01.Ex e : fx) { Tape.reset(); if (Gw01.argmax(m.logits(e.tok(), null, null)) == e.answer) ok++; } chk(a + " : sur-apprentissage de 16 exemples fixes (" + ok + "/16)", ok >= 14); }
        String res = fails == 0 ? "SELFTEST_GW01_OK" : "SELFTEST_GW01_ECHEC " + fails; LOG.append(res).append('\n'); System.out.println(res);
        new File("/home/eric/git/deepnet/experiments/benchmarks/cog-20261202/v20/gw01").mkdirs(); try (PrintWriter w = new PrintWriter("/home/eric/git/deepnet/experiments/benchmarks/cog-20261202/v20/gw01/selftest-gw01.txt")) { w.print(LOG); } }
}
