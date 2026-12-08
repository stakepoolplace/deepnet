package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 FLATCTL — contrôles techniques des deux nouveaux bras (directive « fermeture fonctionnelle » §2) :
 * B = T0M (plat + TREE sur moyennes de segment projetées) ; C = hiérarchie dont l'attention conceptuelle est restreinte à l'unité elle-même (+selfc).
 * Contrôles : construction/causalité, isolement par unité, appariement des paramètres, gradients (différences finies), options par défaut inactives.
 */
public final class HcmtFlatCtlTest {
    static int ok = 0, ko = 0;
    static void check(String n, boolean c) { if (c) ok++; else ko++; System.out.println((c ? "OK   " : "ECHEC ") + n); }
    static double maxAbs(Mat a, Mat b, int rows) { double m = 0; for (int i = 0; i < rows; i++) for (int d = 0; d < a.c; d++) m = Math.max(m, Math.abs(a.get(i, d) - b.get(i, d))); return m; }

    public static void main(String[] a) throws Exception { long t0 = System.currentTimeMillis();
        HcmtWorld w = new HcmtWorld(1); Random r = new Random(3);
        // ---------------------------------------------------------------- configuration
        Hcmt.Cfg cB = HcmtRun.cfg("T0M", "PROVIDED"), cA = HcmtRun.cfg("T0", "PROVIDED"), cC = HcmtRun.cfg("H3+local+nocpt+selfc", "PROVIDED"), cD = HcmtRun.cfg("H3+local+nocpt", "PROVIDED");
        check("T0M : plat, frontières, TREE, flatPool", cB.flat && cB.flatBnd && cB.treeAns && cB.flatPool && cB.wConcept == 0);
        check("T0 : flatPool inactif (défaut)", !cA.flatPool && !cA.selfConcept);
        check("selfc : selfConcept, sans prédiction conceptuelle, unités locales", cC.selfConcept && cC.wConcept == 0 && cC.localUnits && cC.treeAns && !cC.assoc);
        check("D : selfConcept inactif (défaut)", !cD.selfConcept);
        check("copy() conserve flatPool/selfConcept", cB.copy().flatPool && cC.copy().selfConcept);
        // ---------------------------------------------------------------- paramètres
        Hcmt mA = HcmtRun.make("T0", "PROVIDED", 1), mB = HcmtRun.make("T0M", "PROVIDED", 1), mC = HcmtRun.make("H3+local+nocpt+selfc", "PROVIDED", 1), mD = HcmtRun.make("H3+local+nocpt", "PROVIDED", 1);
        System.out.println("params A=" + mA.params() + " B=" + mB.params() + " C=" + mC.params() + " D=" + mD.params() + " dff A=" + mA.cfg.dff + " B=" + mB.cfg.dff);
        check("C et D : paramètres identiques", mC.params() == mD.params());
        check("B apparié à D à 1 % près", Math.abs(mB.params() - mD.params()) <= 0.01 * mD.params());
        check("B possède projF/lnzF, A non", mB.projF != null && mB.lnzF != null && mA.projF == null);
        check("C et D : mêmes valeurs initiales (même graine)", sameInit(mC, mD));
        // ---------------------------------------------------------------- B : unités du plat
        Hcmt.In x = HcmtRun.toIn(w.gen(r, HcmtWorld.Split.TRAIN, HcmtWorld.COMP)); int J = Hcmt.unitEndRows(x).length;
        Tape.reset(); Mat U = mB.s0.fwd(Ops.add(mB.tok.lookup(x.tok), mB.bndEmb.lookup(Hcmt.bndIdx(x))), x.offset); Mat Ef = mB.flatUnits(U, x);
        check("B : une ligne par unité fournie (J=" + J + ")", Ef.r == J);
        // moyenne exacte : recalcul à la main de la 1re unité
        int e0 = Hcmt.unitEndRows(x)[0]; double[] mu = new double[Hcmt.D]; for (int t = x.from; t <= e0; t++) for (int d = 0; d < Hcmt.D; d++) mu[d] += U.get(t, d) / (e0 - x.from + 1);
        Mat Z0 = Ops.constant(new double[][] { mu }); Mat E0 = mB.lnzF.forward(mB.projF.forward(Z0)); check("B : unité 0 = lnzF(projF(moyenne))", maxAbs(E0, Ef, 1) < 1e-12);
        // causalité : modifier un jeton de la dernière unité ne change pas les unités antérieures
        Hcmt.In y = copyIn(x); int lastTok = x.tok.length - 2; y.tok[lastTok] = (x.tok[lastTok] + 1) % HcmtWorld.NL;
        Tape.reset(); Mat Uy = mB.s0.fwd(Ops.add(mB.tok.lookup(y.tok), mB.bndEmb.lookup(Hcmt.bndIdx(y))), y.offset); Mat Efy = mB.flatUnits(Uy, y);
        check("B : causalité (unités < J−1 inchangées)", maxAbs(Ef, Efy, J - 1) < 1e-12);
        check("B : la dernière unité change", Math.abs(Ef.get(J - 1, 0) - Efy.get(J - 1, 0)) + Math.abs(Ef.get(J - 1, 1) - Efy.get(J - 1, 1)) > 1e-9);
        // intervention sans TREE : la réponse ne dépend plus des unités
        Hcmt.Interv nt = new Hcmt.Interv(); nt.noTree = true; Tape.reset(); Mat a1 = mB.fwd(x, null, nt).ans; Tape.reset(); Mat a2 = mB.fwd(x, null, null).ans; check("B : sans_TREE modifie la réponse", maxAbs(a1, a2, 1) > 1e-9);
        // ---------------------------------------------------------------- C : attention conceptuelle restreinte à soi
        Hcmt.In z = HcmtRun.toIn(w.gen(r, HcmtWorld.Split.TRAIN, HcmtWorld.COMP)); Hcmt.In z2 = copyIn(z); z2.tok[z.from] = (z.tok[z.from] + 1) % HcmtWorld.NL; // premier jeton de la 1re unité
        Tape.reset(); Hcmt.Level.Out oc = mC.fwd(z, null, null).outs.get(0); Tape.reset(); Hcmt.Level.Out oc2 = mC.fwd(z2, null, null).outs.get(0);
        Tape.reset(); Hcmt.Level.Out od = mD.fwd(z, null, null).outs.get(0); Tape.reset(); Hcmt.Level.Out od2 = mD.fwd(z2, null, null).outs.get(0);
        boolean eSame = true; for (int j = 1; j < oc.J; j++) for (int d = 0; d < Hcmt.D; d++) eSame &= Math.abs(oc.E.get(j, d) - oc2.E.get(j, d)) < 1e-12;
        check("C : unités locales (E_j, j ≥ 1, inchangés)", eSame);
        double dC = 0, dD = 0; for (int j = 1; j < oc.J; j++) for (int d = 0; d < Hcmt.D; d++) { dC = Math.max(dC, Math.abs(oc.C.get(j, d) - oc2.C.get(j, d))); dD = Math.max(dD, Math.abs(od.C.get(j, d) - od2.C.get(j, d))); }
        check("C : C_j (j ≥ 1) indépendant de l'unité 0 (max " + dC + ")", dC < 1e-12);
        check("D : C_j dépend de l'unité 0 (témoin, max " + Hcmt.f3(dD) + ")", dD > 1e-6);
        check("C : C_0 change avec l'unité 0", maxAbs(oc.C, oc2.C, 1) > 1e-9);
        check("selfMask : diagonale seule", Hcmt.selfMask(3)[1][1] == 0 && Hcmt.selfMask(3)[1][0] < -1e8 && Hcmt.selfMask(3)[1][2] < -1e8);
        // ---------------------------------------------------------------- gradients : différences finies (perte totale) sur projF (B) et lv1.st (C)
        check("B : gradient projF par différences finies", fdCheck(mB, x, "projF.W"));
        check("B : gradient s0 par différences finies", fdCheck(mB, x, "s0.b0.at"));
        check("C : gradient lv1.st (MLP) par différences finies", fdCheck(mC, z, "lv1.st.b0.ff"));
        check("C : Q/K conceptuels sans gradient (softmax sur une seule clé ; inactifs par construction, déclaré)", zeroGrad(mC, z, "lv1.st.b0.at.wq") && zeroGrad(mC, z, "lv1.st.b0.at.wk"));
        check("D : Q conceptuel avec gradient (témoin)", !zeroGrad(mD, z, "lv1.st.b0.at.wq"));
        check("C : gradient lv1.tree par différences finies", fdCheck(mC, z, "lv1.tree"));
        // ---------------------------------------------------------------- un pas d'entraînement : fini, déterministe
        Hcmt b1 = HcmtRun.make("T0M", "PROVIDED", 1), b2 = HcmtRun.make("T0M", "PROVIDED", 1); List<Hcmt.In> bt = new ArrayList<>(); Random rb = new Random(9); for (int i = 0; i < 4; i++) bt.add(HcmtRun.toIn(w.gen(rb, HcmtWorld.Split.TRAIN, HcmtWorld.COMP)));
        b1.step(bt, new Random(5), 1e-3, null); b2.step(bt, new Random(5), 1e-3, null); check("B : pas d'Adam déterministe et fini", sameInit(b1, b2) && finite(b1));
        Hcmt c1 = HcmtRun.make("H3+local+nocpt+selfc", "PROVIDED", 1); c1.step(bt, new Random(5), 1e-3, null); check("C : pas d'Adam fini", finite(c1));
        System.out.println("TOTAL ok=" + ok + " echecs=" + ko + " secs=" + (System.currentTimeMillis() - t0) / 1000); }

    static boolean zeroGrad(Hcmt m, Hcmt.In e, String pref) { m.ps.zeroGrad(); Tape.reset(); Tape.backward(m.loss(e, new Random(1), null)); boolean z = true; int n = 0; for (Param p : m.ps.all()) if (p.name.startsWith(pref)) { n++; for (double g : p.g) if (g != 0) z = false; } m.ps.zeroGrad(); Tape.reset(); return n > 0 && z; }
    static Hcmt.In copyIn(Hcmt.In x) { Hcmt.In y = new Hcmt.In(); y.tok = x.tok.clone(); y.from = x.from; y.ends = x.ends.clone(); y.state = x.state == null ? null : x.state.clone(); y.answer = x.answer; y.ctx = x.ctx; y.offset = x.offset; return y; }
    static boolean sameInit(Hcmt a, Hcmt b) { List<Param> x = a.ps.all(), y = b.ps.all(); if (x.size() != y.size()) return false; for (int i = 0; i < x.size(); i++) if (!Arrays.equals(x.get(i).v, y.get(i).v)) return false; return true; }
    static boolean finite(Hcmt a) { for (Param p : a.ps.all()) for (double v : p.v) if (!Double.isFinite(v)) return false; return true; }
    /** différence finie centrée sur 3 coordonnées du premier tenseur dont le nom commence par pref ; tolérance : |a − n| ≤ 1e-6 + 1e-4·|n| (h = 1e-5, double précision, perte lisse sauf ReLU : coordonnées tirées loin des coudes non garanties → 3/3 exigées, sinon échec signalé). */
    static boolean fdCheck(Hcmt m, Hcmt.In e, String pref) { Param p = null; for (Param q : m.ps.all()) if (q.name.startsWith(pref)) { p = q; break; } if (p == null) { System.out.println("  tenseur absent " + pref); return false; }
        m.ps.zeroGrad(); Tape.reset(); Tape.backward(m.loss(e, new Random(1), null)); double[] g = p.g.clone(); m.ps.zeroGrad(); boolean all = true; Random r = new Random(17);
        for (int k = 0; k < 3; k++) { int i = r.nextInt(p.v.length); double h = 1e-5, v0 = p.v[i]; p.v[i] = v0 + h; Tape.reset(); double lp = m.loss(e, new Random(1), null).scalar(); p.v[i] = v0 - h; Tape.reset(); double lm = m.loss(e, new Random(1), null).scalar(); p.v[i] = v0;
            double num = (lp - lm) / (2 * h); boolean c = Math.abs(num - g[i]) <= 1e-6 + 1e-4 * Math.abs(num); all &= c; System.out.println("  " + p.name + "[" + i + "] analytique=" + g[i] + " numerique=" + num); }
        Tape.reset(); return all; }
}
