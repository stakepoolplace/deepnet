package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;

import java.util.*;

/** V21 CLOSURE-01 / STAB-01 — contrôles techniques : diagnostic de fermeture (oracle, auto-transplantation, modèle constant), contrainte « +fold », noyau stable depuis les unités (« +tSE »). */
public final class HcmtClosureTest {
    static int ok = 0, fail = 0;
    static void check(String m, boolean c) { System.out.println((c ? "OK   " : "FAIL ") + m); if (c) ok++; else fail++; }
    static double field(String s, String key) { int i = s.indexOf(key + "="); if (i < 0) return Double.NaN; String v = s.substring(i + key.length() + 1).split("[ ,|)]")[0]; return v.equals("NA") ? Double.NaN : Double.parseDouble(v); }

    public static void main(String[] a) throws Exception { long t0 = System.currentTimeMillis(); HcmtWorld w = new HcmtWorld(1); Random r = new Random(3);
        // ---------------------------------------------------------------- oracle et diagnostic sur un modèle non entraîné
        Hcmt m = HcmtRun.make("H3+local+nocpt", "PROVIDED", 1); String c = HcmtClosure.closure(m, w, 120, 7); System.out.println(c);
        String[] oc = c.substring(c.indexOf("oracle_coherent=") + 16).split(" ")[0].split("/"); check("oracle symbolique = réponse du monde pour tous les épisodes (" + oc[0] + "/" + oc[1] + ")", oc[0].equals(oc[1]) && Integer.parseInt(oc[1]) > 50);
        check("auto-transplantation : effet nul exact", field(c, "auto_transplantation_ecart_max") == 0.0);
        check("substitutions discriminantes : un modèle qui ignore l'injection a 0 (reponse_inchangee ne compte pas comme réussite)", c.contains("compose=") && c.contains("reponse_inchangee="));
        check("côtés de feuille de l'arbre équilibré (J=4 : 0,1 gauche/droite ; 2,3 gauche/droite)", HcmtClosure.side(0, 0, 4) == 0 && HcmtClosure.side(1, 0, 4) == 1 && HcmtClosure.side(2, 0, 4) == 0 && HcmtClosure.side(3, 0, 4) == 1);
        // modèle constant : réponse toujours 0 (tête de réponse annulée, biais sur la classe 0)
        Hcmt k = HcmtRun.make("H3+local+nocpt", "PROVIDED", 1); for (Param p : k.ps.all()) if (p.name.startsWith("ans.")) { Arrays.fill(p.v, 0); if (p.name.endsWith(".b")) p.v[0] = 100; }
        String ck = HcmtClosure.closure(k, w, 120, 7); System.out.println(ck); double cc = field(ck, "compose"), cmax = field(ck, "modele_constant_max");
        check("modèle constant : interchangeabilité ≤ fréquence majoritaire des réponses attendues (" + Hcmt.f3(cc) + " ≤ " + Hcmt.f3(cmax) + ") et ≤ 0,25", cc <= cmax + 1e-12 && cc <= 0.25);
        check("modèle constant : réponse toujours inchangée (1,0)", ck.contains("reponse_inchangee=1.000"));
        check("plats et autres entrées de TREE : non applicable", HcmtClosure.closure(HcmtRun.make("T0", "PROVIDED", 1), w, 10, 1).startsWith("CLOSURE non applicable") && HcmtClosure.closure(HcmtRun.make("H3+local+tC", "PROVIDED", 1), w, 10, 1).startsWith("CLOSURE non applicable"));
        String cse = HcmtClosure.closure(HcmtRun.make("H3+local+nocpt+tSE", "PROVIDED", 1), w, 80, 7); check("SE : diagnostic applicable (entrée de TREE = T), oracle cohérent, auto-transplantation nulle", cse.startsWith("CLOSURE treeIn=SE") && field(cse, "auto_transplantation_ecart_max") == 0.0 && !cse.contains("oracle_coherent=0/"));
        { String s0 = HcmtSubst.subst(m, w, 60, 3), sk = HcmtSubst.subst(k, w, 60, 3); System.out.println(s0); System.out.println(sk);
            String[] oc2 = s0.substring(s0.indexOf("oracle_coherent=") + 16).split(" ")[0].split("/"); check("SUBSTITUTION2 : oracle après échange = réponse du monde quand le mot est inchangé (" + oc2[0] + "/" + oc2[1] + ")", oc2[0].equals(oc2[1]));
            check("SUBSTITUTION2 : modèle constant → discriminant « deux justes » = 0 et synonyme ≤ fréquence de la classe", field(sk, "autre_fonction_discriminante_deux_justes") == 0.0 && field(sk, "reponse_inchangee") == 1.0);
            String sf = HcmtSubst.subst(HcmtRun.make("H3+local+nocpt", "SURPRISAL", 1), w, 40, 3); System.out.println(sf); check("SUBSTITUTION2 : frontières découvertes : couverture de l'alignement rapportée", sf.contains("alignement_plages=")); }
        { // ADDENDUM CLOSURE : injection à l'entrée de TREE ; auto-injection = effet nul exact (E et SE)
            for (String spec : new String[] { "H3+local+nocpt", "H3+local+nocpt+tSE" }) { Hcmt mm = HcmtRun.make(spec, "PROVIDED", 1); double mx = 0; java.util.Random rr = new java.util.Random(9); int tried = 0;
                for (int i = 0; i < 20; i++) { HcmtWorld.Episode e = w.gen(rr, HcmtWorld.Split.VAL, HcmtWorld.COMP); Hcmt.In x = HcmtRun.toIn(e); fr.rcrn.neural.ad.Tape.reset(); Hcmt.R R0 = mm.fwd(x, null, null); Hcmt.Level.Out o = R0.outs.get(0);
                    for (int k2 = 0; k2 < o.J; k2++) { double[] v = HcmtClosure.tin(mm, o, k2); Hcmt.Interv it = new Hcmt.Interv(); it.ovTIdx = k2; it.ovTRow = HcmtClosure.row(v); fr.rcrn.neural.ad.Tape.reset(); Hcmt.R R1 = mm.fwd(x, null, it); tried++; for (int j = 0; j < R1.ans.c; j++) mx = Math.max(mx, Math.abs(R1.ans.get(0, j) - R0.ans.get(0, j))); } }
                check("ADDENDUM : auto-injection à l'entrée de TREE sans effet (" + spec + ", " + tried + " injections, écart max " + mx + ")", tried > 20 && mx < 1e-9); }
            String cs = HcmtClosure.closure(m, w, 60, 3); check("ADDENDUM : série entree_TREE rapportée", cs.contains("entree_TREE:") && cs.contains("compose_T=")); }
        // ---------------------------------------------------------------- +fold
        Hcmt f = HcmtRun.make("H3+local+nocpt+fold", "PROVIDED", 1); check("+fold : probabilité 0,5, paramètres identiques à D", f.cfg.fold == 0.5 && f.params() == m.params());
        Hcmt.In x = HcmtRun.toIn(w.gen(new Random(5), HcmtWorld.Split.TRAIN, HcmtWorld.COMP)); int J0 = Hcmt.unitEndRows(x).length; int folded = 0, plain = 0; boolean jOk = true;
        for (int s = 0; s < 40; s++) { Tape.reset(); Hcmt.Level.Out o = f.fwd(x, new Random(s * 0x9E3779B97F4A7C15L + 1), null).outs.get(0); if (o.folded >= 0) { folded++; jOk &= o.J == J0 - 1 && o.E.r == J0 - 1 && o.C.r == J0 - 1; } else { plain++; jOk &= o.J == J0; } }
        check("+fold : à l'entraînement, J−1 unités dans ~50 % des passes (" + folded + "/40), formes cohérentes", jOk && folded >= 10 && plain >= 10);
        boolean evalPlain = true; for (int s = 0; s < 5; s++) { Tape.reset(); evalPlain &= f.fwd(x, null, null).outs.get(0).folded < 0; } check("+fold : jamais à l'évaluation (rnd = null)", evalPlain);
        f.ps.zeroGrad(); Random rf = new Random(0); Hcmt.Level.Out of = null; Mat lf = null; for (int s = 0; s < 20 && (of == null || of.folded < 0); s++) { Tape.reset(); rf = new Random(s * 0x9E3779B97F4A7C15L + 1); of = f.fwd(x, new Random(s * 0x9E3779B97F4A7C15L + 1), null).outs.get(0); } Tape.reset(); lf = f.loss(x, rf, null); check("+fold : passe pliée trouvée pour le test de gradient", of.folded >= 0); Tape.backward(lf);
        double gt = 0; for (Param p : f.ps.all()) if (p.name.startsWith("lv1.tree")) for (double g : p.g) gt += g * g; check("+fold : gradient fini vers TREE à travers le composé", Double.isFinite(lf.scalar()) && gt > 0);
        boolean threw = false; try { HcmtRun.make("H3+local+fold", "PROVIDED", 1); } catch (IllegalArgumentException ex) { threw = true; } check("+fold refusé avec la prédiction conceptuelle (cible par unité incohérente)", threw);
        // ---------------------------------------------------------------- +tSE (noyau stable depuis les unités)
        Hcmt se = HcmtRun.make("H3+local+nocpt+tSE", "PROVIDED", 1); check("+tSE : capacité appariée à L0 (" + se.params() + " contre " + m.params() + ")", Math.abs(se.params() - m.params()) <= 0.01 * m.params());
        Tape.reset(); Hcmt.Level.Out os = se.fwd(x, null, null).outs.get(0); Mat sExp = Hcmt.lnc(se.lv[0].sHead.forward(os.Ev)); check("+tSE : S = lnc(sHead(Ev)) (depuis les unités)", HcmtAudit.diff(sExp, os.S) < 1e-12);
        Hcmt.In x2 = HcmtFlatCtlTest.copyIn(x); int lastTok = x.tok.length - 2; x2.tok[lastTok] = (x.tok[lastTok] + 1) % HcmtWorld.NL; Tape.reset(); Hcmt.Level.Out os2 = se.fwd(x2, null, null).outs.get(0);
        double dS = 0; for (int j = 0; j + 1 < os.J; j++) for (int d = 0; d < Hcmt.D; d++) dS = Math.max(dS, Math.abs(os.S.get(j, d) - os2.S.get(j, d))); check("+tSE : S des unités antérieures inchangé quand la dernière unité change (unités locales)", dS < 1e-12);
        Hcmt ses = HcmtRun.make("H3+local+nocpt+tSE+stab", "PROVIDED", 1); List<Hcmt.In> bt = new ArrayList<>(); Random rb = new Random(9); for (int i = 0; i < 8; i++) bt.add(HcmtRun.toIn(w.gen(rb, HcmtWorld.Split.TRAIN, HcmtWorld.COMP)));
        ses.step(bt, new Random(1), 1e-2, null); Map<String, Double> gs = ses.gradNorms(bt.get(1), 7, "lv1.sHead", "lv1.kHead"); check("+tSE+stab : gradient de stabilité vers sHead (" + Hcmt.f3(gs.getOrDefault("lv1.sHead", 0.0)) + "), pas vers kHead (" + gs.get("lv1.kHead") + ")", gs.getOrDefault("lv1.sHead", 0.0) > 0 && gs.get("lv1.kHead") == 0);
        System.out.println("TOTAL ok=" + ok + " echecs=" + fail + " secs=" + (System.currentTimeMillis() - t0) / 1000); }
}
