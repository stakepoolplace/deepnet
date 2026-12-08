package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;

import java.util.*;

/** Contrôles techniques des outils de la directive du 2026-12-07 soir : gel exact, sauvegarde/chargement, gradients par type, options L1–L3 (entrée de TREE), diagnostics HcmtDiag2. */
public final class HcmtJointTest {
    static int ok = 0, fail = 0;
    static void check(String m, boolean c) { System.out.println((c ? "OK   " : "FAIL ") + m); if (c) ok++; else fail++; }
    static double maxDiff(Hcmt a, Hcmt b, String prefix) { double d = 0; List<Param> x = a.ps.all(), y = b.ps.all(); for (int i = 0; i < x.size(); i++) if (x.get(i).name.startsWith(prefix)) for (int k = 0; k < x.get(i).v.length; k++) d = Math.max(d, Math.abs(x.get(i).v[k] - y.get(i).v[k])); return d; }

    public static void main(String[] a) throws Exception { long t0 = System.currentTimeMillis(); HcmtWorld w = new HcmtWorld(0); Random r = new Random(3);
        List<Hcmt.In> batch = new ArrayList<>(); for (int i = 0; i < 8; i++) batch.add(HcmtRun.toIn(w.gen(r, HcmtWorld.Split.TRAIN)));
        // 1. gel exact
        Hcmt m = HcmtRun.make("H5+local", "PROVIDED", 1); m.initEma(); Hcmt ref = HcmtRun.make("H5+local", "PROVIDED", 1); Hcmt.copyParams(m, ref);
        m.freeze("lv1.tree", "lv1.assoc"); for (int s = 0; s < 3; s++) m.step(batch, new Random(s), 1e-3, null);
        check("gel exact : lv1.tree et lv1.assoc inchangés après 3 pas (Δ=" + maxDiff(m, ref, "lv1.tree") + ", " + maxDiff(m, ref, "lv1.assoc") + ") ; lv1.st modifié (Δ=" + Hcmt.f3(maxDiff(m, ref, "lv1.st")) + ")", maxDiff(m, ref, "lv1.tree") == 0 && maxDiff(m, ref, "lv1.assoc") == 0 && maxDiff(m, ref, "lv1.st") > 0);
        m.unfreeze("lv1.tree"); m.step(batch, new Random(9), 1e-3, null); check("dégel : lv1.tree modifié, lv1.assoc toujours gelé", maxDiff(m, ref, "lv1.tree") > 0 && maxDiff(m, ref, "lv1.assoc") == 0);
        // 2. sauvegarde / chargement
        String f = System.getProperty("java.io.tmpdir") + "/hcmt-joint-test.bin"; m.saveParams(f); Hcmt n = HcmtRun.make("H5+local", "PROVIDED", 7); n.initEma(); long nv = n.loadParams(f);
        boolean same = true; Random q = new Random(5); for (int i = 0; i < 20; i++) { Hcmt.In x = HcmtRun.toIn(w.gen(q, HcmtWorld.Split.VAL)); Tape.reset(); Mat r1 = m.fwd(x, null, null).ans; Tape.reset(); Mat r2 = n.fwd(x, null, null).ans; for (int k = 0; k < r1.v.length; k++) if (r1.v[k] != r2.v[k]) same = false; }
        check("sauvegarde/chargement complet : sorties identiques au bit près (" + nv + " valeurs = " + m.params() + ")", same && nv == m.params());
        Hcmt p = HcmtRun.make("H5+local", "PROVIDED", 11); long pv = p.loadParams(f, "lv1.tree"); check("chargement par préfixe : seul lv1.tree copié (" + pv + " valeurs)", maxDiff(p, m, "lv1.tree") == 0 && maxDiff(p, m, "lv1.st") > 0);
        boolean threw = false; try { HcmtRun.make("H0", "PROVIDED", 1).loadParams(f, "s0."); } catch (IllegalStateException ex) { threw = true; } check("chargement incompatible (tailles différentes) refusé", threw);
        // 3. gradients par type
        Hcmt g = HcmtRun.make("H5+local+nocpt", "PROVIDED", 1); List<Hcmt.In> comp = new ArrayList<>(), asc = new ArrayList<>(); Random rr = new Random(4); for (int i = 0; i < 8; i++) { comp.add(HcmtRun.toIn(w.gen(rr, HcmtWorld.Split.TRAIN, HcmtWorld.COMP))); asc.add(HcmtRun.toIn(w.gen(rr, HcmtWorld.Split.TRAIN, HcmtWorld.ASSOC))); }
        double[] g1 = g.gradVec(comp, "lv1.st"), g2 = g.gradVec(comp, "lv1.st"), g3 = g.gradVec(asc, "lv1.st"); check("gradient par type : non nul, reproductible (sans banque InfoNCE), différent entre types (cos COMP/ASSOC=" + Hcmt.f3(HcmtRun.cos(g1, g3)) + ")", HcmtDiag2.norm(g1) > 0 && Arrays.equals(g1, g2) && HcmtRun.cos(g1, g3) < 0.999);
        String ga = HcmtDiag2.gradAudit(g, w, new Random(1), 4, new String[] { "", "lv1.tree" }); check("audit des gradients : une ligne par groupe avec normes, cosinus et référence intra-type", ga.contains("tous normes") && ga.contains("lv1.tree normes") && ga.contains("ref_meme_type"));
        // 4. entrée de TREE (L0–L3)
        int p0 = HcmtRun.make("H3+local", "PROVIDED", 1).params(); for (String o : new String[] { "tC", "tEC", "tSK" }) { int pp = HcmtRun.make("H3+local+" + o, "PROVIDED", 1).params(); check(o + " : capacité appariée à L0 (" + pp + " contre " + p0 + ")", Math.abs(pp - p0) <= 0.02 * p0); }
        HcmtWorld.Episode ep = w.gen(new Random(8), HcmtWorld.Split.TRAIN, HcmtWorld.COMP); Hcmt.In x = HcmtRun.toIn(ep);
        Hcmt mE = HcmtRun.make("H3+local", "PROVIDED", 1); Tape.reset(); Hcmt.R rE = mE.fwd(x, null, null); check("L0 : chemin d'origine (aucun vecteur T stocké, entrée de TREE = lnc(E))", rE.outs.get(0).T == null);
        Hcmt mC = HcmtRun.make("H3+local+tC", "PROVIDED", 1); Tape.reset(); Hcmt.R rC = mC.fwd(x, null, null); Mat lc = Hcmt.lnc(rC.outs.get(0).C); check("L1 : entrée de TREE = lnc(C)", HcmtAudit.diff(lc, rC.outs.get(0).T) < 1e-12);
        Hcmt mS = HcmtRun.make("H3+local+tSK", "PROVIDED", 1); mS.initEma(); mS.loss(x, new Random(1), null); mS.step(batch, new Random(2), 1e-2, null); /* S change → écart à la mémoire non nul */ Map<String, Double> gs = mS.gradNorms(x, 7, "lv1.sHead", "lv1.kHead", "lv1.st");
        check("L3 : objectif de stabilité actif à la 2e occurrence des mêmes formes ; gradient vers le noyau S (" + Hcmt.f3(gs.get("lv1.sHead")) + ") et l'attention conceptuelle, pas vers K (" + gs.get("lv1.kHead") + ")", gs.get("lv1.sHead") > 0 && gs.get("lv1.st") > 0 && gs.get("lv1.kHead") == 0);
        // 5. diagnostics
        String rd = HcmtDiag2.repDiag(mE, w, 30, 1); check("repDiag L0 à l'initialisation : même mot identique dans tous les contextes (unités locales), contamination nulle", rd.contains("cos_meme_mot=1.000") && rd.contains("contamination_voisin=0.000"));
        String rdc = HcmtDiag2.repDiag(mC, w, 30, 1); check("repDiag L1 : contamination > 0 (contextualisation détectée)", !rdc.contains("contamination_voisin=0.000"));
        Hcmt mN = HcmtRun.make("H5+local", "SURPRISAL", 1); String pd = HcmtDiag2.p6Diag(mN, w, 60, 1); Hcmt mP = HcmtRun.make("H5+local", "PROVIDED", 1); String pp = HcmtDiag2.p6Diag(mP, w, 60, 1);
        check("p6Diag : frontières fournies → précision = rappel = 1 et paires clé–valeur toutes propres ; surprise → précision ou rappel < 1", pp.contains("precision=1.000 rappel=1.000") && pp.contains("propres=1.000") && !pd.contains("precision=1.000 rappel=1.000"));
        System.out.println(pd); System.out.println("TOTAL ok=" + ok + " echecs=" + fail + " secs=" + (System.currentTimeMillis() - t0) / 1000); }
}
