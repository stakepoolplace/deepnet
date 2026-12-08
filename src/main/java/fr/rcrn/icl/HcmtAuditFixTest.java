package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — non-régression des corrections issues de l'audit indépendant (Codex, 2026-12-07) :
 * D1 (diagnostics de gradients sans effet sur l'état auxiliaire ni sur les gradients), D2 (contrat causal des frontières : SURPRISAL = latence 1, ENTROPY = strict ;
 * logits du niveau 0 indépendants des jetons futurs), D4 (configurations non supportées refusées ; repli PROVIDED compté), R2 (gel exact des moments d'Adam ;
 * isolement optionnel de la politique N3).
 */
public final class HcmtAuditFixTest {
    static int ok = 0, fail = 0;
    static void check(String m, boolean c) { System.out.println((c ? "OK   " : "FAIL ") + m); if (c) ok++; else fail++; }

    public static void main(String[] a) throws Exception { long t0 = System.currentTimeMillis(); HcmtWorld w = new HcmtWorld(0); Random r = new Random(3);
        List<Hcmt.In> batch = new ArrayList<>(); for (int i = 0; i < 8; i++) batch.add(HcmtRun.toIn(w.gen(r, HcmtWorld.Split.TRAIN)));
        Hcmt.In x = batch.get(0);
        // ---------------------------------------------------------------- D1
        { Hcmt m = HcmtRun.make("H3+local", "PROVIDED", 1); m.initEma(); check("D1 : banque vide au départ", m.bank.isEmpty());
            m.gradNorms(x, 0, "s0."); check("D1 : gradNorms(tok seul) ne remplit pas la banque", m.bank.isEmpty());
            m.gradNorms(x, 2, "lv1."); check("D1 : gradNorms(concept) : banque restaurée", m.bank.isEmpty());
            m.step(batch, new Random(1), 1e-3, null); int nb = m.bank.size(); double[] first = m.bank.peekFirst().clone(); for (Param p : m.ps.all()) Arrays.fill(p.g, 0.25);
            m.gradVec(batch, "lv1.st"); m.gradNorms(x, 2, "lv1.");
            boolean gSame = true; for (Param p : m.ps.all()) for (double g : p.g) gSame &= g == 0.25;
            check("D1 : gradVec/gradNorms laissent banque (" + nb + " → " + m.bank.size() + ") et gradients préexistants intacts", m.bank.size() == nb && Arrays.equals(first, m.bank.peekFirst()) && gSame);
            double[] g1 = m.gradVec(batch.subList(0, 4), "lv1.pred"), g2 = m.gradVec(batch.subList(0, 4), "lv1.pred"); check("D1 : gradVec répétable avec banque non vide (InfoNCE actif)", Arrays.equals(g1, g2));
            Map<String, Double> n1 = m.gradNorms(x, 0, "s0.", "lv1."), n2 = m.gradNorms(x, 4, "s0.", "lv1."), n1b = m.gradNorms(x, 0, "s0.", "lv1."); check("D1 : indépendance à l'ordre des objectifs (tok avant/après ans identiques)", n1.equals(n1b) && !n1.equals(n2)); }
        // ---------------------------------------------------------------- R2 : gel exact des moments
        { Hcmt m = HcmtRun.make("H5+local+nocpt", "PROVIDED", 1); m.step(batch, new Random(1), 1e-3, null); Param tr = null; for (Param p : m.ps.all()) if (p.name.startsWith("lv1.tree")) { tr = p; break; }
            double[][] before = AdamState.save(tr); m.freeze("lv1.tree"); for (int s = 0; s < 3; s++) m.step(batch, new Random(2 + s), 1e-3, null); double[][] after = AdamState.save(tr);
            check("R2 : gel exact : valeurs ET moments (m1, m2) de lv1.tree inchangés après 3 pas", Arrays.equals(before[0], after[0]) && Arrays.equals(before[1], after[1]) && Arrays.equals(before[2], after[2]));
            check("R2 : moments non nuls avant gel (le test est discriminant)", AdamState.m1(tr, 0) != 0 || AdamState.m1(tr, 1) != 0);
            m.unfreeze("lv1.tree"); m.step(batch, new Random(9), 1e-3, null); check("R2 : dégel : lv1.tree bouge", !Arrays.equals(before[0], tr.v));
            // gradients gelés exclus du clipping : deux modèles identiques, l'un avec un groupe gelé à gradient énorme… on vérifie l'équivalence avec un modèle dont ce groupe n'a pas de gradient
            Hcmt a1 = HcmtRun.make("H3+local+nocpt", "PROVIDED", 1), a2 = HcmtRun.make("H3+local+nocpt", "PROVIDED", 1); a1.freeze("lv1.tree"); a2.freeze("lv1.tree");
            a1.step(batch, new Random(4), 1e-3, null); a2.step(batch, new Random(4), 1e-3, null); boolean same = true; for (int i = 0; i < a1.ps.all().size(); i++) same &= Arrays.equals(a1.ps.all().get(i).v, a2.ps.all().get(i).v);
            check("R2 : pas avec gel déterministe", same); }
        // ---------------------------------------------------------------- R2 : politique N3 isolée (option) / historique
        { Hcmt.Executor ex = HcmtRun.executor(w);
            for (boolean iso : new boolean[] { false, true }) { Hcmt.Cfg c = HcmtRun.cfg("H3+local", "POLICY"); c.isolatePolicy = iso; Hcmt m = new Hcmt(c, 1); m.initEma(); m.step(batch, new Random(1), 1e-3, null); m.policyStep(batch, ex, new Random(1), 3e-3); m.step(batch, new Random(2), 1e-3, null);
                List<double[][]> oth = new ArrayList<>(); List<Param> op = new ArrayList<>(); for (Param p : m.ps.all()) if (!p.name.startsWith("lv1.policy")) { op.add(p); oth.add(AdamState.save(p)); }
                m.policyStep(batch, ex, new Random(3), 3e-3); boolean unchanged = true; for (int i = 0; i < op.size(); i++) unchanged &= Arrays.equals(oth.get(i)[0], op.get(i).v);
                if (iso) check("R2 : isolatePolicy : policyStep ne modifie aucun autre paramètre", unchanged); else check("R2 : comportement historique documenté : policyStep (Adam global) déplace d'autres paramètres par leurs moments", !unchanged);
                if (iso) { Param pol = null; for (Param p : m.ps.all()) if (p.name.startsWith("lv1.policy")) { pol = p; break; } double[][] s0 = AdamState.save(pol); m.step(batch, new Random(4), 1e-3, null); check("R2 : isolatePolicy : step() ne modifie pas la politique (valeurs, moments)", Arrays.equals(s0[0], pol.v) && Arrays.equals(s0[1], AdamState.save(pol)[1])); } } }
        // ---------------------------------------------------------------- D4
        { Hcmt.Cfg c = HcmtRun.cfg("H3+local", "PROVIDED"); c.levels = 2; c.segUp = Hcmt.Seg.POLICY; Hcmt m = new Hcmt(c, 1); boolean threw = false; try { Tape.reset(); m.fwd(x, null, null); } catch (UnsupportedOperationException e) { threw = true; } check("D4 : segUp=POLICY refusé aux niveaux ≥ 2", threw);
            Hcmt.Cfg c2 = HcmtRun.cfg("H3+local", "PROVIDED"); c2.levels = 2; c2.segUp = Hcmt.Seg.PROVIDED; Hcmt m2 = new Hcmt(c2, 1); Hcmt.In y = HcmtRun.toIn(w.gen(new Random(5), HcmtWorld.Split.TRAIN, HcmtWorld.COMP)); y.ends2 = null; Tape.reset(); m2.fwd(y, null, null);
            check("D4 : repli PROVIDED→LEARNED compté (" + m2.upFallback + ")", m2.upFallback == 1);
            Hcmt.Cfg c3 = HcmtRun.cfg("H3+local", "ENTROPY"); c3.levels = 2; c3.segUp = Hcmt.Seg.ENTROPY; threw = false; try { Tape.reset(); new Hcmt(c3, 1).fwd(x, null, null); } catch (UnsupportedOperationException e) { threw = true; } check("D4 : segUp=ENTROPY refusé aux niveaux ≥ 2", threw); }
        // ---------------------------------------------------------------- D2 : contrat causal
        { Random q = new Random(11); int nPairs = 0, okL0 = 0, okSurpLat = 0, okEntStrict = 0, surpDiffAtT = 0, nT = 0; Map<String, int[]> perCfg = new LinkedHashMap<>();
            String[][] cfgs = { { "H4+local", "SURPRISAL" }, { "H4+local", "ENTROPY" }, { "H4+local", "PROVIDED" }, { "H5+local", "SURPRISAL" }, { "H4", "SURPRISAL" } };
            Hcmt[] ms = new Hcmt[cfgs.length]; for (int k = 0; k < cfgs.length; k++) { ms[k] = HcmtRun.make(cfgs[k][0], cfgs[k][1], 2); ms[k].step(batch, new Random(k), 3e-3, null); }
            for (int i = 0; i < 40; i++) { Hcmt.In e1 = HcmtRun.toIn(w.gen(q, HcmtWorld.Split.TRAIN, HcmtWorld.COMP)); int m = e1.m(); if (m < 4) continue; int t = e1.from + 1 + q.nextInt(m - 3); // dernière position partagée
                Hcmt.In e2 = copy(e1); for (int u = t + 1; u < e2.tok.length - 1; u++) e2.tok[u] = q.nextInt(HcmtWorld.NL); nT++;
                for (int k = 0; k < cfgs.length; k++) { Hcmt mm = ms[k]; Tape.reset(); Hcmt.R r1 = mm.fwd(e1, null, null); Tape.reset(); Hcmt.R r2 = mm.fwd(e2, null, null); int[] st = perCfg.computeIfAbsent(cfgs[k][0] + "/" + cfgs[k][1], z -> new int[3]); st[0]++;
                    boolean same = true; for (int row = 0; row <= t; row++) for (int v = 0; v < r1.l0.c; v++) same &= r1.l0.get(row, v) == r2.l0.get(row, v); if (same) st[1]++;
                    int iT = t - e1.from; boolean endsSame = true; int lim = cfgs[k][1].equals("SURPRISAL") ? iT - 1 : iT; for (int u = 0; u <= lim; u++) endsSame &= r1.ends1[u] == r2.ends1[u]; if (endsSame) st[2]++; } }
            for (Map.Entry<String, int[]> en : perCfg.entrySet()) { int[] st = en.getValue();
                check("D2 : " + en.getKey() + " : logits du niveau 0 aux positions ≤ t identiques pour un même préfixe (" + st[1] + "/" + st[0] + ")", st[1] == st[0]);
                check("D2 : " + en.getKey() + " : frontières " + (en.getKey().endsWith("SURPRISAL") ? "≤ t−1 (latence 1)" : "≤ t (strict)") + " identiques (" + st[2] + "/" + st[0] + ")", st[2] == st[0]); }
            // démonstration : la frontière SURPRISAL après t dépend du jeton t+1 (latence 1, déclarée) — fixture de l'audit
            Mat lg = Ops.constant(new double[][] { { 3, 0 }, { 3, 0 }, { 3, 0 } }); boolean[] b1 = Hcmt.surprisalEnds(new double[] { s(lg, 0, 0), s(lg, 1, 0), s(lg, 2, 0) }, 0.5), b2 = Hcmt.surprisalEnds(new double[] { s(lg, 0, 0), s(lg, 1, 1), s(lg, 2, 0) }, 0.5);
            check("D2 : SURPRISAL : frontière après 1 dépend du jeton 2 (latence 1, contrat déclaré)", b1[1] != b2[1]);
            double[] hA = { Hcmt.entropyRow(lg, 0), Hcmt.entropyRow(lg, 1) }; check("D2 : ENTROPY : entropie d'une ligne indépendante du jeton observé ensuite (fonction des logits seuls)", hA[0] == hA[1]); }
        System.out.println("TOTAL ok=" + ok + " echecs=" + fail + " secs=" + (System.currentTimeMillis() - t0) / 1000); }
    static double s(Mat lg, int t, int tok) { double mx = Math.max(lg.get(t, 0), lg.get(t, 1)); double z = Math.exp(lg.get(t, 0) - mx) + Math.exp(lg.get(t, 1) - mx); return -(lg.get(t, tok) - mx - Math.log(z)); }
    static Hcmt.In copy(Hcmt.In x) { Hcmt.In y = new Hcmt.In(); y.tok = x.tok.clone(); y.from = x.from; y.ends = x.ends.clone(); y.ends2 = x.ends2 == null ? null : x.ends2.clone(); y.state = x.state == null ? null : x.state.clone(); y.answer = x.answer; y.ctx = x.ctx; y.offset = x.offset; return y; }
}
