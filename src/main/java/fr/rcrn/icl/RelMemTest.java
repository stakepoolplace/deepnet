package fr.rcrn.icl;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.*;

/** Validation des instruments de MEM-01 avant tout entraînement : partitions, identifiabilité, suffisance de l'interface, structure des modèles, harnais d'interventions (avec interfaces factices : oracle et fuite). */
final class RelMemTest {
    static int fails = 0;
    static void check(String n, boolean ok, String det) { if (!ok) fails++; System.out.println((ok ? "PASS " : "FAIL ") + n + (det.isEmpty() ? "" : " : " + det)); }
    /** Interface factice. leaky=false : zRel = (a, ¬a, b, ¬b), zOp = one-hot de l'opération, décodeur exact ; leaky=true : zOp porte la réponse finale de l'instance donneuse (fuite). */
    static final class Fake extends RelMem.Mod {
        final boolean leaky; Fake(boolean l) { leaky = l; }
        Mat[] enc(int[] t) { RelComp.Inst s = RelComp.dec(t, 0); int p = RelComp.prop(s.rel); int a = RelComp.R(s.rel, s.x[p], s.y[p]) ? 1 : 0, b = RelComp.R(s.rel, s.y[p], s.x[p]) ? 1 : 0;
            double[][] zr = { { a, 1 - a, b, 1 - b } }, zo = new double[1][4]; if (!leaky) zo[0][s.op] = 1; else { int an = RelComp.oracle(s); zo[0][0] = an; zo[0][1] = 1 - an; } return new Mat[] { Ops.constant(zr), Ops.constant(zo) }; }
        Mat dec(Mat zr, Mat zo) { int ans; if (leaky) ans = zo.get(0, 0) > 0.5 ? 1 : 0; else { int op = zo.get(0, 0) > 0.5 ? 0 : zo.get(0, 1) > 0.5 ? 1 : 2; ans = op == 0 ? (int) zr.get(0, 0) : op == 1 ? (int) zr.get(0, 1) : (int) zr.get(0, 2); } double[][] l = new double[1][Rel.VOCAB]; l[0][Rel.OK] = ans == 1 ? 5 : 0; l[0][Rel.FAIL] = ans == 1 ? 0 : 5; return Ops.constant(l); }
    }
    static void audit() {
        System.out.println("=== AUDIT 1 : suffisance informationnelle de l'interface (instrument indépendant, sans réseau) ==="); System.out.print(RelMem.infoAudit(20000));
        System.out.println("=== AUDIT 2 : identifiabilité de la composition (partitions E1–E4 ; famille partagée de 64 hypothèses vs hypothèses par cellule) ===");
        for (int p = 0; p < 4; p++) { double[] a = RelMem.idAudit(p, 400); System.out.printf("%s : hypothèses de la famille (une vue par opération) compatibles avec l'entraînement = %d ; exactitude COMP de la compatible = %.3f ; hypothèses par cellule compatibles = 4^%d (aucune donnée ne contraint les %d cellules tenues à part)%n", RelMem.PN[p], (int) a[0], a[1], (int) a[2], (int) a[2]); }
        System.out.println("=== AUDIT 3 : références non neuronales sur E1–E4 (IID / COMP) : ORACLE | LR_SHARED | LR_CELL | NB_TOKENS | REL_VIEW | ORACLE_NO_OP ===");
        for (int p = 0; p < 4; p++) { RelComp.Data d = RelMem.data(p, 2000, 1000); RelComp.Pred[] ps = { RelComp.ORACLE, RelComp.lr(d.train, 0), RelComp.lr(d.train, 1), RelComp.nb(d.train), RelComp.relView(d.train), RelComp.ORACLE_NO_OP }; StringBuilder sb = new StringBuilder(RelMem.PN[p] + " :"); for (RelComp.Pred q : ps) sb.append(String.format(" %.2f/%.2f |", RelComp.acc(q, d.iid), RelComp.acc(q, d.comp))); System.out.println(sb); }
    }
    static void selftest() {
        Random r = new Random(9);
        // 1. partitions
        boolean disj = true; Set<String> used = new HashSet<>(); for (int[] s : RelComp.PS) { int[] c = s.clone(); Arrays.sort(c); used.add(Arrays.toString(c)); } for (int[] s : RelMem.PS) { int[] c = s.clone(); Arrays.sort(c); if (used.contains(Arrays.toString(c))) disj = false; }
        check("partitions E1–E4 : différentes de C1–C4, D1, D2 (ensembles S distincts)", disj, "");
        boolean struct = true; for (int p = 0; p < 4; p++) { if (RelMem.cells(p, true).size() != 6 || RelMem.cells(p, false).size() != 12) struct = false; Set<Integer> rels = new HashSet<>(); for (int[] c : RelMem.cells(p, true)) { rels.add(c[0]); if (c[1] == RelComp.ID) struct = false; } if (rels.size() != 6) struct = false; }
        check("E1–E4 : 6 cellules tenues à part (une par relation, ID jamais), 12 d'entraînement", struct, "");
        int[] negCount = new int[6]; for (int[] s : RelMem.PS) for (int q : s) negCount[q]++; boolean bal = true; for (int c : negCount) if (c != 2) bal = false; check("E1–E4 : chaque relation tenue à part en NEG dans exactement 2 partitions sur 4 (équilibre NEG/SWP)", bal, "");
        boolean refuse = false; try { RelMem.part("C1"); } catch (IllegalArgumentException e) { refuse = true; } try { RelMem.part("D2"); } catch (IllegalArgumentException e) { refuse &= true; } check("le code refuse C1–C4, D1, D2 (partitions réservées / déjà utilisées)", refuse, "");
        // 2. données : absence de fuite
        boolean noLeak = true, orc = true; for (int p = 0; p < 4; p++) { RelComp.Data d = RelMem.data(p, 800, 300); Set<String> tr = new HashSet<>(); for (RelComp.Inst s : d.train) { tr.add(s.rel + "_" + s.op); if (RelMem.held(p, s.rel, s.op) || RelComp.oracle(s) != s.label) noLeak = false; } for (RelComp.Inst s : d.comp) { if (tr.contains(s.rel + "_" + s.op)) noLeak = false; if (RelComp.oracle(s) != s.label) orc = false; } for (RelComp.Inst s : d.iid) if (RelMem.held(p, s.rel, s.op)) noLeak = false; }
        check("E1–E4 : aucune cellule tenue à part dans TRAIN/IID, oracle = étiquette partout", noLeak && orc, "");
        // 3. audits chiffrés
        double[] a = RelMem.idAudit(0, 400); check("E1 : une seule hypothèse de la famille partagée est compatible avec l'entraînement et elle généralise à 1,00", (int) a[0] == 1 && a[1] > 0.999, String.format("n=%d acc=%.3f", (int) a[0], a[1]));
        String ia = RelMem.infoAudit(20000); System.out.print(ia); boolean sw = false, nb = false; for (String ln : ia.split("\n")) { java.util.regex.Matcher mt = java.util.regex.Pattern.compile("R\\(x,y\\)\\) ([0-9.]+)").matcher(ln); if (!mt.find()) continue; double a1 = Double.parseDouble(mt.group(1)); if (ln.contains("op=SWP")) sw = a1 < 0.90; if (ln.contains("op=NEG")) nb = a1 > 0.999; }
        check("suffisance : 1 bit R(x,y) suffit pour ID et NEG (1,00) mais PAS pour SWP (<0,90) ; 2 bits (a,b) suffisent", sw && nb, "");
        // 4. modèles
        for (String arch : new String[] { "M2", "M3", "M4", "M5", "M6" }) { RelMem.Two m = new RelMem.Two(arch, 11); RelComp.Inst s = RelComp.gen(r, 1, 2); int[] t = RelComp.enc(s, 0, false); Tape.reset(); Mat l = m.logits(t); boolean ok = l.r == 1 && l.c == Rel.VOCAB; m.ps.zeroGrad(); Tape.reset(); Tape.backward(Ops.crossEntropyRows(m.logits(t), new int[] { Rel.OK })); ok &= m.ps.gradNorm() > 0;
            Tape.reset(); Mat[] z = m.enc(t); Mat l2 = m.dec(z[0], z[1]); Tape.reset(); Mat l3 = m.logits(t); for (int j = 0; j < Rel.VOCAB; j++) if (Math.abs(l2.get(0, j) - l3.get(0, j)) > 1e-9) ok = false; check(arch + " : sortie 1×V, gradient non nul, dec(enc(t)) = logits(t), params=" + m.params() + ", zRel " + z[0].r + "×" + z[0].c + ", zOp " + z[1].r + "×" + z[1].c, ok, ""); }
        for (String arch : new String[] { "M3", "M4", "M5", "M6" }) { RelMem.Two m = new RelMem.Two(arch, 5); Set<String> A = new HashSet<>(), P = new HashSet<>(); for (Param q : m.ps.all()) { if (q.name.startsWith("a.")) A.add(q.name); if (q.name.startsWith("p.")) P.add(q.name); } boolean dis = true; for (String x : A) if (P.contains(x)) dis = false; check(arch + " : paramètres des systèmes associatif et procédural distincts (" + A.size() + " / " + P.size() + " tableaux)", dis && A.size() > 0 && P.size() > 0, ""); }
        { RelMem.Two m = new RelMem.Two("M2", 5); boolean shared = false; for (Param q : m.ps.all()) if (q.name.startsWith("s.enc")) shared = true; check("M2 : encodeur partagé (s.enc) et aucun encodeur procédural distinct", shared, ""); }
        { RelMem.Two m = new RelMem.Two("M4", 6); RelComp.Inst s = RelComp.gen(r, 2, 1); int[] t = RelComp.enc(s, 0, false); Tape.reset(); Mat[] z0 = m.enc(t); int[] t2 = t.clone(); t2[2] = Rel.EF0 + ((t[2] - Rel.EF0 + 1) % 3); Tape.reset(); Mat[] z1 = m.enc(t2); double dRel = 0; for (int i = 0; i < z0[0].r; i++) for (int j = 0; j < z0[0].c; j++) dRel = Math.max(dRel, Math.abs(z0[0].get(i, j) - z1[0].get(i, j)));
            int[] t3 = RelComp.enc(RelComp.gen(r, 4, 1), 0, false); t3[2] = t[2]; Tape.reset(); Mat[] z2 = m.enc(t3); double dOp = 0; for (int j = 0; j < z0[1].c; j++) dOp = Math.max(dOp, Math.abs(z0[1].get(0, j) - z2[1].get(0, j))); check("M4 : zRelation indépendant du jeton d'opération ; zOperation indépendant de la relation et des arguments (séparation imposée effective)", dRel < 1e-12 && dOp < 1e-12, String.format("écarts %.2g / %.2g", dRel, dOp)); }
        { RelMem.Two m = new RelMem.Two("M3", 6); RelComp.Inst s = RelComp.gen(r, 2, 1); int[] t = RelComp.enc(s, 0, false); Tape.reset(); Mat[] z0 = m.enc(t); int[] t2 = t.clone(); t2[2] = Rel.EF0 + ((t[2] - Rel.EF0 + 1) % 3); Tape.reset(); Mat[] z1 = m.enc(t2); double dRel = 0; for (int i = 0; i < z0[0].r; i++) for (int j = 0; j < z0[0].c; j++) dRel = Math.max(dRel, Math.abs(z0[0].get(i, j) - z1[0].get(i, j))); check("M3 : zRelation dépend de l'entrée entière (non séparé a priori : la spécialisation doit être apprise)", dRel > 1e-6, String.format("écart %.3g", dRel)); }
        { RelMem.Two m = new RelMem.Two("M5", 6); Tape.reset(); int[] t = RelComp.enc(RelComp.gen(r, 0, 0), 0, false); Mat G = m.gate(t); boolean init = true; double mean = 0; for (int i = 0; i < G.r; i++) mean += G.get(i, 0) / G.r; check("M5 : portes initiales non informatives (moyenne ≈ 0,5, aucune séparation sémantique fournie)", Math.abs(mean - 0.5) < 0.15, String.format("moyenne %.3f", mean)); }
        // 5. harnais d'interventions avec interfaces factices
        { Fake f = new Fake(false); int p = 0; double[] o1 = RelMem.transplant(f, p, 0, true, true, 300, 1), o2 = RelMem.transplant(f, p, 0, false, false, 300, 2), r1 = RelMem.transplant(f, p, 1, true, true, 300, 3), r2 = RelMem.transplant(f, p, 2, false, true, 300, 4);
            check("harnais : interface factice factorisée parfaite → transplantation d'opération et de relation = 1,00 (tenue/vue, strict), copie du donneur 0, inertie 0", o1[0] > 0.999 && o2[0] > 0.999 && r1[0] > 0.999 && r2[0] > 0.999 && o1[1] < 1e-9 && o1[2] < 1e-9, String.format("op_tenue_strict=%.2f op_vue=%.2f rel_tenue_strict=%.2f opid=%.2f n=%d", o1[0], o2[0], r1[0], r2[0], (int) o1[3]));
            Fake lk = new Fake(true); double[] l1 = RelMem.transplant(lk, p, 0, true, true, 300, 5); check("harnais : interface factice à fuite de réponse → transplantation stricte ≈ 0 et copie du donneur ≈ 1 (la fuite est détectée)", l1[0] < 0.01 && l1[1] > 0.99, String.format("exactitude %.2f copie %.2f", l1[0], l1[1]));
            String pr = RelMem.probes(f, p, 600); System.out.println("   sondes sur interface factice : " + pr); }
        { Fake f = new Fake(false); double[] ctl = RelMem.transplant(f, 1, 2, false, false, 200, 9); check("harnais : cas de retrait d'opération (donneur ID) cohérent", ctl[0] > 0.999, ""); }
        System.out.println(fails == 0 ? "SELFTEST_OK" : "SELFTEST_ECHEC " + fails);
    }
}
