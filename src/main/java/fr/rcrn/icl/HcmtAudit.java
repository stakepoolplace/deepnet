package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — audit fonctionnel de HCMT-01 tel qu'exécuté par {@link HcmtRun} (directive « Première validation expérimentale », §4).
 * Pour chaque condition : paramètres par composant ; gradient reçu par chaque composant de chaque objectif (épisodes des quatre types) ;
 * interventions mesurant si le résultat d'un composant est effectivement consommé dans le graphe (présent ≠ intégré).
 * usage : HcmtAudit [conditions séparées par des virgules]
 */
public final class HcmtAudit {
    static final String[] GROUPS = { "tok.", "ctx.", "s0.", "head0.", "cons0.", "ans.", "td.", "lv1.bnd", "lv1.proj", "lv1.lnz", "lv1.lv", "lv1.st", "lv1.pred", "lv1.cons", "lv1.tree", "lv1.assoc", "lv1.cp", "lv1.policy",
            "lv2.proj", "lv2.st", "lv2.pred", "lv2.tree" };

    static double diff(Mat a, Mat b) { if (a == null || b == null) return Double.NaN; if (a.r != b.r) return Double.POSITIVE_INFINITY; double s = 0; for (int i = 0; i < a.v.length; i++) s = Math.max(s, Math.abs(a.v[i] - b.v[i])); return s; }
    static double rowsDiff(Mat a, Mat b, int lo, int hi) { double s = 0; for (int i = lo; i < hi; i++) for (int j = 0; j < a.c; j++) s = Math.max(s, Math.abs(a.get(i, j) - b.get(i, j))); return s; }
    static String g(double x) { return Double.isNaN(x) ? "  —  " : x == 0 ? "  0  " : x < 1e-6 ? "<1e-6" : String.format(Locale.ROOT, "%.3g", x); }

    public static void main(String[] a) {
        String[] conds = (a.length > 0 ? a[0] : "H0,H0+cons,H1,H2,H2+local,H3+local,H4+local,H5+local,H6+local,H6+local+lv2").split(",");
        HcmtWorld w = new HcmtWorld(0); Random r = new Random(5); List<HcmtWorld.Episode> eps = new ArrayList<>();
        for (int i = 0; i < 3; i++) for (String k : HcmtWorld.KINDS) eps.add(w.gen(r, HcmtWorld.Split.TRAIN, k));
        HcmtWorld.Episode comp = null, ctxE = null, assocE = null; for (HcmtWorld.Episode e : eps) { if (e.kind.equals(HcmtWorld.COMP) && (comp == null || e.length() > comp.length())) comp = e; if (e.kind.equals(HcmtWorld.CTX)) ctxE = e; if (e.kind.equals(HcmtWorld.ASSOC)) assocE = e; }
        for (String cond : conds) {
            Hcmt m = HcmtRun.make(cond, "PROVIDED", 1); if (m.cfg.emaTarget) m.initEma(); Hcmt.Cfg c = m.cfg;
            System.out.println("\n=== " + cond + " (unités fournies) — paramètres " + m.params());
            StringBuilder pc = new StringBuilder("PARAMS"); for (String gp : GROUPS) { long n = 0; for (Param p : m.ps.all()) if (p.name.startsWith(gp)) n += p.v.length; if (n > 0) pc.append(" ").append(gp).append("=").append(n); } System.out.println(pc);
            // gradients par objectif × composant (moyenne des normes sur 12 épisodes)
            double[] w8 = { c.wTok, c.wCons0, c.wConcept, c.wConsL, c.wAns, c.wComp, c.wVar, c.wStab };
            for (int k = 0; k < Hcmt.COMP.length; k++) { if (w8[k] <= 0) continue; double[] acc = new double[GROUPS.length]; for (HcmtWorld.Episode e : eps) { Map<String, Double> gn = m.gradNorms(HcmtRun.toIn(e), k, GROUPS); for (int i = 0; i < GROUPS.length; i++) acc[i] += gn.getOrDefault(GROUPS[i], 0.0) / eps.size(); }
                StringBuilder sb = new StringBuilder("GRAD " + String.format("%-8s", Hcmt.COMP[k])); for (int i = 0; i < GROUPS.length; i++) { boolean exists = false; for (Param p : m.ps.all()) if (p.name.startsWith(GROUPS[i])) exists = true; if (exists) sb.append(" ").append(GROUPS[i]).append("=").append(g(acc[i])); } System.out.println(sb); }
            if (c.flat) { System.out.println("INTERV plat : pas de niveau conceptuel"); continue; }
            Hcmt.In x = HcmtRun.toIn(comp); Tape.reset(); Hcmt.R base = m.fwd(x, null, null); Level0 b0 = new Level0(base); int J = base.outs.get(0).J;
            // 1. attention propre au niveau conceptuel : transplanter le concept 0 change C_j (j ≥ 1) ; transplanter le dernier ne change pas C_j (j < J−1)
            Mat rnd = Ops.constant(new double[][] { randVec(new Random(9)) });
            Hcmt.Interv t0 = new Hcmt.Interv(); t0.ovLevel = 0; t0.ovIdx = 0; t0.ovRow = rnd; Tape.reset(); Hcmt.R r0 = m.fwd(x, null, t0);
            Hcmt.Interv tl = new Hcmt.Interv(); tl.ovLevel = 0; tl.ovIdx = J - 1; tl.ovRow = rnd; Tape.reset(); Hcmt.R rl = m.fwd(x, null, tl);
            System.out.println("INTERV attention_conceptuelle J=" + J + " : concept 0 → C_{≥1} Δ=" + g(rowsDiff(r0.outs.get(0).C, base.outs.get(0).C, 1, J)) + " ; dernier concept → C_{<J−1} Δ=" + g(rowsDiff(rl.outs.get(0).C, base.outs.get(0).C, 0, J - 1)) + " (doit être 0 : causalité) ; réponse Δ=" + g(diff(r0.ans, base.ans)));
            // 2. relais par le niveau 0 : changer une lettre du premier mot change-t-il le vecteur de la DERNIÈRE unité ?
            Hcmt.In xm = HcmtRun.toIn(comp); int firstWord = -1; for (int t = 1; t < comp.length(); t++) if (comp.tokens[t] < HcmtWorld.NL) { firstWord = t; break; } xm.tok[firstWord] = (xm.tok[firstWord] + 1) % HcmtWorld.NL; Tape.reset(); Hcmt.R rm = m.fwd(xm, null, null);
            System.out.println("INTERV relais_niveau0 : lettre du 1er mot modifiée → E(dernière unité) Δ=" + g(rowsDiff(rm.outs.get(0).E, base.outs.get(0).E, J - 1, J)) + " (0 = unités locales : la combinatoire inter-unités passe par le niveau conceptuel)");
            // 3. neutralisation / ne garder que la dernière unité
            Hcmt.Interv nz = new Hcmt.Interv(); nz.neutral = new boolean[c.levels]; Arrays.fill(nz.neutral, true); Tape.reset(); Hcmt.R rn = m.fwd(x, null, nz);
            Hcmt.Interv kl = new Hcmt.Interv(); kl.keepOnlyLast = true; Tape.reset(); Hcmt.R rk = m.fwd(x, null, kl);
            System.out.println("INTERV neutralisation : réponse Δ=" + g(diff(rn.ans, base.ans)) + " ; seule la dernière unité gardée : réponse Δ=" + g(diff(rk.ans, base.ans)));
            // 4. TREE
            System.out.println("INTERV tree : utilisé pour la réponse=" + c.treeAns + " ; compositions effectuées=" + m.lv[0].tree.compose + " (gradient : ligne GRAD ans lv1.tree)");
            // 5. descendant
            if (c.td) { Hcmt.Interv nt = new Hcmt.Interv(); nt.noTd = true; Tape.reset(); Hcmt.R rt = m.fwd(x, null, nt); int seg0end = -1; for (int i = 0; i < x.ends.length; i++) if (x.ends[i]) { seg0end = x.from + i; break; }
                System.out.println("INTERV descendant : sans descendant, prédictions de jetons du segment 0 Δ=" + g(rowsDiff(rt.l0, base.l0, x.from, seg0end + 1)) + " (doit être 0) ; segments ≥ 1 Δ=" + g(rowsDiff(rt.l0, base.l0, seg0end + 1, rt.l0.r)) + " ; réponse Δ=" + g(diff(rt.ans, base.ans)));
                Hcmt.Interv t1 = new Hcmt.Interv(); t1.ovLevel = 0; t1.ovIdx = 0; t1.ovRow = rnd; Tape.reset(); Hcmt.R ro = m.fwd(x, null, t1); System.out.println("INTERV descendant : concept 0 transplanté → prédictions de jetons des segments ≥ 1 Δ=" + g(rowsDiff(ro.l0, base.l0, seg0end + 1, ro.l0.r)) + ", segment 0 Δ=" + g(rowsDiff(ro.l0, base.l0, x.from, seg0end + 1))); }
            // 6. récupération associative REL
            if (c.assoc) { Hcmt.In xa = HcmtRun.toIn(assocE); Tape.reset(); Hcmt.R ra = m.fwd(xa, null, null); Hcmt.Interv na = new Hcmt.Interv(); na.noAssoc = true; Tape.reset(); Hcmt.R rna = m.fwd(xa, null, na);
                System.out.println("INTERV assoc_REL (épisode ASSOC) : sans lecture associative, réponse Δ=" + g(diff(rna.ans, ra.ans)) + " ; C Δ=" + g(diff(rna.outs.get(0).C, ra.outs.get(0).C))); }
            // 7. projections contextuelles
            if (c.ctxProj) { Hcmt.In xc = HcmtRun.toIn(ctxE); Tape.reset(); Hcmt.R rc = m.fwd(xc, null, null); Hcmt.Interv co = new Hcmt.Interv(); co.ctxOverride = (ctxE.context + 1) % HcmtWorld.NCTX; Tape.reset(); Hcmt.R rc2 = m.fwd(xc, null, co);
                System.out.println("INTERV projections_contexte (épisode CTX) : contexte changé → identité E Δ=" + g(diff(rc2.outs.get(0).E, rc.outs.get(0).E)) + " (doit être 0) ; vue Ev Δ=" + g(diff(rc2.outs.get(0).Ev, rc.outs.get(0).Ev)) + " ; réponse Δ=" + g(diff(rc2.ans, rc.ans))); }
            // 8. niveau 2
            if (c.levels >= 2) { Hcmt.Interv t2 = new Hcmt.Interv(); t2.ovLevel = 0; t2.ovIdx = 0; t2.ovRow = rnd; Tape.reset(); Hcmt.R r2 = m.fwd(x, null, t2);
                System.out.println("INTERV niveau2 : J1=" + J + " → J2=" + base.outs.get(1).J + " ; concept 0 du niveau 1 transplanté → E du niveau 2 Δ=" + g(diff(r2.outs.get(1).E, base.outs.get(1).E)) + " ; réponse lue au niveau 2 Δ=" + g(diff(r2.ans, base.ans))
                        + " ; prédiction propre au niveau 2 : perte concept calculée sur J2 ≥ 2 = " + (base.outs.get(1).J >= 2)); }
        }
    }
    static double[] randVec(Random r) { double[] v = new double[Hcmt.D]; for (int i = 0; i < v.length; i++) v[i] = r.nextGaussian(); return v; }
    record Level0(Hcmt.R r) { }
}
