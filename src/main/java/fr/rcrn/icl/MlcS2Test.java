package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;

import java.util.*;

/** Contrôles techniques de MLC-S2 (aucune évaluation scientifique). */
public final class MlcS2Test {
    static int ok = 0, ko = 0;
    static void check(String n, boolean c) { System.out.println((c ? "OK   " : "FAIL ") + n); if (c) ok++; else ko++; }
    static MlcS2.Opt opt(int st) { return new MlcS2.Opt(st); }

    public static void main(String[] args) { long t0 = System.currentTimeMillis(); MlcS2 w0 = new MlcS2(0), w1 = new MlcS2(1);
        // 1. solveur indépendant = générateur, sur toutes les étapes, formats, retenus et facteurs de la grille
        int[] stages = { 1, 2, 3, 4, 5, 6, 7, 8 }; boolean allOk = true; int nTot = 0; Random r = new Random(1);
        for (MlcS2 W : new MlcS2[] { w0, w1 }) for (int st : stages) for (int k = 0; k < 6; k++) { MlcS2.Opt o = opt(st); if (k == 1) o.offset = 32; if (k == 2) o.filler = 8; if (k == 3) o.distract = 1; if (k == 4) o.kvGap = 2; if (k == 5) o.demoInv = st == 2;
            for (int i = 0; i < 60; i++) { MlcS2.Spec s = MlcS2.gen(r, o); MlcS2.Ep e = W.render(s); int[] so = W.solve(e.tok); nTot++; if (so == null || !Arrays.equals(so, e.ans)) allOk = false; } }
        check("solveur symbolique indépendant = réponse du générateur (" + nTot + " épisodes : S1–S5, S5x, paires retenues, peigne gauche, 2 mondes, décalage, intercalaires, distracteurs, clé–valeur, démonstrations inversées)", allOk);
        // 2. unicité : toute réponse est déterminée par les démonstrations (énumération)
        boolean uni = true; for (int st : stages) for (int i = 0; i < 100; i++) if (!MlcS2.unique(MlcS2.gen(r, opt(st)))) uni = false; check("unicité de la réponse (énumération des transformations cohérentes)", uni);
        // 3–7. aucun ensemble retenu à l'entraînement
        int rt = 0, held = 0, d4 = 0, lc = 0, inv = 0, N = 6000; int[] fmtCnt = new int[4]; int[] stCnt = new int[9]; Map<Integer, Set<Integer>> mapsPerFun = new HashMap<>(); Random rt0 = new Random(2);
        for (int i = 0; i < N; i++) { int st = MlcS2.drawStage(rt0, "JOINT", i, N); stCnt[st]++; MlcS2.Opt o = opt(st); o.train = true; MlcS2.Spec s = MlcS2.gen(rt0, o); fmtCnt[s.fmt]++; if (s.demoInv) inv++; if (s.chain.length >= 4) d4++;
            for (int k = 0; k + 1 < s.chain.length; k++) { int a = s.fm[s.chain[k]], b = s.fm[s.chain[k + 1]]; if (MlcS2.isRT(a, b)) rt++; if (MlcS2.heldPair(a, b)) held++; } for (int[] t : s.templates) if (MlcS2.isLeftComb3(t)) lc++;
            for (int f = 0; f < s.nf; f++) mapsPerFun.computeIfAbsent(s.fw[f], z -> new HashSet<>()).add(s.fm[f]); }
        check("RT adjacent jamais à l'entraînement (" + N + " tirages)", rt == 0);
        check("paires de transformations retenues (contrôle de mémorisation) jamais adjacentes à l'entraînement", held == 0);
        check("profondeur 4 (S5x) jamais à l'entraînement", d4 == 0);
        check("peigne gauche à profondeur 3 jamais à l'entraînement", lc == 0);
        check("démonstrations inversées jamais à l'entraînement", inv == 0);
        int heldN = 0; for (int a = 0; a < 12; a++) for (int b = 0; b < 12; b++) if (MlcS2.heldPair(a, b)) heldN++; check("ensemble de paires retenues non vide et disjoint de RT (" + heldN + " paires)", heldN > 10);
        // 8. règles et associations variables entre épisodes
        boolean vary = true; for (Set<Integer> v : mapsPerFun.values()) if (v.size() < 12) vary = false; check("règles variables : chaque mot-fonction reçoit les 12 transformations au fil des épisodes", vary && mapsPerFun.size() == MlcS2.NF);
        check("formats de présentation tirés par épisode (F1/F2/F3 : " + fmtCnt[1] + "/" + fmtCnt[2] + "/" + fmtCnt[3] + ")", fmtCnt[1] > N / 5 && fmtCnt[2] > N / 5 && fmtCnt[3] > N / 5);
        check("étapes d'entraînement JOINT = {1,2,3,5} (S4 jamais)", stCnt[4] == 0 && stCnt[6] == 0 && stCnt[1] > 0 && stCnt[5] > 0);
        // 9. démonstrations jamais sur un mot interrogé (pas de copie de la réponse)
        boolean noq = true; for (int st : stages) for (int i = 0; i < 100; i++) { MlcS2.Spec s = MlcS2.gen(r, opt(st)); for (int f = 0; f < s.nf; f++) for (int x : s.demo[f]) for (int q : s.qws) if (x == q) noq = false; } check("aucune démonstration n'utilise un mot interrogé", noq);
        // 10. références : raccourcis de copie loin du plafond dès S2
        for (int st : new int[] { 2, 3, 5 }) { String ref = w0.references(opt(st), 1500, 70 + st); double cw = Double.parseDouble(ref.replaceAll(".*copie_couleur_mot=([\\d.]+).*", "$1")), ld = Double.parseDouble(ref.replaceAll(".*copie_derniere_demo=([\\d.]+).*", "$1")), sv = Double.parseDouble(ref.replaceAll(".*solveur=([\\d.]+).*", "$1"));
            check("références S" + st + " : copies < 0,45 et solveur = 1 (" + ref + ")", cw < 0.45 && ld < 0.45 && sv == 1.0); }
        // 11. paires contrefactuelles P1 et P2
        boolean p1 = true; int n1 = 0; for (int i = 0; i < 300; i++) { MlcS2.Spec s = MlcS2.gen(r, opt(2)); MlcS2.Spec c = MlcS2.cfP1(s, r); if (c == null) continue; n1++; MlcS2.Ep e = w0.render(s), ec = w0.render(c); if (e.ans[0] == ec.ans[0] || !Arrays.equals(w0.solve(ec.tok), ec.ans)) p1 = false;
            for (int f = 0; f < s.nf; f++) if (!Arrays.equals(s.demo[f], c.demo[f])) p1 = false; } check("P1 : démonstrations remplacées → réponse changée, solveur d'accord, entrées des démonstrations identiques (" + n1 + "/300 construites)", p1 && n1 > 150);
        boolean p2 = true; int n2 = 0; for (int i = 0; i < 2000 && n2 < 200; i++) { MlcS2.Spec s = MlcS2.gen(r, opt(3)); if (!(MlcS2.isR(s.fm[s.chain[0]]) && MlcS2.isR(s.fm[s.chain[1]]))) continue; MlcS2.Spec c = MlcS2.cfP2(s); if (c == null) continue; n2++; MlcS2.Ep e = w0.render(s), ec = w0.render(c); if (e.ans[0] == ec.ans[0] || !Arrays.equals(w0.solve(ec.tok), ec.ans)) p2 = false; }
        check("P2 (RR) : ordre échangé → réponse changée, solveur d'accord (" + n2 + ")", p2 && n2 > 50);
        // 12. parenthésage sémantiquement neutre : mêmes réponses, mêmes jetons hors parenthèses
        boolean br = true; for (int i = 0; i < 200; i++) { MlcS2.Spec s = MlcS2.gen(r, opt(5)); for (int mode = 1; mode <= 3; mode++) { MlcS2.Spec c = s.copy(); for (int q = 0; q < c.templates.size(); q++) c.templates.set(q, MlcS2.bracket(c.chain.length, mode, r)); MlcS2.Ep e = w0.render(s), ec = w0.render(c);
                if (!Arrays.equals(w0.solve(ec.tok), e.ans)) br = false; if (!Arrays.equals(Arrays.stream(e.tok).filter(x -> x != MlcS2.LP && x != MlcS2.RP).toArray(), Arrays.stream(ec.tok).filter(x -> x != MlcS2.LP && x != MlcS2.RP).toArray())) br = false; } }
        check("parenthésages (plat, peigne gauche, peigne droit, aléatoire) : réponse identique, seuls les « ( ) » changent", br);
        // 13. mondes : réétiquetage des jetons
        MlcS2.Spec s0 = MlcS2.gen(new Random(5), opt(3)); int[] a0 = w0.render(s0).tok, a1 = w1.render(s0).tok; check("monde 1 = réétiquetage des jetons (mêmes positions spéciales, contenus différents)", a0.length == a1.length && !Arrays.equals(a0, a1) && Arrays.equals(Arrays.stream(a0).map(x -> x < MlcS2.C0 ? x : -1).toArray(), Arrays.stream(a1).map(x -> x < MlcS2.C0 ? x : -1).toArray()));
        // 14. longueurs : toutes les conditions de la grille tiennent dans MAXPOS (décalage inclus)
        int maxL = 0; for (int st : stages) for (int k = 0; k < 4; k++) { MlcS2.Opt o = opt(st); o.offset = 32; if (k == 1) o.filler = 8; if (k == 2) o.distract = 1; if (k == 3) { o.npMin = 8; o.npMax = 8; } for (int i = 0; i < 40; i++) { MlcS2.Ep e = w0.render(MlcS2.gen(r, o)); maxL = Math.max(maxL, e.tok.length + e.offset); } }
        check("longueur maximale + décalage = " + maxL + " ≤ " + MlcS2.MAXPOS, maxL <= MlcS2.MAXPOS);
        // 15. modèle : invariance de REL/NOPE au décalage absolu, sensibilité d'ABS
        MlcS2.Ep e5 = w0.render(MlcS2.gen(new Random(9), opt(2))); MlcS2.Ep e5o = w0.render(MlcS2.gen(new Random(9), opt(2))); e5o.offset = 32; double[] diff = new double[3]; String[] P = { "REL", "NOPE", "ABS" };
        for (int k = 0; k < 3; k++) { MlcS2 m = new MlcS2(0, P[k], "M0", false, 1); Tape.reset(); Mat h1 = m.hidden(e5); Tape.reset(); Mat h2 = m.hidden(e5o); double dd = 0; for (int i = 0; i < h1.v.length; i++) dd = Math.max(dd, Math.abs(h1.v[i] - h2.v[i])); diff[k] = dd; }
        check("décalage absolu : REL et NOPE invariants (" + diff[0] + ", " + diff[1] + "), ABS sensible (" + String.format(Locale.US, "%.3f", diff[2]) + ")", diff[0] == 0 && diff[1] == 0 && diff[2] > 1e-6);
        // 16. causalité : modifier la réponse de la 1re requête et la 2e requête ne change pas la prédiction à la 1re
        MlcS2 mR = new MlcS2(0, "REL", "M0", false, 1); MlcS2.Ep e6 = w0.render(MlcS2.gen(new Random(11), opt(5))); Tape.reset(); Mat hA = mR.hidden(e6); int[] t2 = e6.tok.clone(); for (int i = e6.predPos[0] + 1; i < t2.length; i++) if (t2[i] >= MlcS2.C0) t2[i] = MlcS2.C0 + (t2[i] - MlcS2.C0 + 1) % (MlcS2.NC + MlcS2.NW + MlcS2.NF);
        MlcS2.Ep e6b = new MlcS2.Ep(); e6b.tok = t2; e6b.predPos = e6.predPos; e6b.ans = e6.ans; Tape.reset(); Mat hB = mR.hidden(e6b); boolean caus = true; for (int j = 0; j < hA.c; j++) if (hA.get(e6.predPos[0], j) != hB.get(e6.predPos[0], j)) caus = false; check("causalité : les jetons postérieurs à la 1re réponse n'influencent pas sa prédiction", caus);
        // 17. paramètres : plongement de position seulement pour ABS ; biais relatif seulement pour REL ; tête privilégiée seulement si AUX
        MlcS2 mA = new MlcS2(0, "ABS", "M0", false, 1), mN = new MlcS2(0, "NOPE", "M0", false, 1), mX = new MlcS2(0, "REL", "M0", true, 1);
        boolean hasTheta = mR.ps.all().stream().anyMatch(p -> p.name.contains("theta")), thetaN = mN.ps.all().stream().anyMatch(p -> p.name.contains("theta")), posA = mA.ps.all().stream().anyMatch(p -> p.name.startsWith("pos")), posR = mR.ps.all().stream().anyMatch(p -> p.name.startsWith("pos")), auxX = mX.ps.all().stream().anyMatch(p -> p.name.startsWith("auxI")), auxR = mR.ps.all().stream().anyMatch(p -> p.name.startsWith("auxI"));
        check("paramètres : pos seulement ABS, θ relatif seulement REL, tête privilégiée seulement AUX (REL " + mR.ps.count() + ", ABS " + mA.ps.count() + ", NOPE " + mN.ps.count() + ")", hasTheta && !thetaN && posA && !posR && auxX && !auxR);
        // 18. gradients : toutes les composantes reçoivent un gradient (REL M3 + AUX)
        MlcS2 mG = new MlcS2(0, "REL", "M3", true, 2); mG.ps.zeroGrad(); for (int i = 0; i < 4; i++) { Tape.reset(); Tape.backward(mG.loss(w0.render(MlcS2.gen(new Random(20 + i), opt(i % 2 == 0 ? 3 : 5))))); }
        List<String> noGrad = new ArrayList<>(); for (Param p : mG.ps.all()) { double g = 0; for (double x : p.g) g += Math.abs(x); if (g == 0) noGrad.add(p.name); } check("gradients non nuls pour tous les paramètres (REL, M3, AUX) " + noGrad, noGrad.isEmpty());
        // 19. M3 et AUX modifient la perte, M0 non (mêmes poids)
        MlcS2 m0 = new MlcS2(0, "REL", "M0", false, 3), m3 = new MlcS2(0, "REL", "M3", false, 3); MlcS2.Ep e7 = w0.render(MlcS2.gen(new Random(30), opt(3))); Tape.reset(); double l0 = m0.loss(e7).get(0, 0); Tape.reset(); double l3 = m3.loss(e7).get(0, 0);
        check("objectifs : M3 ajoute des termes à la perte de M0 (" + String.format(Locale.US, "%.3f > %.3f", l3, l0) + ")", l3 > l0);
        // 20. entraînement court : la perte baisse (REL M0 JOINT, 60 maj.)
        MlcS2 mt = new MlcS2(0, "REL", "M0", false, 4); double[] tr = new double[60]; mt.train(60, "JOINT", 4, 0, false, tr); double first = (tr[0] + tr[1] + tr[2]) / 3, last = (tr[57] + tr[58] + tr[59]) / 3;
        check("entraînement court (60 maj.) : perte " + String.format(Locale.US, "%.3f → %.3f", first, last), last < first);
        // 21. CUM : le pool d'étapes croît et S1 reste présent
        Random rc = new Random(3); int early5 = 0, late1 = 0; for (int i = 0; i < 2000; i++) { if (MlcS2.drawStage(rc, "CUM", 100, 1000) == 5) early5++; if (MlcS2.drawStage(rc, "CUM", 900, 1000) == 1) late1++; } check("CUM : S5 absent au début, S1 toujours présent à la fin (" + early5 + ", " + late1 + ")", early5 == 0 && late1 > 300);
        // 22–24. Addendum A1 (phase de développement S2) : sous-tâches diagnostiques et régimes S12 / D*
        { Random rd = new Random(11); int tot = 0, good = 0, leak = 0; for (int st : new int[] { 9, 10, 11 }) for (int f = 1; f <= 3; f++) for (int i = 0; i < 100; i++) { MlcS2.Opt o = opt(st); o.fmt = f; MlcS2.Spec s = MlcS2.gen(rd, o); MlcS2.Ep e = w0.render(s); int[] so = w0.solve(e.tok); tot++; if (so != null && Arrays.equals(so, e.ans)) good++;
                int qa = e.predPos[0]; boolean qCol = w0.colOf.containsKey(e.tok[qa - 1]); if (qCol != s.queryCol) leak++; }
            check("sous-tâches D9/D10/D11 : solveur = générateur (" + good + "/" + tot + "), requête en couleur ssi D9/D10 (" + leak + " écarts)", good == tot && leak == 0); }
        { Random rd = new Random(12); boolean ok12 = true, okD = true, okJ = true; for (int i = 0; i < 3000; i++) { int a = MlcS2.drawStage(rd, "S12", i, 3000); if (a != 1 && a != 2) ok12 = false; if (MlcS2.drawStage(rd, "D10", i, 3000) != 10) okD = false; int j = MlcS2.drawStage(rd, "JOINT", i, 3000); if (j >= 9) okJ = false; }
            check("régimes : S12 tire {1,2}, D10 tire 10, JOINT ne tire jamais les sous-tâches", ok12 && okD && okJ); }
        { MlcS2 mH = new MlcS2(0, "REL", "M0", false, 1); MlcS2.Ep e = mH.render(MlcS2.gen(new Random(13), opt(2))); Tape.reset(); Mat h = mH.hidden(e); Tape.reset(); Mat[] hs = mH.hiddenAll(e); double dmax = 0; for (int i = 0; i < h.r; i++) for (int j = 0; j < h.c; j++) dmax = Math.max(dmax, Math.abs(h.get(i, j) - hs[hs.length - 1].get(i, j)));
            check("hiddenAll : dernière couche = hidden (écart " + dmax + ")", dmax < 1e-9); }
        // 25–31. Addendum A2 : conditions X0–X6 (ciblage de l'identification de la transformation)
        { MlcS2 b0 = new MlcS2(0, "REL", "M0", false, 1), aX = new MlcS2(0, "REL", "M0", false, 1, "X0"); boolean same = b0.ps.count() == aX.ps.count(); List<Param> pa = b0.ps.all(), pb = aX.ps.all(); for (int i = 0; i < pa.size() && same; i++) same = Arrays.equals(pa.get(i).v, pb.get(i).v);
            MlcS2.Spec s = MlcS2.gen(new Random(21), opt(9)); same &= Arrays.equals(w0.render(s).tok, aX.render(s).tok); for (int t : aX.render(s).tok) if (t >= MlcS2.VOC) same = false;
            check("X0 : paramètres et rendu identiques à la version antérieure (aucun jeton TR)", same); }
        { MlcS2 m1 = new MlcS2(0, "REL", "M0", false, 1, "X1"); Random rd = new Random(22); boolean okT = true, okS = true; for (int i = 0; i < 300; i++) { MlcS2.Spec s = MlcS2.gen(rd, opt(i % 2 == 0 ? 9 : 2)); MlcS2.Ep e = m1.render(s); for (int j = 0; j < e.fnPos.size(); j++) if (e.tok[e.fnPos.get(j) + 1] != MlcS2.TR0 + e.fnM.get(j)) okT = false; int[] so = m1.solve(e.tok); if (so == null || !Arrays.equals(so, e.ans)) okS = false; }
            check("X1 : jeton de transformation exacte après chaque fonction de la requête, vocabulaire " + m1.vocab + ", solveur inchangé", okT && okS && m1.vocab == MlcS2.VOC + 12); }
        { MlcS2 mX3 = new MlcS2(0, "REL", "M0", false, 1, "X3"), m0x = new MlcS2(0, "REL", "M0", false, 1, "X0"); boolean has = false; for (Param p : mX3.ps.all()) if (p.name.startsWith("auxM")) has = true; boolean not0 = true; for (Param p : m0x.ps.all()) if (p.name.startsWith("auxM")) not0 = false;
            MlcS2.Ep e = mX3.render(MlcS2.gen(new Random(23), opt(9))); Tape.reset(); double lx3 = mX3.loss(e).get(0, 0); Tape.reset(); double lx0 = m0x.loss(e).get(0, 0); check("X3 : tête d'identification (12 classes) seulement en X3, terme ajouté à la perte (" + String.format(Locale.US, "%.3f > %.3f", lx3, lx0) + ")", has && not0 && lx3 > lx0); }
        { MlcS2 m4 = new MlcS2(0, "REL", "M0", false, 1, "X4"); Random rd = new Random(24); boolean okP = true; int n4 = 0; for (int i = 0; i < 300; i++) { MlcS2.Spec s = MlcS2.gen(rd, opt(9)); MlcS2.Ep e = m4.render(s); if (s.fmt == 2 && !e.x4Pos.isEmpty()) okP = false; for (int p : e.x4Pos) { n4++; if (!m4.colOf.containsKey(e.tok[p]) || !m4.funSet.contains(e.tok[p - (s.fmt == 1 ? 3 : 2)])) okP = false; } }
            check("X4 : cibles = sorties (couleurs) de démonstrations non premières, jamais en F2 (" + n4 + " cibles / 300 épisodes)", okP && n4 > 50); }
        { Random rd = new Random(25); boolean okD = true; for (int i = 0; i < 300; i++) { MlcS2.Opt o = opt(i % 2 == 0 ? 9 : 2); o.nDemo = 3; MlcS2.Spec s = MlcS2.gen(rd, o); for (int[] dm : s.demo) { Set<Integer> c = new HashSet<>(); for (int x : dm) c.add(s.pc[x]); if (dm.length != 3 || c.size() != 3) okD = false; } MlcS2.Ep e = w0.render(s); int[] so = w0.solve(e.tok); if (so == null || !Arrays.equals(so, e.ans)) okD = false; }
            check("X5 : 3 démonstrations d'entrées distinctes par fonction, solveur = générateur", okD); }
        { Random rd = new Random(26); boolean ok6 = true; for (int i = 0; i < 3000; i++) { int a = MlcS2.drawStage(rd, "CUMX", 100, 1000), b = MlcS2.drawStage(rd, "CUMX", 500, 1000), c = MlcS2.drawStage(rd, "CUMX", 900, 1000); if (a != 9 || (b != 9 && b != 11) || (c != 9 && c != 11 && c != 1 && c != 2)) ok6 = false; }
            check("X6 (CUMX) : D9 → +D11 → +S1/S2, étapes antérieures conservées", ok6); }
        { Random rd = new Random(27); int nm = 0, N2 = 2000; for (int i = 0; i < N2; i++) if (w0.render(MlcS2.gen(rd, opt(2))).matched) nm++; double fr = nm / (double) N2; check("épisodes appariés (raccourci de copie) : fraction " + String.format(Locale.US, "%.3f", fr) + " ≈ 0,385 (MlcS2Ident)", fr > 0.35 && fr < 0.42); }
        { MlcS2 mD = new MlcS2(0, "REL", "M0", false, 1, "X3D"), m0d = new MlcS2(0, "REL", "M0", false, 1, "X0"); MlcS2.Ep e = mD.render(MlcS2.gen(new Random(28), opt(9))); mD.xFrac = 0.1; Tape.reset(); double la = mD.loss(e).get(0, 0); mD.xFrac = 0.6; Tape.reset(); double lb = mD.loss(e).get(0, 0); Tape.reset(); double lz = m0d.loss(e).get(0, 0);
            check("X3D : aide d'identification présente au début, nulle après 50 % du budget (" + String.format(Locale.US, "%.3f > %.3f = %.3f", la, lb, lz) + ")", la > lb && Math.abs(lb - lz) < 1e-9); }
        { double f0 = MlcS2.x3dFull, z0 = MlcS2.x3dZero; check("X3D défauts = A3 (1 − 2f)", Math.abs(MlcS2.x3dFactor(0.2) - 0.6) < 1e-12 && MlcS2.x3dFactor(0.5) == 0);
            MlcS2.x3dFull = 0.5; MlcS2.x3dZero = 0.625; check("X3D calendrier A4 : 1 avant 50 %, 0,5 à 56,25 %, 0 après 62,5 %", MlcS2.x3dFactor(0.3) == 1 && MlcS2.x3dFactor(0.4999) == 1 && Math.abs(MlcS2.x3dFactor(0.5625) - 0.5) < 1e-12 && MlcS2.x3dFactor(0.625) == 0 && MlcS2.x3dFactor(0.9) == 0); MlcS2.x3dFull = f0; MlcS2.x3dZero = z0; }
        System.out.println("TOTAL ok=" + ok + " echecs=" + ko + " secs=" + (System.currentTimeMillis() - t0) / 1000); }
}
