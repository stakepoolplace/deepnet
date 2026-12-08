package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;

import java.util.*;

/** Contrôles techniques de l'instrument CONS-UNIT2 v2 (Seg10, monde W″). usage : Seg10Test [lex] */
public final class Seg10Test {
    static int ok = 0, ko = 0;
    static void check(String n, boolean c) { System.out.println((c ? "OK   " : "FAIL ") + n); if (c) ok++; else ko++; }
    static final boolean[] ALL = { true, true, true, true };
    static String f3(double x) { return String.format(Locale.US, "%.3f", x); }
    public static void main(String[] a) { long lex = Long.parseLong(a.length > 0 ? a[0] : "31"); Seg05 W = new Seg05(lex);
        Seg10.World V = new Seg10.World(W, lex * 11 + 1, ALL), V2 = new Seg10.World(W, lex * 11 + 1, ALL); System.out.println("MONDE " + V.describe());
        // 1 déterminisme
        boolean det = V.describe().equals(V2.describe()); Random r1 = new Random(4), r2 = new Random(4); for (int i = 0; i < 100; i++) det &= Arrays.equals(V.trainStream(r1).L, V2.trainStream(r2).L);
        check("déterminisme : même graine → même monde W″ et mêmes flux", det);
        // 2 équivalence au monde de base
        Seg10.World V0 = new Seg10.World(W, lex * 11 + 1, new boolean[4]); Random rb = new Random(5); int eq = 0, n = 400; for (int i = 0; i < n; i++) { int[] L = Seg05.letters(W.trainable(W.w.gen(rb, 0, 1, 5))); int x0 = rb.nextInt(6); if (V0.exec(x0, L, 0, L.length) == W.exec(x0, L, 0, L.length)) eq++; }
        check("sans changement, l'exécuteur de W″ égale Seg05.exec (" + eq + "/" + n + ")", eq == n);
        // 3–4 vérité du générateur, événement unique, changements non triviaux
        boolean truth = true, single = true; int[] diff = new int[5]; int[] idiomSeen = new int[Seg10.NI], ctxSeen = new int[3]; Random rg = new Random(6);
        for (int t = 0; t < 5; t++) for (int i = 0; i < 300; i++) { Seg10.World.Stream s = V.stream(rg, 2, 4, t); if (s.intended != V.exec(0, s.L, 0, s.L.length)) truth = false; for (int x0 = 1; x0 < 6; x0++) { int ex = V.exec(x0, s.L, 0, s.L.length); int sv = x0; boolean dummy = sv == ex; }
            if (t < 4 ? !s.ev.equals(Collections.singleton(t)) : !s.ev.isEmpty()) single = false; int x0 = rg.nextInt(6); if (V.exec(x0, s.L, 0, s.L.length) != W.exec(x0, s.L, 0, s.L.length)) diff[t]++;
            if (t == Seg10.C) for (int k = 0; k < s.seq.size(); k++) for (int q = 0; q < Seg10.NI; q++) if (Arrays.equals(s.seq.get(k).s, V.c1[q]) && k + 1 < s.seq.size() && Arrays.equals(s.seq.get(k + 1).s, V.c2[q])) idiomSeen[q]++;
            if (t == Seg10.Dt) for (int k = 1; k < s.seq.size(); k++) if (V.dIndex(s.seq.get(k).mid) >= 0) ctxSeen[V.clsOf(s.seq.get(k - 1).mid)]++; }
        check("vérité du générateur : composition prévue = exécution de W″ (5 × 300 flux)", truth);
        check("flux forcés : exactement l'événement demandé ; « aucun » sans événement", single);
        check("changements non triviaux : réponse W″ ≠ base sur ≥ 30 % (a " + diff[0] + ", b " + diff[1] + ", c " + diff[2] + ", d " + diff[3] + " /300) ; aucun " + diff[4] + "/300", diff[0] >= 90 && diff[1] >= 90 && diff[2] >= 90 && diff[3] >= 90 && diff[4] == 0);
        check("plusieurs idiomes injectés " + Arrays.toString(idiomSeen) + " et plusieurs classes de contexte (classes 1/2 : " + ctxSeen[1] + "/" + ctxSeen[2] + ")", idiomSeen[0] > 30 && idiomSeen[1] > 30 && ctxSeen[1] > 30 && ctxSeen[2] > 30);
        // 5 inventaire, rejets
        Set<String> dist = new HashSet<>(); boolean pf = true; for (Seg09.Code c : V.inv) pf &= dist.add(Arrays.toString(c.s)); double rej = V.rejected / (double) Math.max(1, V.rejected + V.accepted);
        check("inventaire à chaînes distinctes ; flux ambigus rejetés : " + f3(rej) + " (< 0,30)", pf && rej < 0.30);
        // 6 structure
        boolean struct = AbsWorld.COMP[V.B1.eff][V.B2.eff] == W.w.lex.effect[V.mB] && !V.idx.containsKey(Arrays.toString(V.cA)) && !V.idx.containsKey(Arrays.toString(V.cB));
        for (int i = 0; i < Seg10.NI; i++) struct &= V.F[i].eff != AbsWorld.COMP[W.w.lex.effect[V.mC1[i]]][W.w.lex.effect[V.mC2[i]]]; for (int j = 0; j < Seg10.ND; j++) struct &= V.eD[j][0] != V.eD[j][1] && V.eD[j][0] != V.eD[j][2] && V.eD[j][1] != V.eD[j][2];
        Set<Integer> used = new HashSet<>(Arrays.asList(V.mA, V.mB)); for (int i = 0; i < Seg10.NI; i++) { used.add(V.mC1[i]); used.add(V.mC2[i]); } for (int j = 0; j < Seg10.ND; j++) used.add(V.mD[j]);
        check("structure : B1∘B2 = ancien effet ; idiomes non décomposables ; 3 effets distincts par motif contextuel ; 8 motifs affectés distincts, " + V.unaffected.size() + " non affectés", struct && used.size() == 8 && V.unaffected.size() == 4);
        // 7 résolubilité symbolique : bibliothèque oracle à effets FIXES (effet de chaque unité = exécution isolée de W″)
        Seg05.Lib lib = new Seg05.Lib(); for (int[] s : V.oracleUnits()) lib.add(s, "oracle"); int[] solv = new int[5]; Random rs = new Random(8);
        for (int t = 0; t < 5; t++) for (int i = 0; i < 300; i++) { Seg10.World.Stream s = V.stream(rs, 2, 4, t); int x0 = rs.nextInt(6); int st = x0; for (int u : lib.parse(s.L, 0, s.L.length, null, -1)) { int[] us = lib.seq.get(u); st = V.exec(st, us, 0, us.length); } if (st == V.exec(x0, s.L, 0, s.L.length)) solv[t]++; }
        check("résolubilité : bibliothèque oracle à effets fixes = W″ " + Arrays.toString(solv) + "/300", solv[0] == 300 && solv[1] == 300 && solv[2] == 300 && solv[3] == 300 && solv[4] == 300);
        // 8 ancienne bibliothèque à effets réajustés (meilleure adaptation symbolique sans réorganisation) échoue sur a–d
        Seg05.Lib old = new Seg05.Lib(); for (int ci = 0; ci < W.w.lex.code.size(); ci++) if (W.w.lex.motifOfCode.get(ci) >= 0) old.add(W.w.lex.code.get(ci), "base"); int[] okOld = new int[5]; Random ro = new Random(9);
        for (int t = 0; t < 5; t++) for (int i = 0; i < 300; i++) { Seg10.World.Stream s = V.stream(ro, 2, 4, t); int x0 = ro.nextInt(6); int st = x0; for (int u : old.parse(s.L, 0, s.L.length, null, -1)) { int[] us = old.seq.get(u); st = V.exec(st, us, 0, us.length); } if (st == V.exec(x0, s.L, 0, s.L.length)) okOld[t]++; }
        check("ancienne bibliothèque, effets réajustés (sans réorganisation, symbolique) : échoue sur a–d (< 270), réussit sur « aucun » " + Arrays.toString(okOld), okOld[0] < 270 && okOld[1] < 270 && okOld[2] < 270 && okOld[3] < 270 && okOld[4] == 300);
        // modèle (construction courte)
        Seg05.Model m = new Seg08(W).build(1, lex, 600, 60); Seg10 z = new Seg10(W, V); Seg09.Snap sn = Seg09.snap(m);
        // 9 unités affectées / non affectées
        int na = 0, nu = 0; for (int u : z.activeSet(m)) if (V.affected(m.lib.seq.get(u))) na++; else nu++; check("unités affectées (" + na + ") et non affectées (" + nu + ") présentes", na > 0 && nu > 0);
        // 10 opérateur figé : K1 ne modifie pas psO ; plasticité restreinte : unités hors ensemble inchangées
        Seg05.Model mk = Seg09.restore(W, sn, 1); Seg10 zk = new Seg10(W, V); zk.freezeOp = true; double[] o0 = Seg10.flat(mk.psO); double[] u0 = mk.U.E.v.clone(); Set<Integer> pl = new HashSet<>(Collections.singletonList(z.activeSet(mk).iterator().next()));
        zk.adapt(mk, 5, new Random(11), 3000, pl); boolean frozen = Arrays.equals(o0, Seg10.flat(mk.psO)); boolean restricted = true; int changed = 0; for (int u = 0; u < mk.lib.seq.size(); u++) { boolean same = true; for (int k = 0; k < Seg05.D; k++) if (mk.U.E.v[u * Seg05.D + k] != u0[u * Seg05.D + k]) same = false; if (!same) { changed++; if (!pl.contains(u)) restricted = false; } }
        check("opérateur figé inchangé après adaptation ; seules les unités plastiques changent (" + changed + " modifiée(s))", frozen && restricted && changed >= 1);
        // 11 absence de fuite
        boolean noLeak = true; Seg05.Model m2 = Seg09.restore(W, sn, 1); V.sealed = true; try { z.revise(m2, 13, z.detect(m2, new Random(14), 30), new HashSet<>()); } catch (IllegalStateException e) { noLeak = false; } boolean sealedThrows = false; try { V.affected(new int[] { 1, 2 }); } catch (IllegalStateException e) { sealedThrows = true; } boolean sealedOracle = false; try { V.oracleUnits(); } catch (IllegalStateException e) { sealedOracle = true; } V.sealed = false;
        check("absence de fuite : détection et révision sans accès à l'oracle ; accès scellé (affected, oracleUnits) lève une exception", noLeak && sealedThrows && sealedOracle);
        // 12 conditions complètes (courtes) : journaux, courbes, oracle installé en K4
        String all = ""; for (String c : Seg10.CONDS) all += Seg10.run(c, W, V, sn, 1, lex, 30, 40); System.out.print(all);
        int curves = 0; for (String l : all.split("\n")) if (l.startsWith("COURBE")) curves++;
        check("6 conditions K0–K4f exécutées ; courbes (" + curves + " points), coûts et réparations rapportés", curves == 6 * 3 && all.split("COND ").length == 7 && all.contains("COUT_COMPOSITION") && all.contains("COUT_REORGANISATION") && all.contains("DETECTION"));
        String k4 = all.substring(all.indexOf("COND K4 "), all.indexOf("COND K4f")); check("K4 : structure oracle installée (N1, N2, B1, B2, idiomes présents)", k4.contains("N1=true N2=true") && k4.contains("B1=true B2=true") && k4.contains("F0=true F1=true"));
        String k1 = all.substring(all.indexOf("COND K1 "), all.indexOf("COND K2 ")); check("K1 : dérive de l'opérateur nulle", k1.contains("derive_operateur=0.000"));
        System.out.println("TOTAL ok=" + ok + " echecs=" + ko); }
}
