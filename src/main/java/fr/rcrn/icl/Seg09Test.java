package fr.rcrn.icl;

import java.util.*;

/** Contrôles techniques de l'instrument CONS-UNIT2 (Seg09). */
public final class Seg09Test {
    static int ok = 0, ko = 0;
    static void check(String n, boolean c) { System.out.println((c ? "OK   " : "FAIL ") + n); if (c) ok++; else ko++; }
    static boolean[] ALL = { true, true, true, true };
    static String f3(double x) { return String.format(Locale.US, "%.3f", x); }
    public static void main(String[] a) { long lex = Long.parseLong(a.length > 0 ? a[0] : "31"); Seg05 W = new Seg05(lex);
        Seg09.World V = new Seg09.World(W, lex * 11 + 1, ALL), V2 = new Seg09.World(W, lex * 11 + 1, ALL); System.out.println("MONDE " + V.describe());
        // 1 déterminisme
        boolean det = V.describe().equals(V2.describe()); Random r1 = new Random(4), r2 = new Random(4); for (int i = 0; i < 100; i++) det &= Arrays.equals(V.trainStream(r1).L, V2.trainStream(r2).L);
        check("déterminisme : même graine → même monde changé et mêmes flux", det);
        // 2 équivalence au monde de base (aucun type actif)
        Seg09.World V0 = new Seg09.World(W, lex * 11 + 1, new boolean[4]); Random rb = new Random(5); int eq = 0, n = 400; for (int i = 0; i < n; i++) { int[] L = Seg05.letters(W.trainable(W.w.gen(rb, 0, 1, 5))); int x0 = rb.nextInt(6); if (V0.exec(x0, L, 0, L.length) == W.exec(x0, L, 0, L.length)) eq++; }
        check("sans changement, l'exécuteur de W' égale Seg05.exec sur flux complets (" + eq + "/" + n + ")", eq == n);
        // 3 vérité du générateur + 4 événement unique
        boolean truth = true, single = true; int[] diff = new int[5]; Random rg = new Random(6); for (int t = 0; t < 5; t++) for (int i = 0; i < 300; i++) { Seg09.World.Stream s = V.stream(rg, 2, 4, t); if (s.intended != V.exec(0, s.L, 0, s.L.length)) truth = false; if (t < 4 ? !s.ev.equals(Collections.singleton(t)) : !s.ev.isEmpty()) single = false; if (V.exec(0, s.L, 0, s.L.length) != W.exec(0, s.L, 0, s.L.length)) diff[t]++; }
        check("vérité du générateur : composition prévue = exécution de W' (5 × 300 flux)", truth);
        check("flux forcés : exactement l'événement demandé ; « aucun » sans événement", single);
        // 5 chaînes distinctes ; taux de flux ambigus rejetés
        Set<String> dist = new HashSet<>(); boolean pf = true; for (Seg09.Code c : V.inv) pf &= dist.add(Arrays.toString(c.s)); double rej = V.rejected / (double) Math.max(1, V.rejected + V.accepted);
        check("inventaire de W' à chaînes distinctes ; flux ambigus (découpage le plus long ≠ prévu) rejetés : " + f3(rej) + " (< 0,30)", pf && rej < 0.30);
        // 6 changements non triviaux
        check("changements non triviaux : réponse de W' ≠ monde de base sur ≥ 30 % des flux de chaque type (a " + diff[0] + ", b " + diff[1] + ", c " + diff[2] + ", d " + diff[3] + " /300) ; aucun : " + diff[4] + "/300",
            diff[0] >= 90 && diff[1] >= 90 && diff[2] >= 90 && diff[3] >= 90 && diff[4] == 0);
        // 7 propriétés structurelles
        int[] pat = new int[6]; Random rp = new Random(7); for (int i = 0; i < 2000; i++) { Seg09.World.Stream s = V.stream(rp, 1, 4, -1); for (int k = 0; k < s.seq.size(); k++) { Seg09.Code c = s.seq.get(k); boolean nx1 = k + 1 < s.seq.size() && s.seq.get(k + 1) == V.N2, nx2 = k + 1 < s.seq.size() && s.seq.get(k + 1) == V.B2, pv1 = k > 0 && s.seq.get(k - 1) == V.N1, pv2 = k > 0 && s.seq.get(k - 1) == V.B1;
                if (c == V.N1) pat[nx1 ? 1 : 0]++; if (c == V.N2 && !pv1) pat[2]++; if (c == V.B1) pat[nx2 ? 4 : 3]++; if (c == V.B2 && !pv2) pat[5]++; } }
        check("structure : B1∘B2 = ancien effet de mB ; F ≠ e(c1)∘e(c2) ; eD' ≠ eD ; cA, cB hors de l'inventaire ; N1, N2, B1, B2 seuls et adjacents (" + Arrays.toString(pat) + ")",
            AbsWorld.COMP[V.B1.eff][V.B2.eff] == W.w.lex.effect[V.mB] && V.F.eff != AbsWorld.COMP[W.w.lex.effect[V.mC1]][W.w.lex.effect[V.mC2]] && V.eD2 != W.w.lex.effect[V.mD] && !V.idx.containsKey(Arrays.toString(V.cA)) && !V.idx.containsKey(Arrays.toString(V.cB)) && Arrays.stream(pat).allMatch(x -> x > 20));
        // 8 résolubilité : une bibliothèque oracle d'unités à effet FIXE (sans contexte) résout W' exactement
        Seg05.Lib lib = new Seg05.Lib(); for (int[] s : V.oracleUnits()) lib.add(s, "oracle"); boolean solv = true; Random rs = new Random(8); for (int t = 0; t < 5; t++) for (int i = 0; i < 300; i++) { Seg09.World.Stream s = V.stream(rs, 2, 4, t); int x0 = rs.nextInt(6); int st = x0; for (int u : lib.parse(s.L, 0, s.L.length, null, -1)) { int[] us = lib.seq.get(u); st = AbsWorld.COMP[st][V.exec(0, us, 0, us.length)]; } if (st != V.exec(x0, s.L, 0, s.L.length)) solv = false; }
        check("résolubilité : bibliothèque oracle (inventaire de W' + paires S·cD) à effets fixes = exécution de W' (5 × 300 flux)", solv);
        // 9 sans oracle, l'ancienne bibliothèque de mots ne résout pas W' : unités « mots de base » à effets fixes
        Seg05.Lib old = new Seg05.Lib(); for (int ci = 0; ci < W.w.lex.code.size(); ci++) if (W.w.lex.motifOfCode.get(ci) >= 0) old.add(W.w.lex.code.get(ci), "base"); int[] okOld = new int[5]; Random ro = new Random(9);
        for (int t = 0; t < 5; t++) for (int i = 0; i < 300; i++) { Seg09.World.Stream s = V.stream(ro, 2, 4, t); int x0 = ro.nextInt(6); int st = x0; for (int u : old.parse(s.L, 0, s.L.length, null, -1)) { int[] us = old.seq.get(u); st = AbsWorld.COMP[st][V.exec(0, us, 0, us.length)]; } if (st == V.exec(x0, s.L, 0, s.L.length)) okOld[t]++; }
        check("bibliothèque de base à effets réajustés (meilleure adaptation sans réorganisation, symbolique) : échoue sur a–d, réussit sur « aucun » " + Arrays.toString(okOld) + "/300", okOld[0] < 270 && okOld[1] < 270 && okOld[2] < 270 && okOld[3] < 270 && okOld[4] == 300);
        // 10 mondes à un seul type
        boolean one = true; for (int t = 0; t < 4; t++) { boolean[] on = new boolean[4]; on[t] = true; Seg09.World Vt = new Seg09.World(W, lex * 11 + 1, on); try { Vt.stream(new Random(1), 2, 4, (t + 1) % 4); one = false; } catch (IllegalArgumentException e) { } Seg09.World.Stream s = Vt.stream(new Random(2), 2, 4, t); if (!s.ev.equals(Collections.singleton(t))) one = false; }
        check("mondes à un seul type : construits ; type inactif refusé", one);
        // modèle (construction courte)
        Seg05.Model m = new Seg08(W).build(1, lex, 600, 60); Seg09 z = new Seg09(W, V);
        // 11 instantané / restauration
        Seg09.Snap sn = Seg09.snap(m); Seg05.Model m2 = Seg09.restore(W, sn, 1); boolean same = true; Random rq = new Random(10); for (int i = 0; i < 40; i++) { Seg09.World.Stream s = V.stream(rq, 1, 4, -1); int x0 = rq.nextInt(6); if (m.predict(x0, s.L, 0, s.L.length, null) != m2.predict(x0, s.L, 0, s.L.length, null)) same = false; }
        double[] u0 = m.U.E.v.clone(); new Seg09(W, V).adapt(m2, 5, new Random(11), 3000, null, null); same &= Arrays.equals(u0, m.U.E.v) && !Arrays.equals(u0, m2.U.E.v);
        check("instantané : copie restaurée identique ; entraîner la copie ne touche pas l'original", same);
        // 12 partition affectées / non affectées
        int na = 0, nu = 0; for (int u : z.activeSet(m)) if (V.affected(m.lib.seq.get(u))) na++; else nu++; check("unités affectées (" + na + ") et non affectées (" + nu + ") toutes deux présentes", na > 0 && nu > 0);
        // 13 absence de fuite : détection et révision fonctionnent avec la liste oracle scellée
        boolean noLeak = true; V.sealed = true; try { z.detect(m2, new Random(12), 30); z.revise(m2, 13, z.detect(m2, new Random(14), 30), new HashSet<>()); z.revise(m2, 15, null, new HashSet<>()); } catch (IllegalStateException e) { noLeak = false; } boolean sealedThrows = false; try { V.affected(new int[] { 1, 2 }); } catch (IllegalStateException e) { sealedThrows = true; } V.sealed = false;
        check("absence de fuite : détection/révision locale et globale sans accès à la liste oracle (scellée) ; l'accès scellé lève une exception", noLeak && sealedThrows);
        // 14 exécution d'une condition complète (courte)
        String out = Seg09.run("C4", W, V, sn, 1, lex, 20, true); System.out.print(out); check("condition C4 (courte) exécutée ; journal complet", out.contains("EXACTITUDE_PAR_TYPE") && out.contains("REPARATION_STRUCTURELLE") && out.contains("DETECTION"));
        System.out.println("TOTAL ok=" + ok + " echecs=" + ko); }
}
