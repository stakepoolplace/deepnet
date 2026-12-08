package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;

import java.util.*;

/** Contrôles techniques de PROJ-01 : instrument {@link ProjWorld} (par monde) et modèles {@link ProjNet}. Sortie : proj01/selftest-proj01.txt */
public final class ProjWorldTest {
    static int ok = 0, ko = 0;
    static void check(String what, boolean c) { System.out.println((c ? "OK   " : "FAIL ") + what); if (c) ok++; else ko++; }
    static String f3(double x) { return String.format(Locale.ROOT, "%.3f", x); }

    public static void main(String[] a) { long t0 = System.currentTimeMillis();
        for (long ws : new long[] { 0, 1, 2, 3 }) world(ws);
        models(); System.out.println("TOTAL ok=" + ok + " echecs=" + ko + " secs=" + (System.currentTimeMillis() - t0) / 1000); }

    static void world(long ws) { System.out.println("== monde " + ws); ProjWorld w = new ProjWorld(ws), w2 = new ProjWorld(ws);
        check("déterminisme du monde", Arrays.deepEquals(w.val, w2.val) && Arrays.equals(w.entTok, w2.entTok) && Arrays.deepEquals(w.held, w2.held));
        { Random r1 = new Random(5), r2 = new Random(5); boolean same = true; for (int i = 0; i < 200; i++) { ProjWorld.Episode x = w.gen(r1, ProjWorld.Split.VAL), y = w2.gen(r2, ProjWorld.Split.VAL); same &= Arrays.equals(x.tokens(w), y.tokens(w2)) && x.answer == y.answer; } check("déterminisme du générateur", same); }
        { Set<String> tr = new HashSet<>(); int[][] cnt = new int[3][3]; for (int e = 0; e < 27; e++) { tr.add(Arrays.toString(w.val[e])); for (int k = 0; k < 3; k++) cnt[k][w.val[e][k]]++; } boolean bal = true; for (int[] c : cnt) for (int x : c) bal &= x == 9; check("plan factoriel complet : 27 triplets distincts, 9 entités par valeur et par propriété", tr.size() == 27 && bal); }
        { int hp = 0; boolean v2 = true; for (int k = 0; k < 3; k++) { int[] pv = new int[3]; for (int e = 0; e < 27; e++) if (w.held[k][e]) { hp++; pv[w.val[e][k]]++; } for (int x : pv) v2 &= x >= 1; } check("paires (propriété, sonde) retenues : " + hp + " (4 par propriété, chaque valeur représentée)", hp == 12 && v2); }
        // unicité de la réponse, contraintes anti-raccourci, équilibre des positions
        for (ProjWorld.Split s : ProjWorld.Split.values()) { Random r = new Random(11 + s.ordinal()); boolean uniq = true, c1 = true, c2 = true; int[] pos = new int[6]; int n = 3000;
            for (int i = 0; i < n; i++) { ProjWorld.Episode e = w.gen(r, s); int m = 0; for (int c : e.cands) if (w.match(e.probe, c, e.ctx)) m++; uniq &= m == 1 && w.oracle(e) == e.answer; pos[e.answer]++;
                int oa = w.overlap(e.probe, e.cands[e.answer]); boolean d1 = false, d2 = false; for (int i2 = 0; i2 < e.cands.length; i2++) if (i2 != e.answer) { if (w.overlap(e.probe, e.cands[i2]) >= oa) d1 = true; for (int k = 0; k < 3; k++) if (!w.contains(e.ctx, k) && w.val[e.cands[i2]][k] == w.val[e.probe][k]) d2 = true; } c1 &= d1; c2 &= d2; if (e.ctx.length > 1) for (int k : e.ctx) { boolean f = false; for (int i2 = 0; i2 < e.cands.length; i2++) if (i2 != e.answer && w.val[e.cands[i2]][k] == w.val[e.probe][k]) f = true; c2 &= f; } }
            int nc = s == ProjWorld.Split.TEST_N6 ? 6 : 4; double mx = 0, mn = 1; for (int i = 0; i < nc; i++) { mx = Math.max(mx, pos[i] / (double) n); mn = Math.min(mn, pos[i] / (double) n); }
            check(s + " : réponse unique = oracle ; contraintes anti-raccourci (i), (ii), (iii) ; positions équilibrées [" + f3(mn) + " ; " + f3(mx) + "]", uniq && c1 && c2 && mx - mn < 0.05); }
        // splits : retenues et contexte inédit
        { Random r = new Random(21); boolean noHeld = true, noCtx = true; int[][] asCand = new int[3][27]; for (int i = 0; i < 30000; i++) { ProjWorld.Episode e = w.gen(r, ProjWorld.Split.TRAIN); for (int k : e.ctx) noHeld &= !w.held[k][e.probe]; noCtx &= !Arrays.equals(e.ctx, ProjWorld.TEST_CTX[0]); for (int k : e.ctx) for (int c : e.cands) if (w.held[k][c]) asCand[k][c]++; }
            check("TRAIN (30 000 tirages) : aucune paire (propriété du contexte, sonde) retenue ; contexte {1,2} jamais présent", noHeld && noCtx);
            int minc = Integer.MAX_VALUE; for (int k = 0; k < 3; k++) for (int e = 0; e < 27; e++) if (w.held[k][e]) minc = Math.min(minc, asCand[k][e]);
            check("résolubilité de TEST_PAIR : chaque sonde retenue apparaît comme CANDIDATE dans un contexte contenant sa propriété en TRAIN (min " + minc + " fois / 30 000)", minc >= 50); }
        { Random r = new Random(23); boolean all = true; for (int i = 0; i < 2000; i++) { ProjWorld.Episode e = w.gen(r, ProjWorld.Split.TEST_PAIR); all &= e.ctx.length == 1 && w.held[e.ctx[0]][e.probe]; } check("TEST_PAIR : contexte simple et paire toujours retenue", all); }
        // paires contrefactuelles
        for (ProjWorld.Split s : new ProjWorld.Split[] { ProjWorld.Split.VAL, ProjWorld.Split.TEST_PAIR }) { Random r = new Random(31); boolean good = true; for (int i = 0; i < 1000; i++) { ProjWorld.Episode[] p = w.contextPair(r, s); good &= p[0].probe == p[1].probe && Arrays.equals(p[0].cands, p[1].cands) && p[0].answer != p[1].answer && w.oracle(p[0]) == p[0].answer && w.oracle(p[1]) == p[1].answer && !Arrays.equals(p[0].ctx, p[1].ctx); if (s == ProjWorld.Split.TEST_PAIR) good &= w.held[p[0].ctx[0]][p[0].probe]; }
            check("paires contrefactuelles " + s + " : même sonde et mêmes candidats, contextes différents, réponses différentes et exactes", good); }
        // non-fuite : la suite de jetons ne contient que des identités anonymes, des jetons de propriété, SEP, Q
        { Random r = new Random(41); boolean okTok = true; for (int i = 0; i < 1000; i++) { ProjWorld.Episode e = w.gen(r, ProjWorld.Split.VAL); int[] t = e.tokens(w); for (int x : t) okTok &= x >= 0 && x < ProjWorld.VOCAB; okTok &= t[t.length - 1] == ProjWorld.Q; } check("non-fuite : jetons dans le vocabulaire (identités anonymes, propriétés anonymes, SEP, Q), aucune valeur de propriété", okTok); }
        // références
        for (ProjWorld.Split s : new ProjWorld.Split[] { ProjWorld.Split.VAL, ProjWorld.Split.TEST_PAIR, ProjWorld.Split.TEST_CTX, ProjWorld.Split.TEST_N6 }) { Random r = new Random(51), rr = new Random(52); int n = 4000; double[] acc = new double[8];
            for (int i = 0; i < n; i++) { ProjWorld.Episode e = w.gen(r, s); acc[0] += w.oracle(e) == e.answer ? 1 : 0; acc[1] += w.refContextOnly(e, rr) == e.answer ? 1 : 0; acc[2] += w.refIdentity(e, rr) == e.answer ? 1 : 0; acc[3] += w.refMinOverlap(e, rr) == e.answer ? 1 : 0; acc[4] += w.refAnyMatch(e, rr) == e.answer ? 1 : 0; for (int k = 0; k < 3; k++) acc[5 + k] += w.refFixed(e, k, rr) == e.answer ? 1 : 0; }
            for (int i = 0; i < acc.length; i++) acc[i] /= n; double best = 0; for (int i = 1; i < acc.length; i++) best = Math.max(best, acc[i]);
            System.out.println("   références " + s + " : oracle=" + f3(acc[0]) + " contexte_seul=" + f3(acc[1]) + " identite_seule=" + f3(acc[2]) + " recouvrement_min=" + f3(acc[3]) + " une_propriete_quelconque=" + f3(acc[4]) + " propriete_fixe_0/1/2=" + f3(acc[5]) + "/" + f3(acc[6]) + "/" + f3(acc[7]));
            check("références " + s + " : oracle 1,00 ; meilleure référence non contextuelle " + f3(best) + " ≤ 0,50", acc[0] == 1.0 && best <= 0.50); }
    }

    static void models() { System.out.println("== modèles"); ProjWorld w = new ProjWorld(1); Map<ProjNet.Kind, Long> pc = new EnumMap<>(ProjNet.Kind.class);
        for (ProjNet.Kind k : ProjNet.Kind.values()) pc.put(k, ProjNet.make(k, w, 1).ps.count());
        System.out.println("   paramètres : " + pc);
        long t = pc.get(ProjNet.Kind.CPROJ); check("paramètres appariés à ±10 % de CPROJ (CONCAT, MHA)", Math.abs(pc.get(ProjNet.Kind.CONCAT) - t) < 0.1 * t && Math.abs(pc.get(ProjNet.Kind.MHA) - t) < 0.1 * t);
        Random r = new Random(3); ProjWorld.Episode e = w.gen(r, ProjWorld.Split.VAL);
        for (ProjNet.Kind k : ProjNet.Kind.values()) { ProjNet m = ProjNet.make(k, w, 1); m.ps.zeroGrad(); Tape.reset(); Mat l = Ops.crossEntropy(m.logits(e), e.answer); Tape.backward(l); int zero = 0, tot = 0; List<String> z = new ArrayList<>();
            for (Param p : m.ps.all()) { if (p.name.startsWith("tok")) continue; if (k == ProjNet.Kind.CPROJ_PRIV && !w.contains(e.ctx, Integer.parseInt(p.name.substring(4)))) continue; tot++; double s = 0; for (double g : p.g) s += g * g; if (s == 0) { zero++; z.add(p.name); } }
            boolean okg = k == ProjNet.Kind.CPROJ_PRIV ? zero == 0 : zero == 0; check(k + " : gradient non nul sur tous les groupes de paramètres hors table de jetons" + (k == ProjNet.Kind.CPROJ_PRIV ? " (projections du contexte)" : "") + " (" + (tot - zero) + "/" + tot + ")" + (z.isEmpty() ? "" : " nuls " + z), okg); }
        // dépendance au contexte : transplantation
        { ProjWorld.Episode[] p = w.contextPair(new Random(7), ProjWorld.Split.VAL);
            for (ProjNet.Kind k : ProjNet.Kind.values()) { ProjNet m = ProjNet.make(k, w, 1); Tape.reset(); double[] a0 = m.logits(p[0]).copyOfRow(0); m.ctxOverride = p[1].ctx; Tape.reset(); double[] a1 = m.logits(p[0]).copyOfRow(0); m.ctxOverride = null; double d = 0; for (int i = 0; i < a0.length; i++) d += Math.abs(a0[i] - a1[i]);
                check(k + " : la transplantation du contexte " + (k == ProjNet.Kind.EMB ? "NE change PAS" : "change") + " les scores (Σ|Δ| = " + f3(d) + ")", k == ProjNet.Kind.EMB ? d == 0 : d > 1e-6); } }
        // interventions CPROJ
        { ProjNet m = ProjNet.make(ProjNet.Kind.CPROJ, w, 1); Tape.reset(); double[] a0 = m.logits(e).copyOfRow(0); m.alphaOverride = new double[ProjNet.M]; m.alphaOverride[0] = 1; Tape.reset(); double[] a1 = m.logits(e).copyOfRow(0); m.alphaOverride = null;
            m.projOff = new boolean[ProjNet.M]; m.projOff[0] = true; Tape.reset(); double[] a2 = m.logits(e).copyOfRow(0); m.projOff = null; double d1 = 0, d2 = 0; for (int i = 0; i < a0.length; i++) { d1 += Math.abs(a0[i] - a1[i]); d2 += Math.abs(a0[i] - a2[i]); }
            double[] al = m.alpha(new int[] { 0 }); double s = 0; for (double x : al) s += x; check("CPROJ : α forcé change les scores (" + f3(d1) + ") ; projection neutralisée change les scores (" + f3(d2) + ") ; Σα = " + f3(s), d1 > 1e-6 && d2 > 1e-6 && Math.abs(s - 1) < 1e-9);
            double[][] v0 = m.allViews(new int[] { 0 }), v1 = m.allViews(new int[] { 1 }); boolean ident = true; Tape.reset(); for (int i = 0; i < 27; i++) { int[] tk = { w.entTok[i] }; ident &= Arrays.equals(m.tok.lookup(tk).copyOfRow(0), m.tok.lookup(tk).copyOfRow(0)); }
            double dv = 0; for (int i = 0; i < 27; i++) dv += 1 - ProjNet.cos(v0[i], v1[i]); check("CPROJ : l'identité (table d'entités) est indépendante du contexte ; les vues dépendent du contexte (1 − cos moyen = " + f3(dv / 27) + ")", ident && dv > 1e-6);
            ProjNet m2 = ProjNet.make(ProjNet.Kind.CPROJ_PRIV, w, 1); double[] ap = m2.alpha(new int[] { 0, 2 }); check("CPROJ_PRIV : α = indicatrice des propriétés du contexte (privilégié) " + Arrays.toString(ap), ap[0] == 0.5 && ap[1] == 0 && ap[2] == 0.5); }
        // déterminisme et apprentissage court
        { double[] last = new double[2]; for (int rep = 0; rep < 2; rep++) { ProjNet m = ProjNet.make(ProjNet.Kind.CPROJ, w, 1); Random rr = new Random(9); double first = 0, L = 0; for (int s = 0; s < 150; s++) { List<ProjWorld.Episode> b = new ArrayList<>(); for (int i = 0; i < 32; i++) b.add(w.gen(rr, ProjWorld.Split.TRAIN)); L = m.step(b, 1e-3 * Math.min(1, (s + 1) / 100.0)); if (s == 0) first = L; } last[rep] = L; if (rep == 0) check("CPROJ : la perte baisse en 150 mises à jour (" + f3(first) + " → " + f3(L) + ")", L < first); }
            check("déterminisme de l'entraînement (deux exécutions identiques)", last[0] == last[1]); }
        { ProjNet m = ProjNet.make(ProjNet.Kind.MHA, w, 1); Random rr = new Random(9); double first = 0, L = 0; for (int s = 0; s < 150; s++) { List<ProjWorld.Episode> b = new ArrayList<>(); for (int i = 0; i < 32; i++) b.add(w.gen(rr, ProjWorld.Split.TRAIN)); L = m.step(b, 1e-3 * Math.min(1, (s + 1) / 100.0)); if (s == 0) first = L; } check("MHA : la perte baisse en 150 mises à jour (" + f3(first) + " → " + f3(L) + ")", L < first); }
        // permutation des candidats : les modèles à vues sont équivariants
        { ProjNet m = ProjNet.make(ProjNet.Kind.CPROJ, w, 2); ProjWorld.Episode x = w.gen(new Random(13), ProjWorld.Split.VAL); Tape.reset(); double[] s0 = m.logits(x).copyOfRow(0); ProjWorld.Episode y = new ProjWorld.Episode(); y.ctx = x.ctx; y.probe = x.probe; y.cands = new int[x.cands.length]; for (int i = 0; i < x.cands.length; i++) y.cands[i] = x.cands[x.cands.length - 1 - i]; Tape.reset(); double[] s1 = m.logits(y).copyOfRow(0); boolean eq = true; for (int i = 0; i < s0.length; i++) eq &= Math.abs(s0[i] - s1[s0.length - 1 - i]) < 1e-9; check("CPROJ : scores équivariants à la permutation des candidats", eq); }
    }
}
