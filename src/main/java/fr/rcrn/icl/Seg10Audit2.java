package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — CONS-UNIT2 v2 : AUDIT post hoc des décisions (complément de {@link Seg10Audit}). Ronde 1 du pilote (état commun à K2/K3 et aux trois budgets), mêmes graines.
 * (A) décomposition de l'utilité d'abandon (flux sans événement / avec événement ; occurrences cohérentes / incohérentes) ;
 * (B) comptes de paires AVANT abandon (la fusion nécessaire aurait-elle été proposée sans l'abandon préalable ?) ;
 * (C) révision contrefactuelle sans l'étape d'abandon (fusions/subdivisions produites) ;
 * (D) oracle de proposition sous le mécanisme : unités correctes injectées comme candidates (créées) au départ de K3/K2 B300, puis mécanisme inchangé sur 3 rondes ;
 *     survie de chaque unité injectée et exactitude finale par type (évaluation identique au pilote).
 * Seg10 n'est pas modifié. usage : Seg10Audit2 <lex> <init>
 */
public final class Seg10Audit2 {
    static String f3(double x) { return String.format(Locale.US, "%.3f", x); }

    public static void main(String[] a) { long t0 = System.currentTimeMillis(); long lex = Long.parseLong(a[0]), init = Long.parseLong(a[1]); long seed = lex * 1000 + init * 10;
        Seg05 W = new Seg05(lex); Seg10.World V = new Seg10.World(W, lex * 11 + init, new boolean[] { true, true, true, true }); Seg10Audit A = new Seg10Audit(W, V, lex, init); StringBuilder o = A.out;
        Seg05.Model mb = new Seg08(W).build(init, lex, 3000, 60); Seg09.Snap base = Seg09.snap(mb); A.p("AUDIT2 lex=" + lex + " init=" + init + " | " + V.describe());
        Seg05.Model m = Seg09.restore(W, base, init); Seg10 z = new Seg10(W, V);
        V.sealed = true; Seg10Audit.Det d = A.detect(m, new Random(seed), 150); V.sealed = false;
        // (A) décomposition de l'utilité : réplique exacte de valSet(m, seed*7+1, 80) avec les événements
        { Random r = new Random(seed * 7 + 1); List<Seg05.Item> val = new ArrayList<>(); List<Boolean> evt = new ArrayList<>();
            for (int i = 0; i < 80; i++) { Seg10.World.Stream s = V.trainStream(r); Seg05.Item it = new Seg05.Item(); it.L = s.L; it.x0 = r.nextInt(6); it.from = 0; it.to = it.L.length; it.target = V.exec(it.x0, it.L, 0, it.L.length); val.add(it); evt.add(!s.ev.isEmpty()); }
            for (int i = 0; i < 80; i++) { Seg10.World.Stream s = V.trainStream(r); Seg05.Item it = new Seg05.Item(); it.L = s.L; int[] sp = m.span(it.L, r); it.from = sp[0]; it.to = sp[1]; it.x0 = r.nextInt(6); it.target = V.exec(it.x0, it.L, it.from, it.to); it.t2 = true; val.add(it); evt.add(!s.ev.isEmpty()); }
            double[][] uref = W.utilities(m, z.valSet(m, seed * 7 + 1, 80)); int n = val.size(); Map<Integer, double[]> dec = new TreeMap<>(); // [sansEv_coh, sansEv_incoh, ev_coh, ev_incoh, n_items...]
            double lossNo = 0, lossEv = 0; int nNo = 0, nEv = 0;
            for (int i = 0; i < n; i++) { Seg05.Item it = val.get(i); Tape.reset(); double b = m.lossOn(it.x0, it.L, it.from, it.to, it.target, null, -1).get(0, 0); if (evt.get(i)) { lossEv += b; nEv++; } else { lossNo += b; nNo++; }
                List<Integer> ends = new ArrayList<>(); int[] us = m.lib.parse(it.L, it.from, it.to, ends, -1); Map<Integer, Boolean> coh = new HashMap<>();
                for (int k = 0; k < us.length; k++) { if (m.lib.isLetter(us[k])) continue; int st = k == 0 ? it.from : ends.get(k - 1), en = ends.get(k); int[] s = m.lib.seq.get(us[k]); int pre = V.exec(it.x0, it.L, it.from, st), obs = V.exec(it.x0, it.L, it.from, en); boolean c = V.exec(pre, s, 0, s.length) == obs; coh.merge(us[k], c, Boolean::logicalAnd); }
                for (Map.Entry<Integer, Boolean> e : coh.entrySet()) { Tape.reset(); double w = m.lossOn(it.x0, it.L, it.from, it.to, it.target, null, e.getKey()).get(0, 0); double[] v = dec.computeIfAbsent(e.getKey(), q -> new double[8]); int c = (evt.get(i) ? 2 : 0) + (e.getValue() ? 0 : 1); v[c] += (w - b) / n; v[4 + c]++; } }
            A.p("PERTE_VAL_RONDE1 sans_evenement=" + f3(lossNo / Math.max(1, nNo)) + " (n=" + nNo + ") avec_evenement=" + f3(lossEv / Math.max(1, nEv)) + " (n=" + nEv + ")");
            for (Map.Entry<Integer, double[]> e : dec.entrySet()) { int x = e.getKey(); double[] v = e.getValue(); double tot = v[0] + v[1] + v[2] + v[3]; int[] s = m.lib.seq.get(x);
                A.p("UTILITE_DECOMP id=" + x + " s=" + Arrays.toString(s).replace(" ", "") + " cat=" + A.cat(s) + " signalee=" + d.flagged.contains(x) + " utilite=" + f3(tot) + " (ref=" + f3(uref[0][x] + uref[1][x]) + ") | sans_evt_coh=" + f3(v[0]) + " (n=" + (int) v[4] + ") sans_evt_incoh=" + f3(v[1]) + " (n=" + (int) v[5]
                    + ") evt_coh=" + f3(v[2]) + " (n=" + (int) v[6] + ") evt_incoh=" + f3(v[3]) + " (n=" + (int) v[7] + ")"); } }
        // (B) comptes de paires avant abandon (mêmes 300 flux que revise : Random(seed) au départ)
        { Random r = new Random(seed); Map<String, int[]> pc = new HashMap<>(); for (int i = 0; i < 300; i++) { int[] L = V.trainStream(r).L; int[] us = m.lib.parse(L, 0, L.length, null, -1); for (int k = 0; k + 1 < us.length; k++) { String key = us[k] + "," + us[k + 1]; int[] c = pc.computeIfAbsent(key, q -> new int[3]); c[0]++; c[1] = us[k]; c[2] = us[k + 1]; } }
            List<int[]> ps = new ArrayList<>(pc.values()); ps.sort((p, q) -> q[0] - p[0]); List<int[]> elig = new ArrayList<>(); for (int[] p : ps) { if (p[0] < 5) break; if (!(d.flagged.contains(p[1]) || d.flagged.contains(p[2]))) continue; if (m.lib.seq.get(p[1]).length + m.lib.seq.get(p[2]).length > 8) continue; elig.add(p); }
            Set<String> need = A.neededPairs(m); Map<String, Integer> cnt = new HashMap<>(); for (int[] p : ps) cnt.put(p[1] + "," + p[2], p[0]);
            int topCount = elig.size() >= 8 ? elig.get(7)[0] : 5; A.p("PAIRES_AVANT_ABANDON candidates=" + ps.size() + " eligibles(compte>=5, restriction, longueur<=8)=" + elig.size() + " compte_8e_eligible=" + topCount);
            for (String np : need) { String[] ab = np.split(","); int x = Integer.parseInt(ab[0]), y = Integer.parseInt(ab[1]); int c = cnt.getOrDefault(np, 0); int rk = -1; for (int i = 0; i < elig.size(); i++) if ((elig.get(i)[1] + "," + elig.get(i)[2]).equals(np)) rk = i + 1;
                boolean idi = A.isC1(m.lib.seq.get(x)) && A.isC2(m.lib.seq.get(y)); A.p("PAIRE_NECESSAIRE_AVANT_ABANDON type=" + (idi ? "IDIOME" : "PAIRE_CTX") + " paire=" + Arrays.toString(m.lib.seq.get(x)).replace(" ", "") + "+" + Arrays.toString(m.lib.seq.get(y)).replace(" ", "") + " compte=" + c + " rang_eligible=" + rk + " restriction_ok=" + (d.flagged.contains(x) || d.flagged.contains(y)) + " serait_fusionnee=" + (rk >= 1 && rk <= 8)); }
            for (int i = 0; i < Math.min(8, elig.size()); i++) { int[] p = elig.get(i); int[] s = Seg10Audit.concat(m.lib.seq.get(p[1]), m.lib.seq.get(p[2])); A.p("FUSION_ELIGIBLE_TOP rang=" + (i + 1) + " compte=" + p[0] + " fusion=" + Arrays.toString(s).replace(" ", "") + " cat=" + A.cat(s) + " coherente=" + coherent(A, V, s)); } }
        // (C) révision contrefactuelle sans abandon (copie de revise, étape d'abandon retirée)
        { Seg05.Model mc = Seg09.restore(W, base, init); Seg10 zc = new Seg10(W, V); V.sealed = true; Seg10Audit.Det dc = A.detect(mc, new Random(seed), 150); Set<Integer> created = new HashSet<>(); String sum = reviseNoAbandon(A, zc, mc, seed, dc.flagged, created); V.sealed = false;
            A.p("REVISION_SANS_ABANDON " + sum); for (int x : created) { int[] s = mc.lib.seq.get(x); A.p("CREE_SANS_ABANDON s=" + Arrays.toString(s).replace(" ", "") + " cat=" + A.cat(s) + " coherente=" + coherent(A, V, s)); } }
        // (D) oracle de proposition sous le mécanisme
        for (String cond : new String[] { "K3", "K2" }) for (int inj = 0; inj < 2; inj++) { Seg05.Model mm = Seg09.restore(W, base, init); Seg10 zz = new Seg10(W, V); zz.freezeOp = cond.equals("K2"); int libBefore = mm.lib.seq.size(); Set<Integer> created = new HashSet<>(); Map<Integer, String> injected = new LinkedHashMap<>();
            if (inj == 1) { List<int[]> cs = new ArrayList<>(); cs.add(V.N1.s); cs.add(V.N2.s); cs.add(V.B1.s); cs.add(V.B2.s); for (Seg09.Code f : V.F) cs.add(f.s); for (String ps : A.pairSet) cs.add(Arrays.stream(ps.substring(1, ps.length() - 1).split(", ")).mapToInt(Integer::parseInt).toArray());
                for (int[] s : cs) { Integer e = mm.lib.idx.get(Arrays.toString(s)); int id = e == null ? mm.lib.add(s, "oracle_proposition") : e; if (e != null) mm.lib.keep(e); created.add(id); injected.put(id, A.cat(s)); } }
            Random r = new Random(init * 7 + lex + 99); int done = 0; StringBuilder hist = new StringBuilder();
            for (int k = 0; k < 3; k++) { V.sealed = true; Seg10Audit.Det dk = A.detect(mm, new Random(seed + k), 150); Seg10Audit.Rev rv = new Seg10Audit.Rev(); A.revise(zz, mm, seed + k, dk.flagged, created, rv); V.sealed = false;
                hist.append(" | R").append(k + 1).append(" ").append(rv.sum); for (int x : injected.keySet()) if (rv.abandoned.contains(x)) hist.append(" [abandon injectee ").append(Arrays.toString(mm.lib.seq.get(x)).replace(" ", "")).append(" ").append(injected.get(x)).append(" utilite=").append(f3(rv.u[0][x] + rv.u[1][x])).append("]");
                Set<Integer> plastic = null; if (cond.equals("K2")) { plastic = new HashSet<>(dk.flagged); plastic.addAll(created); for (int u = libBefore; u < mm.lib.seq.size(); u++) plastic.add(u); }
                zz.adapt(mm, 100, r, 3000 + done, plastic); done += 100; }
            int alive = 0; for (int x : injected.keySet()) if (mm.lib.active.get(x)) alive++; StringBuilder acc = new StringBuilder(); String[] TN = { "a", "b", "c", "d", "aucun" }; for (int t = 0; t <= 4; t++) acc.append(" ").append(TN[t]).append("=").append(f3(zz.accType(mm, t == 4 ? Seg10.NONE : t, 200, 7200 + t)));
            A.p("ORACLE_PROPOSITION " + cond + "_B300 injection=" + (inj == 1) + " injectees=" + injected.size() + " survivantes_fin=" + alive + " | exactitude_finale" + acc + hist); }
        A.p("TOTAL_SECS " + (System.currentTimeMillis() - t0) / 1000); System.out.print(o); }

    /** la séquence a-t-elle un effet indépendant du contexte dans W″ (vérité, 200 flux d'évaluation) ? renvoie la fraction d'occurrences cohérentes dans des flux où elle apparaît comme sous-chaîne. */
    static String coherent(Seg10Audit A, Seg10.World V, int[] s) { Random r = new Random(99); int n = 0, ok = 0; long q = V.queries; for (int i = 0; i < 400; i++) { int[] L = V.trainStream(r).L; for (int st = 0; st + s.length <= L.length; st++) { boolean eq = true; for (int j = 0; j < s.length; j++) if (L[st + j] != s[j]) { eq = false; break; } if (!eq) continue; for (int x0 = 0; x0 < 6; x0++) { int pre = V.exec(x0, L, 0, st), obs = V.exec(x0, L, 0, st + s.length); n++; if (V.exec(pre, s, 0, s.length) == obs) ok++; } } } V.queries = q; return n == 0 ? "NA(0)" : f3(ok / (double) n) + "(" + n + ")"; }

    static String reviseNoAbandon(Seg10Audit A, Seg10 z, Seg05.Model m, long seed, Set<Integer> restrict, Set<Integer> created) { Random r = new Random(seed); int mg = 0, sp = 0, dm = 0;
        Map<String, int[]> pc = new HashMap<>(); for (int i = 0; i < 300; i++) { int[] L = A.V.trainStream(r).L; int[] us = m.lib.parse(L, 0, L.length, null, -1); for (int k = 0; k + 1 < us.length; k++) { String key = us[k] + "," + us[k + 1]; int[] c = pc.computeIfAbsent(key, q -> new int[3]); c[0]++; c[1] = us[k]; c[2] = us[k + 1]; } }
        List<int[]> ps = new ArrayList<>(pc.values()); ps.sort((p, q) -> q[0] - p[0]);
        for (int[] p : ps) { if (mg >= 8 || p[0] < 5) break; if (!(restrict.contains(p[1]) || restrict.contains(p[2]) || created.contains(p[1]) || created.contains(p[2]))) continue; int len = m.lib.seq.get(p[1]).length + m.lib.seq.get(p[2]).length; if (len > 8) continue; int[] s = Seg10Audit.concat(m.lib.seq.get(p[1]), m.lib.seq.get(p[2])); if (m.lib.idx.containsKey(Arrays.toString(s))) continue; created.add(m.lib.merge(p[1], p[2])); mg++; }
        Map<Integer, Map<Integer, int[]>> byPrev = new HashMap<>(); Map<Integer, int[]> cons = z.consistency(m, r, 200, byPrev); StringBuilder sub = new StringBuilder();
        for (Map.Entry<Integer, int[]> en : cons.entrySet()) { int x = en.getKey(); int[] c = en.getValue(); if (!restrict.contains(x)) continue; if (c[0] < 4 || c[1] < Math.max(1, c[0] / 4)) continue; sp++; int[] s = m.lib.seq.get(x); sub.append(" subdivise=").append(Arrays.toString(s).replace(" ", "")).append("(").append(c[1]).append("/").append(c[0]).append(")");
            for (int k = 1; k < s.length; k++) for (int[] h : new int[][] { Arrays.copyOfRange(s, 0, k), Arrays.copyOfRange(s, k, s.length) }) { if (h.length < 2) continue; Integer e = m.lib.idx.get(Arrays.toString(h)); if (e == null) created.add(m.lib.add(h, "subdivision")); else m.lib.keep(e); }
            Set<Integer> good = new HashSet<>(); for (Map.Entry<Integer, int[]> pe : byPrev.get(x).entrySet()) if (pe.getValue()[1] == 0) good.add(pe.getKey()); if (!good.isEmpty() && good.size() < byPrev.get(x).size()) { m.lib.revise(x, good); dm++; } }
        return "fusions=" + mg + " subdivisions=" + sp + " domaines=" + dm + sub; }
}
