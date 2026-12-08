package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — CONS-UNIT2 v2 : AUDIT post hoc des décisions de réorganisation (K2/K3) du pilote gelé. Aucun changement de Seg10 (gelé).
 * Rejoue de façon déterministe, à partir des mêmes graines que le pilote : construction, détection et révision de la ronde 1 (commune à K2/K3 et aux trois budgets),
 * puis les rondes 2–3 pour le budget 300 (K2 et K3 ; 100 maj. d'adaptation par ronde, comme le pilote). La reproduction est vérifiée (détection et résumé de révision).
 * Vérité (évaluation seulement) : inventaire de W″ et paires de contexte (bibliothèque oracle), cohérence symbolique par occurrence.
 * Sépare (a) PROPOSITION (l'opération correcte figure-t-elle parmi les candidates ?) et (b) RECONNAISSANCE (injectée, est-elle choisie ? appliquée, le critère la juge-t-il meilleure ?).
 * usage : Seg10Audit <lex> <init>
 */
public final class Seg10Audit {
    static String f3(double x) { return String.format(Locale.US, "%.3f", x); }
    static String key(int[] s) { return Arrays.toString(s); }
    final Seg05 W; final Seg10.World V; final long lex, init; final Set<String> wSet = new HashSet<>(), pairSet = new HashSet<>(); final StringBuilder out = new StringBuilder();
    Seg10Audit(Seg05 W, Seg10.World V, long lex, long init) { this.W = W; this.V = V; this.lex = lex; this.init = init; for (Seg09.Code c : V.inv) wSet.add(key(c.s)); for (int[] p : V.oracleUnits()) if (!wSet.contains(key(p))) pairSet.add(key(p)); }
    void p(String s) { out.append(s).append('\n'); }

    // ---------------- vérité
    boolean valid(int[] s) { return wSet.contains(key(s)) || pairSet.contains(key(s)); }
    Seg09.Code code(int[] s) { Integer k = V.idx.get(key(s)); return k == null ? null : V.inv.get(k); }
    int motif(int[] s) { Seg09.Code c = code(s); return c == null ? -1 : c.mid; }
    boolean isC1(int[] s) { for (int i = 0; i < Seg10.NI; i++) if (Arrays.equals(s, V.c1[i])) return true; return false; }
    boolean isC2(int[] s) { for (int i = 0; i < Seg10.NI; i++) if (Arrays.equals(s, V.c2[i])) return true; return false; }
    String cat(int[] s) { String k = key(s); if (pairSet.contains(k)) return "PAIRE_CTX"; if (!wSet.contains(k)) return "INVALIDE"; Seg09.Code c = code(s);
        if (V.dIndex(c.mid) >= 0) return "CONTEXTUELLE"; if (isC1(s) || isC2(s)) return "COMPOSANT_IDIOME"; if (c == V.N1 || c == V.N2 || c == V.B1 || c == V.B2) return "NOUVELLE"; if (V.isF(c)) return "IDIOME"; return "STABLE"; }
    boolean parentA(int[] s) { for (int ci : W.w.lex.variants.get(V.mA)) if (Arrays.equals(s, W.w.lex.code.get(ci))) return true; return false; }
    boolean parentB(int[] s) { for (int ci : W.w.lex.variants.get(V.mB)) if (Arrays.equals(s, W.w.lex.code.get(ci))) return true; return false; }

    // ---------------- occurrences (cohérence symbolique, exactitude du modèle, cause des incohérences)
    static final String[] CAUSE = { "CONTEXTE", "IDIOME", "INVALIDE", "FRONTIERE" };
    static final class Occ { int n, sym, mod, repr, aucun; int[] cause = new int[4]; }
    Map<Integer, Occ> occStats(Seg05.Model m, long seed, int n) { Map<Integer, Occ> res = new HashMap<>(); Random r = new Random(seed), rb = new Random(seed + 1); long q = V.queries;
        for (int i = 0; i < n; i++) { int[] L = V.trainStream(r).L; List<Integer> ends = new ArrayList<>(); int[] u = m.lib.parse(L, 0, L.length, ends, -1); int x0 = r.nextInt(6);
            for (int k = 0; k < u.length; k++) { if (m.lib.isLetter(u[k])) continue; int st = k == 0 ? 0 : ends.get(k - 1), en = ends.get(k); int[] s = m.lib.seq.get(u[k]); int pre = V.exec(x0, L, 0, st), obs = V.exec(x0, L, 0, en);
                boolean sym = V.exec(pre, s, 0, s.length) == obs, mod = m.predict(pre, L, st, en, rb) == obs; Occ o = res.computeIfAbsent(u[k], z -> new Occ()); o.n++; if (sym) o.sym++; if (mod) o.mod++;
                if (sym && !mod) o.repr++;
                if (!sym) { int[] prevS = k > 0 ? m.lib.seq.get(u[k - 1]) : null; int prevMid = prevS == null ? -1 : motif(prevS); int c;
                    if (!wSet.contains(key(s))) c = 2; else if (V.dIndex(code(s).mid) >= 0 && V.clsOf(prevMid) != 0) c = 0; else if (isC2(s) && prevS != null && isC1(prevS)) c = 1; else c = 3; o.cause[c]++; } } }
        Random ra = new Random(seed + 2); for (int i = 0; i < 200; i++) { int[] L = V.stream(ra, 2, 4, Seg10.NONE).L; for (int x : m.lib.parse(L, 0, L.length, null, -1)) if (!m.lib.isLetter(x)) res.computeIfAbsent(x, z -> new Occ()).aucun++; }
        V.queries = q; return res; }

    // ---------------- détection (copie exacte de Seg10.detect, avec scores)
    static final class Det { Set<Integer> flagged = new HashSet<>(), viaLacune = new HashSet<>(); Map<Integer, int[]> c = new HashMap<>(); }
    Det detect(Seg05.Model m, Random r, int nStreams) { Det d = new Det(); Map<String, int[]> lac = new HashMap<>(); Map<String, int[]> lacSeq = new HashMap<>(); Random rb = new Random(r.nextLong()); Map<Integer, int[]> c = d.c;
        for (int i = 0; i < nStreams; i++) { int[] L = V.trainStream(r).L; List<Integer> ends = new ArrayList<>(); int[] u = m.lib.parse(L, 0, L.length, ends, -1); int x0 = r.nextInt(6);
            for (int k = 0; k < u.length; k++) { int st = k == 0 ? 0 : ends.get(k - 1); int en = ends.get(k);
                if (m.lib.isLetter(u[k])) { int k2 = k; while (k2 + 1 < u.length && m.lib.isLetter(u[k2 + 1])) k2++; en = ends.get(k2); if (en - st >= 2) { int pre = V.exec(x0, L, 0, st), obs = V.exec(x0, L, 0, en); int pred = m.predict(pre, L, st, en, rb); int[] key = Arrays.copyOfRange(L, st, en); String ks = Arrays.toString(key); lacSeq.put(ks, key); int[] cc = lac.computeIfAbsent(ks, z -> new int[2]); cc[0]++; if (pred != obs) cc[1]++; } k = k2; continue; }
                int pre = V.exec(x0, L, 0, st), obs = V.exec(x0, L, 0, en); int pred = m.predict(pre, L, st, en, rb); int[] cc = c.computeIfAbsent(u[k], z -> new int[2]); cc[0]++; if (pred != obs) cc[1]++; } }
        for (Map.Entry<Integer, int[]> e : c.entrySet()) if (e.getValue()[0] >= 3 && e.getValue()[1] >= Math.max(1, (int) Math.ceil(0.25 * e.getValue()[0]))) d.flagged.add(e.getKey());
        for (Map.Entry<String, int[]> e : lac.entrySet()) { int[] v = e.getValue(); if (v[0] < 3 || v[1] < Math.max(1, (int) Math.ceil(0.25 * v[0]))) continue; int[] ls = lacSeq.get(e.getKey());
            for (int x = 0; x < m.lib.seq.size(); x++) { if (m.lib.isLetter(x) || !m.lib.active.get(x)) continue; int[] s = m.lib.seq.get(x); if (s.length <= ls.length) continue; if (Seg09.commonEdge(s, ls) >= 2) { if (d.flagged.add(x)) d.viaLacune.add(x); } } }
        return d; }

    // ---------------- révision (copie exacte de Seg10.revise, avec enregistrement)
    static final class Rev { double[][] u; Set<Integer> abandoned = new LinkedHashSet<>(), merged = new LinkedHashSet<>(), subdivided = new LinkedHashSet<>(), domains = new LinkedHashSet<>(), modified = new LinkedHashSet<>(); List<int[]> pairs = new ArrayList<>(); Map<Integer, int[]> cons; Set<Integer> activeAtSubdiv = new HashSet<>(); String sum; }
    String revise(Seg10 z, Seg05.Model m, long seed, Set<Integer> restrict, Set<Integer> created, Rev rv) { Random r = new Random(seed); int ab = 0, mg = 0, sp = 0, dm = 0, mod = 0;
        List<Seg05.Item> val = z.valSet(m, seed * 7 + 1, 80); double[][] u = W.utilities(m, val); rv.u = u;
        for (int x = 0; x < m.lib.seq.size(); x++) { if (m.lib.isLetter(x) || !m.lib.active.get(x) || (restrict != null && !restrict.contains(x))) continue; if (u[0][x] + u[1][x] <= 0) { m.lib.abandon(x); ab++; rv.abandoned.add(x); } }
        Map<String, int[]> pc = new HashMap<>(); for (int i = 0; i < 300; i++) { int[] L = V.trainStream(r).L; int[] us = m.lib.parse(L, 0, L.length, null, -1); for (int k = 0; k + 1 < us.length; k++) { String key = us[k] + "," + us[k + 1]; int[] c = pc.computeIfAbsent(key, zz -> new int[3]); c[0]++; c[1] = us[k]; c[2] = us[k + 1]; } }
        List<int[]> ps = new ArrayList<>(pc.values()); ps.sort((p, q) -> q[0] - p[0]); rv.pairs = ps;
        for (int[] p : ps) { if (mg >= 8 || p[0] < 5) break; if (restrict != null && !(restrict.contains(p[1]) || restrict.contains(p[2]) || created.contains(p[1]) || created.contains(p[2]))) continue; int len = m.lib.seq.get(p[1]).length + m.lib.seq.get(p[2]).length; if (len > 8) continue; int[] s = new int[len]; System.arraycopy(m.lib.seq.get(p[1]), 0, s, 0, m.lib.seq.get(p[1]).length); System.arraycopy(m.lib.seq.get(p[2]), 0, s, m.lib.seq.get(p[1]).length, m.lib.seq.get(p[2]).length); if (m.lib.idx.containsKey(Arrays.toString(s))) continue; int id = m.lib.merge(p[1], p[2]); created.add(id); rv.merged.add(id); mg++; }
        for (int x = 0; x < m.lib.seq.size(); x++) if (!m.lib.isLetter(x) && m.lib.active.get(x)) rv.activeAtSubdiv.add(x);
        Map<Integer, Map<Integer, int[]>> byPrev = new HashMap<>(); Map<Integer, int[]> cons = z.consistency(m, r, 200, byPrev); rv.cons = cons;
        for (Map.Entry<Integer, int[]> en : cons.entrySet()) { int x = en.getKey(); int[] c = en.getValue(); if (restrict != null && !restrict.contains(x)) continue; if (c[0] < 4 || c[1] < Math.max(1, c[0] / 4)) continue; sp++; rv.subdivided.add(x); int[] s = m.lib.seq.get(x);
            for (int k = 1; k < s.length; k++) for (int[] h : new int[][] { Arrays.copyOfRange(s, 0, k), Arrays.copyOfRange(s, k, s.length) }) { if (h.length < 2) continue; Integer e = m.lib.idx.get(Arrays.toString(h)); if (e == null) created.add(m.lib.add(h, "subdivision")); else m.lib.keep(e); }
            Set<Integer> good = new HashSet<>(); for (Map.Entry<Integer, int[]> pe : byPrev.get(x).entrySet()) if (pe.getValue()[1] == 0) good.add(pe.getKey()); if (!good.isEmpty() && good.size() < byPrev.get(x).size()) { m.lib.revise(x, good); dm++; rv.domains.add(x); } }
        Random rb = new Random(seed + 3); for (int x = 0; x < m.lib.seq.size(); x++) { if (m.lib.isLetter(x) || !m.lib.active.get(x) || (restrict != null && !restrict.contains(x))) continue; if (!z.isolatedCorrect(m, x, rb)) { Random ri = new Random(seed * 31 + x); for (int k = 0; k < Seg05.D; k++) m.U.E.v[x * Seg05.D + k] = ri.nextGaussian() * 0.1; mod++; rv.modified.add(x); } }
        rv.sum = "abandons=" + ab + " fusions=" + mg + " subdivisions=" + sp + " domaines=" + dm + " representations_modifiees=" + mod; return rv.sum; }

    // ---------------- AUC
    static double auc(List<double[]> sl) { int np = 0, nn = 0; for (double[] x : sl) if (x[1] > 0.5) np++; else nn++; if (np == 0 || nn == 0) return Double.NaN; double s = 0; for (double[] a : sl) if (a[1] > 0.5) for (double[] b : sl) if (b[1] <= 0.5) s += a[0] > b[0] ? 1 : a[0] == b[0] ? 0.5 : 0; return s / ((double) np * nn); }
    void scores(String crit, int round, List<double[]> sl) { for (double[] x : sl) p("SCORE crit=" + crit + " ronde=" + round + " score=" + f3(x[0]) + " label=" + (int) x[1]); p("AUC crit=" + crit + " ronde=" + round + " auc=" + f3(auc(sl)) + " n_pos=" + sl.stream().filter(x -> x[1] > 0.5).count() + " n_neg=" + sl.stream().filter(x -> x[1] <= 0.5).count()); }

    double meanLoss(Seg05.Model m, List<Seg05.Item> val) { double s = 0; for (Seg05.Item it : val) { Tape.reset(); s += m.lossOn(it.x0, it.L, it.from, it.to, it.target, null, -1).get(0, 0); } return s / val.size(); }
    double symIncons(Seg05.Model m, long seed) { Map<Integer, Occ> o = occStatsSym(m, seed, 300); int n = 0, bad = 0; for (Occ x : o.values()) { n += x.n; bad += x.n - x.sym; } return bad / (double) Math.max(1, n); }
    /** cohérence symbolique seule (sans prédiction du modèle) : sur toutes les occurrences d'unités non-lettres ET des segments de lettres en repli. */
    Map<Integer, Occ> occStatsSym(Seg05.Model m, long seed, int n) { Map<Integer, Occ> res = new HashMap<>(); Random r = new Random(seed); long q = V.queries;
        for (int i = 0; i < n; i++) { int[] L = V.trainStream(r).L; List<Integer> ends = new ArrayList<>(); int[] u = m.lib.parse(L, 0, L.length, ends, -1); int x0 = r.nextInt(6);
            for (int k = 0; k < u.length; k++) { int st = k == 0 ? 0 : ends.get(k - 1), en = ends.get(k); int[] s = m.lib.seq.get(u[k]); int pre = V.exec(x0, L, 0, st), obs = V.exec(x0, L, 0, en); Occ o = res.computeIfAbsent(u[k], zz -> new Occ()); o.n++; if (V.exec(pre, s, 0, s.length) == obs) o.sym++; } }
        V.queries = q; return res; }

    // ---------------- audit d'une ronde (état avant révision : m) ; renvoie la révision appliquée à m
    Rev auditRound(Seg10 z, Seg05.Model m, int k, Set<Integer> created, String tag) {
        Map<Integer, Occ> occ = occStats(m, 7770 + k, 400);
        double aucBefore = z.accType(m, Seg10.NONE, 100, 7600 + k);
        V.sealed = true; Det d = detect(m, new Random(lex * 1000 + init * 10 + k), 150); V.sealed = false; flaggedByRound.put(k, new HashSet<>(d.flagged));
        Rev rv = new Rev(); Set<Integer> activeBefore = z.activeSet(m); Map<Integer, Boolean> wasActive = new HashMap<>(); for (int x = 0; x < m.lib.seq.size(); x++) wasActive.put(x, m.lib.active.get(x));
        V.sealed = true; revise(z, m, lex * 1000 + init * 10 + k, d.flagged, created, rv); V.sealed = false;
        double aucAfter = z.accType(m, Seg10.NONE, 100, 7600 + k);
        p("RONDE " + tag + " k=" + (k + 1) + " revision " + rv.sum + " | exactitude_aucun avant=" + f3(aucBefore) + " apres_revision(sans adaptation)=" + f3(aucAfter));
        // unités
        int vAb = 0, vAbAucun = 0, invKept = 0, invTot = 0, valTot = 0;
        for (int x : activeBefore) { int[] s = m.lib.seq.get(x); Occ o = occ.getOrDefault(x, new Occ()); int[] dc = d.c.get(x); double err = dc == null ? 0 : dc[1] / (double) dc[0]; double util = rv.u[0][x] + rv.u[1][x];
            String dec = rv.abandoned.contains(x) ? "ABANDON" : "GARDE"; if (rv.subdivided.contains(x)) dec += "+SUBDIV"; if (rv.domains.contains(x)) dec += "+DOMAINE"; if (rv.modified.contains(x)) dec += "+REPR";
            boolean ok = valid(s); if (ok) valTot++; else invTot++; if (ok && rv.abandoned.contains(x)) { vAb++; if (o.aucun > 0) vAbAucun++; } if (!ok && m.lib.active.get(x)) invKept++;
            p("UNITE " + tag + " k=" + (k + 1) + " id=" + x + " s=" + key(s).replace(" ", "") + " cat=" + cat(s) + " valide=" + ok + " occ=" + o.n + " coherence_sym=" + f3(o.sym / (double) Math.max(1, o.n)) + " exact_modele=" + f3(o.mod / (double) Math.max(1, o.n))
                + " erreurs_repr=" + o.repr + " causes[ctx,idiome,invalide,frontiere]=" + Arrays.toString(o.cause) + " usage_aucun=" + o.aucun + " signalee=" + d.flagged.contains(x) + (d.viaLacune.contains(x) ? "(lacune)" : "") + " taux_erreur_detection=" + f3(err) + " utilite=" + f3(util) + " decision=" + dec); }
        p("BILAN_UNITES " + tag + " k=" + (k + 1) + " valides=" + valTot + " valides_abandonnees=" + vAb + " (dont utilisees_sur_flux_sans_evenement=" + vAbAucun + ") invalides=" + invTot + " invalides_conservees=" + invKept);
        // attribution : unités signalées et cause dominante de leurs erreurs ; unités structurellement fausses manquées
        int[] attr = new int[6]; String[] AN = { "REPRESENTATION_SEULE", "CONTEXTE", "IDIOME", "INVALIDE", "FRONTIERE", "AUCUNE_ERREUR_OBSERVEE" }; int missed = 0, structTot = 0;
        for (int x : activeBefore) { Occ o = occ.getOrDefault(x, new Occ()); boolean struct = o.sym < o.n || !valid(m.lib.seq.get(x)); if (struct) structTot++; if (struct && !d.flagged.contains(x)) missed++;
            if (!d.flagged.contains(x)) continue; int best = -1, bv = 0; for (int c = 0; c < 4; c++) if (o.cause[c] > bv) { bv = o.cause[c]; best = c; } if (o.repr > bv) { attr[0]++; } else if (best >= 0) attr[best + 1]++; else attr[5]++; }
        StringBuilder sa = new StringBuilder("ATTRIBUTION " + tag + " k=" + (k + 1) + " signalees=" + d.flagged.size() + " (via_lacune=" + d.viaLacune.size() + ") cause_dominante:"); for (int i = 0; i < 6; i++) sa.append(" ").append(AN[i]).append("=").append(attr[i]); sa.append(" | structurellement_fausses=").append(structTot).append(" manquees=").append(missed); p(sa.toString());
        // AUC : détection (taux d'erreur) vs structurellement faux ; utilité (−u) vs invalide ; subdivision (incohérence) vs parent à subdiviser ; fusion (compte) vs paire nécessaire
        List<double[]> sd = new ArrayList<>(), su = new ArrayList<>(), ss = new ArrayList<>(), sf = new ArrayList<>();
        for (int x : activeBefore) { Occ o = occ.getOrDefault(x, new Occ()); int[] dc = d.c.get(x); if (dc != null) sd.add(new double[] { dc[1] / (double) dc[0], (o.sym < o.n || !valid(m.lib.seq.get(x))) ? 1 : 0 });
            su.add(new double[] { -(rv.u[0][x] + rv.u[1][x]), valid(m.lib.seq.get(x)) ? 0 : 1 }); }
        for (Map.Entry<Integer, int[]> e : rv.cons.entrySet()) { int[] s = m.lib.seq.get(e.getKey()); ss.add(new double[] { e.getValue()[1] / (double) e.getValue()[0], (parentA(s) || parentB(s)) ? 1 : 0 }); }
        Set<String> needed = neededPairs(m); for (int[] pp : rv.pairs) sf.add(new double[] { pp[0], needed.contains(pp[1] + "," + pp[2]) ? 1 : 0 });
        scores("detection", k + 1, sd); scores("utilite_abandon", k + 1, su); scores("subdivision", k + 1, ss); scores("fusion", k + 1, sf);
        // fusions nécessaires : (a) proposition, (b) sélection
        Map<String, int[]> pmap = new HashMap<>(); for (int[] pp : rv.pairs) pmap.put(pp[1] + "," + pp[2], pp); int rank = 0; Map<String, Integer> rk = new HashMap<>(); for (int[] pp : rv.pairs) rk.put(pp[1] + "," + pp[2], ++rank);
        for (String np : needed) { String[] ab = np.split(","); int a = Integer.parseInt(ab[0]), b = Integer.parseInt(ab[1]); int[] pp = pmap.get(np); int cnt = pp == null ? 0 : pp[0];
            boolean restr = d.flagged.contains(a) || d.flagged.contains(b) || created.contains(a) || created.contains(b); boolean merged = false; int[] s = concat(m.lib.seq.get(a), m.lib.seq.get(b)); Integer id = m.lib.idx.get(key(s)); if (id != null && rv.merged.contains(id)) merged = true;
            String kind = isC1(m.lib.seq.get(a)) && isC2(m.lib.seq.get(b)) ? "IDIOME" : "PAIRE_CTX";
            p("FUSION_NECESSAIRE " + tag + " k=" + (k + 1) + " type=" + kind + " paire=" + key(m.lib.seq.get(a)).replace(" ", "") + "+" + key(m.lib.seq.get(b)).replace(" ", "") + " parmi_candidates=" + (pp != null) + " compte=" + cnt + " rang=" + rk.getOrDefault(np, -1) + "/" + rv.pairs.size()
                + " seuil_compte_5=" + (cnt >= 5) + " restriction_ok=" + restr + " a_actif=" + m.lib.active.get(a) + " b_actif=" + m.lib.active.get(b) + " fusionnee=" + merged); }
        // subdivisions nécessaires : parents (codes de mA, mB) présents avant la ronde
        for (int x : activeBefore) { int[] s = m.lib.seq.get(x); if (!parentA(s) && !parentB(s)) continue; int[] c = rv.cons.get(x); boolean halvesOk = false; String need = parentB(s) ? "B1=" + key(V.B1.s).replace(" ", "") + ",B2=" + key(V.B2.s).replace(" ", "") : "N1=" + key(V.N1.s).replace(" ", "");
            Integer b1 = m.lib.idx.get(key(parentB(s) ? V.B1.s : V.N1.s)); Integer b2 = parentB(s) ? m.lib.idx.get(key(V.B2.s)) : Integer.valueOf(-1); halvesOk = b1 != null && m.lib.active.get(b1) && (b2 == null ? false : (b2 < 0 || m.lib.active.get(b2)));
            p("SUBDIVISION_NECESSAIRE " + tag + " k=" + (k + 1) + " parent=" + key(s).replace(" ", "") + " (" + (parentB(s) ? "b" : "a") + ") signale=" + d.flagged.contains(x) + " utilite=" + f3(rv.u[0][x] + rv.u[1][x]) + " abandonne_avant_subdivision=" + rv.abandoned.contains(x)
                + " actif_a_l_etape_subdivision=" + rv.activeAtSubdiv.contains(x) + " incoherence=" + (c == null ? "NA" : c[1] + "/" + c[0]) + " subdivise=" + rv.subdivided.contains(x) + " moities_correctes_actives(" + need + ")=" + halvesOk + " parent_encore_actif=" + m.lib.active.get(x)
                + (rv.subdivided.contains(x) && m.lib.active.get(x) ? " [moitiés inutilisables : le découpage le plus long préfère le parent]" : "")); }
        return rv; }
    static int[] concat(int[] a, int[] b) { int[] s = new int[a.length + b.length]; System.arraycopy(a, 0, s, 0, a.length); System.arraycopy(b, 0, s, a.length, b.length); return s; }
    /** paires d'unités (ids) dont la fusion est nécessaire dans W″ : idiomes c1·c2 et paires (motif de classe ≠ 0)·(motif contextuel) présentes dans la bibliothèque. */
    Set<String> neededPairs(Seg05.Model m) { Set<String> s = new HashSet<>(); for (int a = 0; a < m.lib.seq.size(); a++) for (int b = 0; b < m.lib.seq.size(); b++) { if (m.lib.isLetter(a) || m.lib.isLetter(b)) continue; int[] sa = m.lib.seq.get(a), sb = m.lib.seq.get(b);
            boolean idi = false; for (int i = 0; i < Seg10.NI; i++) if (Arrays.equals(sa, V.c1[i]) && Arrays.equals(sb, V.c2[i])) idi = true; if (idi || pairSet.contains(key(concat(sa, sb)))) s.add(a + "," + b); } return s; }

    // ---------------- oracle de proposition : opération correcte appliquée ; le critère la juge-t-il meilleure ?
    void oracleOps(Seg10 z, Seg09.Snap base) { String[] ops = { "a_N1N2", "b_B1B2", "c_F0", "c_F1", "d_paires" }; int[] type = { 0, 1, 2, 2, 3 };
        for (int oi = 0; oi < ops.length; oi++) { for (int withOp = 0; withOp < 2; withOp++) { Seg05.Model m = Seg09.restore(W, base, init); Seg10 zz = new Seg10(W, V); List<Seg05.Item> val = zz.valSet(m, (lex * 1000 + init * 10) * 7 + 1, 80); double l0 = meanLoss(m, val); double inc0 = symIncons(m, 5151);
                List<Integer> added = new ArrayList<>(); List<Integer> removed = new ArrayList<>();
                if (withOp == 1) { switch (ops[oi]) {
                    case "a_N1N2": for (int x : zz.activeSet(m)) if (parentA(m.lib.seq.get(x))) { m.lib.abandon(x); removed.add(x); } added.add(m.lib.add(V.N1.s, "oracle")); added.add(m.lib.add(V.N2.s, "oracle")); break;
                    case "b_B1B2": for (int x : zz.activeSet(m)) if (parentB(m.lib.seq.get(x))) { m.lib.abandon(x); removed.add(x); } added.add(m.lib.add(V.B1.s, "oracle")); added.add(m.lib.add(V.B2.s, "oracle")); break;
                    case "c_F0": added.add(m.lib.add(V.F[0].s, "oracle")); break;
                    case "c_F1": added.add(m.lib.add(V.F[1].s, "oracle")); break;
                    default: for (String ps : pairSet) { int[] s = Arrays.stream(ps.substring(1, ps.length() - 1).split(", ")).mapToInt(Integer::parseInt).toArray(); added.add(m.lib.add(s, "oracle")); } } }
                double l1 = meanLoss(m, val), inc1 = symIncons(m, 5151); double[][] u = W.utilities(m, val); int lowU = 0; double mu = 0; for (int x : added) { double v = u[0][x] + u[1][x]; mu += v / Math.max(1, added.size()); if (v <= 0) lowU++; }
                double accT0 = zz.accType(m, type[oi], 100, 7300 + oi);
                zz.adapt(m, 100, new Random(4242 + oi), 3000, null); double l2 = meanLoss(m, val); double[][] u2 = W.utilities(m, val); int lowU2 = 0; for (int x : added) if (u2[0][x] + u2[1][x] <= 0) lowU2++; double accT = zz.accType(m, type[oi], 100, 7300 + oi);
                p("ORACLE_OP op=" + ops[oi] + " applique=" + (withOp == 1) + " unites_ajoutees=" + added.size() + " retirees=" + removed.size() + " | perte_val avant_op=" + f3(l0) + " immediate=" + f3(l1) + " apres_100maj=" + f3(l2)
                    + " | incoherence_symbolique avant=" + f3(inc0) + " apres=" + f3(inc1) + " | utilite_moyenne_ajoutees immediate=" + f3(mu) + " ajoutees_utilite<=0 immediate=" + lowU + " apres_100maj=" + lowU2 + " | exactitude_type immediate=" + f3(accT0) + " apres_100maj=" + f3(accT)); } } }

    public static void main(String[] a) { long t0 = System.currentTimeMillis(); long lex = Long.parseLong(a[0]), init = Long.parseLong(a[1]);
        Seg05 W = new Seg05(lex); Seg10.World V = new Seg10.World(W, lex * 11 + init, new boolean[] { true, true, true, true }); Seg10Audit A = new Seg10Audit(W, V, lex, init);
        A.p("AUDIT lex=" + lex + " init=" + init + " | " + V.describe());
        Seg05.Model mb = new Seg08(W).build(init, lex, 3000, 60); Seg09.Snap base = Seg09.snap(mb); A.p("CONSTRUCTION unites_actives=" + new Seg10(W, V).activeSet(mb).size() + " secs=" + (System.currentTimeMillis() - t0) / 1000);
        // vérification de reproduction : détection et révision de la ronde 1 identiques à Seg10 (gelé)
        { Seg05.Model m1 = Seg09.restore(W, base, init), m2 = Seg09.restore(W, base, init); Seg10 z1 = new Seg10(W, V), z2 = new Seg10(W, V);
            V.sealed = true; Set<Integer> f1 = z1.detect(m1, new Random(lex * 1000 + init * 10), 150); Det d2 = A.detect(m2, new Random(lex * 1000 + init * 10), 150); String s1 = z1.revise(m1, lex * 1000 + init * 10, f1, new HashSet<>()); Rev rv = new Rev(); String s2 = A.revise(z2, m2, lex * 1000 + init * 10, d2.flagged, new HashSet<>(), rv); V.sealed = false;
            A.p("REPRODUCTION detection_identique=" + f1.equals(d2.flagged) + " revision_identique=" + s1.equals(s2) + " (" + s1 + ")"); }
        // K3 et K2, budget 300 : rondes 1–3 rejouées (ronde 1 commune à tous les budgets)
        for (String cond : new String[] { "K3", "K2" }) { Seg05.Model m = Seg09.restore(W, base, init); Seg10 z = new Seg10(W, V); z.freezeOp = cond.equals("K2"); int libBefore = m.lib.seq.size(); Set<Integer> created = new HashSet<>(); Random r = new Random(init * 7 + lex + 99); int done = 0; StringBuilder sums = new StringBuilder();
            for (int k = 0; k < 3; k++) { Rev rv = A.auditRound(z, m, k, created, cond + "_B300"); sums.append(" | R").append(k + 1).append(" ").append(rv.sum);
                Set<Integer> plastic = null; if (cond.equals("K2")) { plastic = new HashSet<>(A.lastFlagged(m, k)); plastic.addAll(created); for (int u = libBefore; u < m.lib.seq.size(); u++) plastic.add(u); }
                z.adapt(m, 100, r, 3000 + done, plastic); done += 100; }
            A.p("REVISIONS_REJOUEES " + cond + "_B300" + sums); }
        A.oracleOps(new Seg10(W, V), base);
        A.p("TOTAL_SECS " + (System.currentTimeMillis() - t0) / 1000); System.out.print(A.out); }

    // ensemble signalé de la dernière ronde (pour la plasticité de K2) : recalculé à l'identique sur l'état AVANT révision n'est plus disponible ; on mémorise donc dans auditRound
    final Map<Integer, Set<Integer>> flaggedByRound = new HashMap<>();
    Set<Integer> lastFlagged(Seg05.Model m, int k) { return flaggedByRound.getOrDefault(k, Collections.emptySet()); }
}
