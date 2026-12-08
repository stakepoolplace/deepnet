package fr.rcrn.icl;

import fr.rcrn.icl.HcmtWorld.Episode;
import fr.rcrn.icl.HcmtWorld.Split;

import java.util.*;

/**
 * Contrôles techniques et références de l'instrument HCMT-01 (HcmtWorld).
 * usage : HcmtWorldTest selftest [monde]  |  HcmtWorldTest refs [monde]
 * Le solveur exact relit les JETONS seuls (plus le lexique du monde du split) : segmentation par le code sans préfixe, type déduit des jetons, calcul symbolique.
 */
public final class HcmtWorldTest {
    static int ok = 0, ko = 0;
    static void check(String n, boolean c) { System.out.println((c ? "OK   " : "FAIL ") + n); if (c) ok++; else ko++; }
    static String f3(double x) { return String.format(Locale.ROOT, "%.3f", x); }

    // ------------------------------------------------------------------ solveur symbolique exact (indépendant du code de génération)
    static final class Parsed { List<Integer> fids = new ArrayList<>(), wordIds = new ArrayList<>(), starts = new ArrayList<>(), ends = new ArrayList<>(); boolean ok = true; }
    static Parsed parse(HcmtWorld w, int[] tok) {
        Parsed p = new Parsed(); List<Integer> buf = new ArrayList<>(); int start = -1;
        for (int i = 0; i < tok.length; i++) { int t = tok[i];
            if (t < HcmtWorld.NL) { if (buf.isEmpty()) start = i; buf.add(t); int m = -1; for (int v = 0; v < HcmtWorld.NW; v++) if (Arrays.equals(w.words[v], buf.stream().mapToInt(x -> x).toArray())) m = v;
                if (m >= 0) { p.fids.add(w.wordF[m]); p.wordIds.add(m); p.starts.add(start); p.ends.add(i); buf.clear(); } }
            else if (!buf.isEmpty()) { p.ok = false; buf.clear(); } }
        if (!buf.isEmpty()) p.ok = false; return p; }
    /** type déduit des jetons seuls */
    static String kindOf(int[] tok) { boolean sep = false, ctx = false, st = false; for (int t : tok) { if (t == HcmtWorld.SEP) sep = true; if (t >= HcmtWorld.CTX0 && t < HcmtWorld.CTX0 + HcmtWorld.NCTX) ctx = true; if (t >= HcmtWorld.TOK_STATE && t < HcmtWorld.TOK_STATE + HcmtWorld.NS) st = true; }
        return ctx ? HcmtWorld.CTX : sep ? (st ? HcmtWorld.ASSOC_COMP : HcmtWorld.ASSOC) : HcmtWorld.COMP; }
    static int x0Of(int[] tok) { for (int t : tok) if (t >= HcmtWorld.TOK_STATE && t < HcmtWorld.TOK_STATE + HcmtWorld.NS) return t - HcmtWorld.TOK_STATE; return -1; }
    static int x0Pos(int[] tok) { for (int i = 0; i < tok.length; i++) if (tok[i] >= HcmtWorld.TOK_STATE && tok[i] < HcmtWorld.TOK_STATE + HcmtWorld.NS) return i; return -1; }
    static int ctxOf(int[] tok) { for (int t : tok) if (t >= HcmtWorld.CTX0 && t < HcmtWorld.CTX0 + HcmtWorld.NCTX) return t - HcmtWorld.CTX0; return -1; }
    /** solveur exact ; renvoie aussi les états intermédiaires (par position de fin de mot) dans inter si non nul */
    static int solve(HcmtWorld w, int[] tok, Map<Integer, Integer> inter) {
        Parsed p = parse(w, tok); if (!p.ok) return -99; String k = kindOf(tok);
        switch (k) {
            case HcmtWorld.COMP: { int x = x0Of(tok); for (int j = 0; j < p.fids.size(); j++) { x = w.apply(p.fids.get(j), x); if (inter != null) inter.put(p.ends.get(j), x); } return x; }
            case HcmtWorld.CTX: { int c = ctxOf(tok); int pr = p.fids.get(0); int ans = -1, n = 0; for (int j = 1; j < p.fids.size(); j++) if (w.attr[p.fids.get(j)][c] == w.attr[pr][c]) { ans = p.fids.get(j); n++; } return n == 1 ? ans : -98; }
            case HcmtWorld.ASSOC: { // segments séparés par SEP : 2 mots = paire, 1 mot = distracteur ; dernier mot = requête
                Map<Integer, Integer> map = new HashMap<>(); int wi = 0; List<Integer> seg = new ArrayList<>(); int q = p.fids.get(p.fids.size() - 1); int qEnd = p.ends.get(p.ends.size() - 1);
                for (int i = 0; i < tok.length; i++) { while (wi < p.ends.size() && p.ends.get(wi) == i && p.ends.get(wi) != qEnd) { seg.add(p.fids.get(wi)); wi++; }
                    if (tok[i] == HcmtWorld.SEP) { if (seg.size() == 2) { if (map.containsKey(seg.get(0))) return -97; map.put(seg.get(0), seg.get(1)); } seg.clear(); } }
                return map.getOrDefault(q, -96); }
            default: { // ASSOC_COMP : paires avant x0, clés après
                int xp = x0Pos(tok); Map<Integer, Integer> map = new HashMap<>(); List<Integer> seg = new ArrayList<>(); int x = x0Of(tok); int wi = 0;
                for (int i = 0; i < tok.length; i++) { while (wi < p.ends.size() && p.ends.get(wi) == i) { if (i < xp) seg.add(p.fids.get(wi)); else { Integer f = map.get(p.fids.get(wi)); if (f == null) return -95; x = w.apply(f, x); if (inter != null) inter.put(i, x); } wi++; }
                    if (tok[i] == HcmtWorld.SEP) { if (seg.size() != 2) return -94; map.put(seg.get(0), seg.get(1)); seg.clear(); } }
                return x; } } }

    // ------------------------------------------------------------------ contrôles
    static void selftest(long ws) {
        HcmtWorld w = new HcmtWorld(ws); System.out.println("HCMTWORLD selftest monde=" + ws + " vocab=" + w.vocab() + " unites=" + w.nUnits() + " mots=" + HcmtWorld.NW);
        boolean pf = true; for (int a = 0; a < HcmtWorld.NW; a++) for (int b = 0; b < HcmtWorld.NW; b++) if (a != b && HcmtWorld.prefix(w.words[a], w.words[b])) pf = false; check("réalisations distinctes et sans préfixe (segmentation unique, non marquée)", pf);
        int syn = 0; for (int f = 0; f < HcmtWorld.NF; f++) if (w.fWords[f].length == 2) syn++; check("synonymes : " + syn + " unités à deux réalisations (substituabilité)", syn == HcmtWorld.NW - HcmtWorld.NF);
        Set<String> fn = new HashSet<>(), tr = new HashSet<>(); for (int f = 0; f < HcmtWorld.NF; f++) { fn.add(w.fs[f] + "," + w.fb[f]); tr.add(Arrays.toString(w.attr[f])); } check("identité fonctionnelle : 12 fonctions distinctes, 12 triplets d'attributs distincts", fn.size() == 12 && tr.size() == 12);
        int nc = 0, tot = 0; for (int a = 0; a < HcmtWorld.NF; a++) for (int b = a + 1; b < HcmtWorld.NF; b++) { tot++; boolean s0 = w.attr[a][0] == w.attr[b][0], s1 = w.attr[a][1] == w.attr[b][1]; if (s0 != s1) nc++; }
        check("similarité dépendante du contexte : " + nc + "/" + tot + " paires d'unités changent de relation entre contextes 0 et 1", nc > tot / 4);
        int noncomm = 0; for (int a = 0; a < HcmtWorld.NF; a++) for (int b = 0; b < HcmtWorld.NF; b++) { boolean d = false; for (int x = 0; x < 6; x++) if (w.apply(b, w.apply(a, x)) != w.apply(a, w.apply(b, x))) d = true; if (d) noncomm++; }
        check("non-commutativité : " + noncomm + "/144 paires ordonnées dépendent de l'ordre", noncomm > 40);
        HcmtWorld nw = w.newWorld(), nr = w.newRealiz(); int sameW = 0; for (int[] a : nw.words) for (int[] b : w.words) if (Arrays.equals(a, b)) sameW++; int sameF = 0; for (int f = 0; f < 12; f++) if (nw.fs[f] == w.fs[f] && nw.fb[f] == w.fb[f]) sameF++;
        check("NEW_WORLD indépendant (mots communs " + sameW + "/16, fid de même fonction " + sameF + "/12, graine différente)", nw.seed != w.seed && sameF < 6);
        boolean nrOk = Arrays.equals(nr.fs, w.fs) && Arrays.equals(nr.fb, w.fb) && Arrays.deepEquals(nr.attr, w.attr); int sameR = 0; for (int[] a : nr.words) for (int[] b : w.words) if (Arrays.equals(a, b)) sameR++;
        check("NEW_REALIZ : mêmes fonctions/attributs, réalisations toutes nouvelles (" + sameR + " communes)", nrOk && sameR == 0);
        Random det1 = new Random(42), det2 = new Random(42); check("déterminisme (même graine → même épisode)", Arrays.equals(w.gen(det1, Split.TRAIN).tokens, w.gen(det2, Split.TRAIN).tokens));
        int N = 4000;
        for (Split s : Split.values()) { Random r = new Random(1000 + s.ordinal()); int exact = 0, parseOk = 0, stateOk = 0, stateN = 0, held = 0, compN = 0, ctxHeld = 0, ctxN = 0, maxLen = 0, tgtOk = 0, ctOk = 0; Map<String, Integer> kinds = new TreeMap<>(); int maxWords = 0;
            for (int i = 0; i < N; i++) { Episode e = w.gen(r, s); HcmtWorld ww = w.worldFor(s); kinds.merge(e.kind, 1, Integer::sum); maxLen = Math.max(maxLen, e.length());
                Map<Integer, Integer> inter = new HashMap<>(); if (solve(ww, e.tokens, inter) == e.answer) exact++;
                Parsed p = parse(ww, e.tokens); boolean po = p.ok; int[] ends = new int[e.length()]; for (int t = 0; t < e.length(); t++) if (e.tokens[t] >= HcmtWorld.NL) ends[t] = 1; for (int en : p.ends) ends[en] = 1; if (!Arrays.equals(ends, e.unitEnds)) po = false;
                for (int j = 0; j < p.fids.size(); j++) for (int t = p.starts.get(j); t <= p.ends.get(j); t++) if (e.unitIds[t] != p.fids.get(j) || e.wordIds[t] != p.wordIds.get(j)) po = false; if (po) parseOk++;
                if (!e.kind.equals(kindOf(e.tokens))) parseOk--;
                for (int t = 0; t < e.length(); t++) if (e.state[t] >= 0 && t != x0Pos(e.tokens)) { stateN++; if (inter.containsKey(t) && inter.get(t) == e.state[t]) stateOk++; }
                boolean tg = e.nextTokenTargets[e.length() - 1] == -1 && e.queryPos == e.length() - 1 && e.tokens[e.queryPos] == HcmtWorld.Q; for (int t = 0; t + 1 < e.length(); t++) if (e.nextTokenTargets[t] != e.tokens[t + 1]) tg = false; if (tg) tgtOk++;
                boolean ct = true; for (int t = 0; t < e.length(); t++) { boolean wend = e.unitIds[t] >= 0 && e.unitEnds[t] == 1; int want = wend && t + 1 < e.length() && e.unitIds[t + 1] >= 0 ? e.unitIds[t + 1] : -1; if (e.conceptTargets[t] != want) ct = false; } if (ct) ctOk++;
                if (e.fseq.length > 0) { compN++; if (ww.hasHeld(e.fseq)) held++; maxWords = Math.max(maxWords, e.fseq.length); }
                if (e.kind.equals(HcmtWorld.CTX)) { ctxN++; if (ww.heldCtx[e.context][e.unitIds[firstWordPos(e)]]) ctxHeld++; } }
            check(s + " : solveur exact " + f3(exact / (double) N) + " ; types " + kinds, exact == N);
            check(s + " : segmentation/identités/type relus = générateur (" + parseOk + "/" + N + ") ; états intermédiaires " + stateOk + "/" + stateN + " ; cibles jeton " + tgtOk + "/" + N + " ; cibles conceptuelles " + ctOk + "/" + N, parseOk == N && stateOk == stateN && tgtOk == N && ctOk == N);
            if (s == Split.TEST_COMBOS) check(s + " : chaque composition contient un bigramme retenu (" + held + "/" + compN + ") ; chaque CTX une paire retenue (" + ctxHeld + "/" + ctxN + ")", held == compN && ctxHeld == ctxN);
            else check(s + " : aucun bigramme retenu (" + held + "/" + compN + ") ni paire (contexte, sonde) retenue (" + ctxHeld + "/" + ctxN + ") ; longueur max " + maxLen + " ; unités composées max " + maxWords, held == 0 && ctxHeld == 0);
            if (s == Split.TEST_STRUCT) check("TEST_STRUCT : compositions plus longues que l'entraînement (max " + maxWords + " > " + HcmtWorld.COMP_MAX + ")", maxWords > HcmtWorld.COMP_MAX); }
        { Random r = new Random(7); int structMin = 99; for (int i = 0; i < 2000; i++) { Episode e = w.gen(r, Split.TEST_STRUCT, HcmtWorld.COMP); structMin = Math.min(structMin, e.fseq.length); } check("TEST_STRUCT COMP : toutes les compositions ≥ " + HcmtWorld.COMP_STRUCT_LO + " unités (min " + structMin + "), jamais vues (TRAIN ≤ " + HcmtWorld.COMP_MAX + ")", structMin >= HcmtWorld.COMP_STRUCT_LO); }
        { Random r = new Random(8); int ok1 = 0; for (Split s : new Split[] { Split.VAL, Split.TEST_COMBOS, Split.NEW_WORLD }) for (int i = 0; i < 500; i++) { Episode[] pr = w.orderPair(r, s); HcmtWorld ww = w.worldFor(s); if (pr[0].answer != pr[1].answer && solve(ww, pr[0].tokens, null) == pr[0].answer && solve(ww, pr[1].tokens, null) == pr[1].answer) ok1++; }
            check("paires contrefactuelles d'ORDRE : réponses différentes et vérifiées par le solveur (" + ok1 + "/1500)", ok1 == 1500); }
        { Random r = new Random(9); int ok2 = 0; for (Split s : new Split[] { Split.VAL, Split.TEST_COMBOS, Split.NEW_WORLD }) for (int i = 0; i < 500; i++) { Episode[] pr = w.contextPair(r, s); HcmtWorld ww = w.worldFor(s); boolean same = Arrays.equals(Arrays.copyOfRange(pr[0].tokens, 2, pr[0].length()), Arrays.copyOfRange(pr[1].tokens, 2, pr[1].length()));
                if (same && pr[0].answer != pr[1].answer && solve(ww, pr[0].tokens, null) == pr[0].answer && solve(ww, pr[1].tokens, null) == pr[1].answer) ok2++; }
            check("paires contrefactuelles de CONTEXTE (même sonde, mêmes candidats, contexte changé → autre réponse) (" + ok2 + "/1500)", ok2 == 1500); }
        { // fuite : aucune séquence de TEST_COMBOS/TEST_STRUCT présente dans 20 000 épisodes TRAIN
            Random r = new Random(11); Set<String> train = new HashSet<>(); for (int i = 0; i < 20000; i++) train.add(Arrays.toString(w.gen(r, Split.TRAIN).tokens));
            int leakC = 0, leakS = 0, leakV = 0; Random r2 = new Random(12); for (int i = 0; i < 2000; i++) { if (train.contains(Arrays.toString(w.gen(r2, Split.TEST_COMBOS).tokens))) leakC++; if (train.contains(Arrays.toString(w.gen(r2, Split.TEST_STRUCT).tokens))) leakS++; if (train.contains(Arrays.toString(w.gen(r2, Split.VAL).tokens))) leakV++; }
            check("fuite : épisodes identiques à TRAIN — TEST_COMBOS " + leakC + "/2000, TEST_STRUCT " + leakS + "/2000 (VAL, même distribution : " + leakV + "/2000, rapporté)", leakC == 0 && leakS == 0); }
        System.out.println("TOTAL ok=" + ok + " echecs=" + ko); }
    static int firstWordPos(Episode e) { for (int t = 0; t < e.length(); t++) if (e.unitIds[t] >= 0) return t; return -1; }

    // ------------------------------------------------------------------ références simples
    interface Ref { void train(HcmtWorld w, Episode e); int predict(HcmtWorld w, Episode e, Random r); }
    static int space(String kind) { return kind.equals(HcmtWorld.COMP) || kind.equals(HcmtWorld.ASSOC_COMP) ? HcmtWorld.NS : HcmtWorld.NF; }
    static final class Table implements Ref { final java.util.function.BiFunction<HcmtWorld, Episode, String> key; final Map<String, int[]> t = new HashMap<>(); final Map<String, int[]> maj = new HashMap<>();
        Table(java.util.function.BiFunction<HcmtWorld, Episode, String> key) { this.key = key; }
        public void train(HcmtWorld w, Episode e) { String k = kindOf(e.tokens); t.computeIfAbsent(key.apply(w, e), z -> new int[HcmtWorld.NF])[e.answer]++; maj.computeIfAbsent(k, z -> new int[HcmtWorld.NF])[e.answer]++; }
        public int predict(HcmtWorld w, Episode e, Random r) { int[] c = t.get(key.apply(w, e)); if (c == null) c = maj.get(kindOf(e.tokens)); if (c == null) return r.nextInt(space(kindOf(e.tokens))); int b = 0; for (int i = 1; i < c.length; i++) if (c[i] > c[b]) b = i; return b; } }
    /** clés : uniquement des informations visibles dans les jetons (le lexique n'est utilisé que pour le « sac d'unités », référence qui connaît déjà les unités) */
    static String bag(HcmtWorld w, Episode e) { Parsed p = parse(w, e.tokens); List<Integer> f = new ArrayList<>(p.fids); Collections.sort(f); return kindOf(e.tokens) + "|" + x0Of(e.tokens) + "|" + ctxOf(e.tokens) + "|" + f; }
    static int copyLast(HcmtWorld w, Episode e, Random r) { Parsed p = parse(w, e.tokens); String k = kindOf(e.tokens); int n = p.fids.size();
        switch (k) { case HcmtWorld.ASSOC: { // valeur de la dernière paire (mot précédant le dernier SEP avant la requête)
                int lastSep = -1; for (int i = 0; i < e.queryPos; i++) if (e.tokens[i] == HcmtWorld.SEP) lastSep = i; int v = -1; for (int j = 0; j < n; j++) if (p.ends.get(j) < lastSep) v = p.fids.get(j); return v < 0 ? r.nextInt(12) : v; }
            case HcmtWorld.CTX: return p.fids.get(n - 1);
            default: return x0Of(e.tokens); } }
    static int lastUnit(HcmtWorld w, Episode e, Random r) { Parsed p = parse(w, e.tokens); String k = kindOf(e.tokens); if (!k.equals(HcmtWorld.COMP) || p.fids.isEmpty()) return copyLast(w, e, r); return w.apply(p.fids.get(p.fids.size() - 1), x0Of(e.tokens)); }
    static int noContext(HcmtWorld w, Episode e, Random r) { if (!kindOf(e.tokens).equals(HcmtWorld.CTX)) return -1; Parsed p = parse(w, e.tokens); int pr = p.fids.get(0); List<Integer> m = new ArrayList<>(); for (int j = 1; j < p.fids.size(); j++) if (w.attr[p.fids.get(j)][0] == w.attr[pr][0]) m.add(p.fids.get(j)); if (m.isEmpty()) return p.fids.get(1 + r.nextInt(p.fids.size() - 1)); return m.get(r.nextInt(m.size())); }
    static int ignoreAssoc(HcmtWorld w, Episode e, Random r) { if (!kindOf(e.tokens).equals(HcmtWorld.ASSOC_COMP)) return -1; Parsed p = parse(w, e.tokens); int xp = x0Pos(e.tokens), x = x0Of(e.tokens); for (int j = 0; j < p.fids.size(); j++) if (p.ends.get(j) > xp) x = w.apply(p.fids.get(j), x); return x; }

    static void refs(long ws) {
        HcmtWorld w = new HcmtWorld(ws); int NTR = 30000, NTE = 2000; System.out.println("HCMTWORLD références monde=" + ws + " (tables apprises sur " + NTR + " épisodes TRAIN ; évaluation " + NTE + " épisodes par split)");
        Table ngram = new Table((ww, e) -> { int q = e.queryPos; StringBuilder sb = new StringBuilder(kindOf(e.tokens)); for (int i = Math.max(0, q - 3); i < q; i++) sb.append(',').append(e.tokens[i]); return sb.toString(); });
        Table memo = new Table((ww, e) -> Arrays.toString(e.tokens)); Table bagT = new Table(HcmtWorldTest::bag); Table majT = new Table((ww, e) -> kindOf(e.tokens));
        Random r = new Random(500); for (int i = 0; i < NTR; i++) { Episode e = w.gen(r, Split.TRAIN); ngram.train(w, e); memo.train(w, e); bagT.train(w, e); majT.train(w, e); }
        String[] names = { "exact", "hasard", "majorite", "copie_derniere", "derniere_unite", "ngram3", "memoriseur", "sac_d_unites", "sans_contexte(CTX)", "sans_association(ASSOC_COMP)" };
        System.out.println("colonnes : split | type | n | " + String.join(" | ", names));
        Map<String, double[]> summary = new LinkedHashMap<>();
        for (Split s : Split.values()) { Random re = new Random(600 + s.ordinal()), rr = new Random(700 + s.ordinal()); HcmtWorld ww = w.worldFor(s); Map<String, int[]> acc = new TreeMap<>(); Map<String, Integer> cnt = new TreeMap<>();
            for (int i = 0; i < NTE; i++) { Episode e = w.gen(re, s); String k = e.kind; int[] a = acc.computeIfAbsent(k, z -> new int[names.length]); cnt.merge(k, 1, Integer::sum); int[] all = acc.computeIfAbsent("TOUS", z -> new int[names.length]); cnt.merge("TOUS", 1, Integer::sum);
                int[] pred = { solve(ww, e.tokens, null), rr.nextInt(space(k)), majT.predict(ww, e, rr), copyLast(ww, e, rr), lastUnit(ww, e, rr), ngram.predict(ww, e, rr), memo.predict(ww, e, rr), bagT.predict(ww, e, rr), noContext(ww, e, rr), ignoreAssoc(ww, e, rr) };
                for (int j = 0; j < names.length; j++) if (pred[j] == e.answer) { a[j]++; all[j]++; } }
            for (String k : acc.keySet()) { int n = cnt.get(k); StringBuilder sb = new StringBuilder(s + " | " + k + " | " + n); for (int j = 0; j < names.length; j++) { boolean na = (j == 8 && !k.equals(HcmtWorld.CTX)) || (j == 9 && !k.equals(HcmtWorld.ASSOC_COMP)); sb.append(" | ").append(na ? "—" : f3(acc.get(k)[j] / (double) n)); } System.out.println(sb);
                if (k.equals("TOUS")) { double[] v = new double[names.length]; for (int j = 0; j < names.length; j++) v[j] = acc.get(k)[j] / (double) n; summary.put(s.toString(), v); } } }
        // seuil : meilleure référence simple (hors exact, hors références « une seule unité ignorée ») par split
        System.out.println("MEILLEURE_REFERENCE_SIMPLE (hasard, majorité, copie, dernière unité, n-gramme, mémoriseur, sac d'unités ; tous types) :");
        for (Map.Entry<String, double[]> en : summary.entrySet()) { double b = 0; String bn = ""; for (int j = 1; j <= 7; j++) if (en.getValue()[j] > b) { b = en.getValue()[j]; bn = names[j]; } System.out.println("  " + en.getKey() + " : " + f3(b) + " (" + bn + ") ; exact " + f3(en.getValue()[0])); }
    }

    public static void main(String[] a) { String mode = a.length > 0 ? a[0] : "selftest"; long ws = a.length > 1 ? Long.parseLong(a[1]) : 0; if (mode.equals("refs")) refs(ws); else selftest(ws); }
}
