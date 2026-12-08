package fr.rcrn.icl;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — SEG-05 phase 1 (réorganisation itérée des unités) et DEV-SEG (régimes développementaux D0–D3) sur l'instrument SEG-04 (monde, modèle et bibliothèque de Seg05, inchangés).
 *
 * Réorganisation (PREREGISTRATION_V21_SEG05.md) : à chaque ronde, sur des expériences INDÉPENDANTES et fraîches :
 *  - garder / abandonner : utilité (retrait + redécoupage, T1 + T2) ≤ 0 → abandon ; toutes les unités actives sont réévaluées à chaque ronde (remise en question) ;
 *  - fusionner : paires d'unités adjacentes fréquentes dans le découpage propre d'un corpus frais → unité fusionnée proposée (jugée aux rondes suivantes) ;
 *  - subdiviser : unités dont la conséquence en contexte diffère de leur application isolée (expérience : appliquer le préfixe, puis l'unité seule, comparer à préfixe+unité) →
 *    toutes les coupes proposées (les moitiés sont ajoutées ; l'original reste jugé par son utilité) ;
 *  - réviser le domaine : pour ces mêmes unités, restriction aux contextes (unité précédente) où la conséquence est cohérente ;
 *  - modifier la représentation : unité dont la prédiction isolée diffère de la conséquence observée (6 états) → plongement réinitialisé et réappris.
 *  Aucune frontière vraie n'est fournie : seuls des flux, des expériences d'exécution et des pertes. Les requêtes d'expérience sont comptées.
 *
 * Développement (PREREGISTRATION_V21_DEVSEG.md) : ensemble FIXE de triplets (flux de base ; variante = mêmes motifs, autres réalisations ; contraste = un mot remplacé),
 * état initial commun ; seule l'ORGANISATION change : D0 mélangé ; D1 curriculum par longueur ; D2 base et variante adjacentes (même lot) ; D3 base et contraste adjacents.
 * Expositions identiques (contrôlé).
 */
public final class Seg06 {
    final Seg05 W; Seg06(Seg05 W) { this.W = W; }
    static String f3(double x) { return String.format(Locale.US, "%.3f", x); }
    long expQueries = 0;

    // ================================================================ réorganisation
    static final class Opts { boolean merge, split, domain, modify; int valPerRound; }
    /** fréquences des paires adjacentes d'unités actives dans le découpage propre de flux frais. */
    Map<String, int[]> adjacentPairs(Seg05.Model m, Random r, int n) { Map<String, int[]> c = new HashMap<>(); for (int i = 0; i < n; i++) { int[] L = Seg05.letters(W.trainable(W.w.gen(r, 0, 1, 4))); int[] u = m.lib.parse(L, 0, L.length, null, -1); for (int k = 0; k + 1 < u.length; k++) { int a = u[k], b = u[k + 1]; String key = a + "," + b; c.computeIfAbsent(key, z -> new int[3])[0]++; c.get(key)[1] = a; c.get(key)[2] = b; } } return c; }
    /** expérience de cohérence : pour des occurrences de chaque unité, conséquence en contexte vs application isolée après le préfixe ; renvoie par unité [occurrences, incohérentes] et par (unité, précédente) les incohérences. */
    Map<Integer, int[]> consistency(Seg05.Model m, Random r, int n, Map<Integer, Map<Integer, int[]>> byPrev) { Map<Integer, int[]> res = new HashMap<>(); for (int i = 0; i < n; i++) { int[] L = Seg05.letters(W.trainable(W.w.gen(r, 0, 1, 4))); List<Integer> ends = new ArrayList<>(); int[] u = m.lib.parse(L, 0, L.length, ends, -1); int x0 = r.nextInt(6);
            for (int k = 0; k < u.length; k++) { if (m.lib.isLetter(u[k])) continue; int st = k == 0 ? 0 : ends.get(k - 1), en = ends.get(k); int pre = W.exec(x0, L, 0, st); int[] s = m.lib.seq.get(u[k]); boolean ok = W.exec(pre, s, 0, s.length) == W.exec(x0, L, 0, en); expQueries += 2;
                int[] c = res.computeIfAbsent(u[k], z -> new int[2]); c[0]++; if (!ok) c[1]++; int prev = k == 0 ? -1 : u[k - 1]; int[] cp = byPrev.computeIfAbsent(u[k], z -> new HashMap<>()).computeIfAbsent(prev, z -> new int[2]); cp[0]++; if (!ok) cp[1]++; } } return res; }
    /** une ronde de réorganisation ; renvoie le journal de la ronde. */
    String reorgRound(Seg05.Model m, long seed, Opts o, Set<Integer> validatedBefore) { StringBuilder sb = new StringBuilder(); Random r = new Random(seed);
        // garder / abandonner (sur VAL fraîche, indépendante)
        List<Seg05.Item> val = W.valSet(m, seed * 7 + 1, o.valPerRound / 2); double[][] u = W.utilities(m, val); int kept = 0, dropped = 0, droppedTrue = 0, droppedValidated = 0;
        for (int x = 0; x < m.lib.seq.size(); x++) { if (m.lib.isLetter(x) || !m.lib.active.get(x)) continue; if (u[0][x] + u[1][x] > 0) kept++; else { m.lib.abandon(x); dropped++; if (W.isTrueWord(m.lib.seq.get(x))) droppedTrue++; if (validatedBefore.contains(x)) droppedValidated++; } }
        sb.append("garder=").append(kept).append(" abandonner=").append(dropped).append(" (vrais_mots ").append(droppedTrue).append(", deja_valides ").append(droppedValidated).append(")");
        int nMerge = 0, nSplit = 0, nHalves = 0, nDomain = 0, nModify = 0;
        if (o.merge) { Map<String, int[]> pc = adjacentPairs(m, r, 300); List<int[]> ps = new ArrayList<>(pc.values()); ps.sort((p, q) -> q[0] - p[0]); for (int[] p : ps) { if (nMerge >= 8 || p[0] < 5) break; int len = m.lib.seq.get(p[1]).length + m.lib.seq.get(p[2]).length; if (len > 8) continue; int[] s = new int[len]; System.arraycopy(m.lib.seq.get(p[1]), 0, s, 0, m.lib.seq.get(p[1]).length); System.arraycopy(m.lib.seq.get(p[2]), 0, s, m.lib.seq.get(p[1]).length, m.lib.seq.get(p[2]).length); if (m.lib.idx.containsKey(Arrays.toString(s))) continue; m.lib.merge(p[1], p[2]); nMerge++; } }
        if (o.split || o.domain) { Map<Integer, Map<Integer, int[]>> byPrev = new HashMap<>(); Map<Integer, int[]> cons = consistency(m, r, 200, byPrev);
            for (Map.Entry<Integer, int[]> en : cons.entrySet()) { int x = en.getKey(); int[] c = en.getValue(); if (c[0] < 4 || c[1] < Math.max(1, c[0] / 4)) continue;
                if (o.split) { nSplit++; int[] s = m.lib.seq.get(x); for (int k = 1; k < s.length; k++) { int[] h1 = Arrays.copyOfRange(s, 0, k), h2 = Arrays.copyOfRange(s, k, s.length); if (!m.lib.idx.containsKey(Arrays.toString(h1))) { m.lib.add(h1, "subdivision"); nHalves++; } else m.lib.keep(m.lib.idx.get(Arrays.toString(h1))); if (!m.lib.idx.containsKey(Arrays.toString(h2))) { m.lib.add(h2, "subdivision"); nHalves++; } else m.lib.keep(m.lib.idx.get(Arrays.toString(h2))); } }
                if (o.domain) { Set<Integer> good = new HashSet<>(); for (Map.Entry<Integer, int[]> pe : byPrev.get(x).entrySet()) if (pe.getValue()[1] == 0) good.add(pe.getKey()); if (!good.isEmpty() && good.size() < byPrev.get(x).size()) { m.lib.revise(x, good); nDomain++; } } } }
        if (o.modify) { Random rb = new Random(seed + 3); for (int x = 0; x < m.lib.seq.size(); x++) { if (m.lib.isLetter(x) || !m.lib.active.get(x)) continue; int[] s = m.lib.seq.get(x); int ok = 0; for (int x0 = 0; x0 < 6; x0++) { if (m.predict(x0, s, 0, s.length, rb) == W.exec(x0, s, 0, s.length)) ok++; expQueries++; } if (ok < 6) { Random ri = new Random(seed * 31 + x); for (int k = 0; k < Seg05.D; k++) m.U.E.v[x * Seg05.D + k] = ri.nextGaussian() * 0.1; nModify++; } } }
        sb.append(" fusionner=").append(nMerge).append(" subdiviser=").append(nSplit).append(" (moities_nouvelles ").append(nHalves).append(")").append(" reviser_domaine=").append(nDomain).append(" modifier_representation=").append(nModify).append(" requetes_validation=").append(val.size()).append(" candidats_actifs=").append(m.lib.activeCandidates()).append(" vrais_mots_actifs=").append(trueActive(m));
        return sb.toString(); }
    int trueActive(Seg05.Model m) { int n = 0; for (int x = 0; x < m.lib.seq.size(); x++) if (!m.lib.isLetter(x) && m.lib.active.get(x) && W.isTrueWord(m.lib.seq.get(x))) n++; return n; }
    Set<Integer> activeSet(Seg05.Model m) { Set<Integer> s = new HashSet<>(); for (int x = 0; x < m.lib.seq.size(); x++) if (!m.lib.isLetter(x) && m.lib.active.get(x)) s.add(x); return s; }

    // ================================================================ développement : triplets et organisation
    static final class Tri { Seg05.Item base, var, con; int K; }
    Seg05.Item item(AbsWorld.Ex e, int x0) { Seg05.Item it = new Seg05.Item(); it.L = Seg05.letters(e); it.x0 = x0; it.from = 0; it.to = it.L.length; it.target = W.exec(x0, it.L, 0, it.L.length); return it; }
    int[] vcOf(AbsWorld.Ex e) { int[] vc = new int[e.K]; for (int k = 0; k < e.K; k++) vc[k] = W.w.lex.variants.get(e.motifs[k]).indexOf(e.variantCode[k]); return vc; }
    /** n triplets, K uniforme dans [kmin, kmax] ; variante : réalisations changées (hors variantes retenues) ; contraste : un mot remplacé par un autre motif (conséquence différente si possible). */
    List<Tri> triplets(long seed, int n, int kmin, int kmax) { Random r = new Random(seed); List<Tri> out = new ArrayList<>(); while (out.size() < n) { AbsWorld.Ex e = W.trainable(W.w.gen(r, 0, kmin, kmax)); int x0 = r.nextInt(6); int[] vc = vcOf(e);
            int[] v2 = vc.clone(); boolean changed = false; for (int k = 0; k < e.K; k++) { List<Integer> vs = W.w.lex.variants.get(e.motifs[k]); if (vs.size() > 1 && !W.heldCodes.contains(vs.get(1 - vc[k]))) { v2[k] = 1 - vc[k]; changed = true; } } if (!changed) continue;
            AbsWorld.Ex ev = W.w.render(e.type, e.motifs, v2); int j = r.nextInt(e.K); int[] ms = e.motifs.clone(); int tries = 0; do { ms[j] = r.nextInt(AbsWorld.NM); tries++; } while ((ms[j] == e.motifs[j] || W.w.lex.effect[ms[j]] == W.w.lex.effect[e.motifs[j]]) && tries < 50);
            AbsWorld.Ex ec = W.trainable(W.w.render(e.type, ms, new int[e.K])); if (ec.hasHeld) continue; Tri t = new Tri(); t.base = item(e, x0); t.var = item(ev, x0); t.con = item(ec, x0); t.K = e.K; out.add(t); } return out; }
    /** organisation d'une époque ; D1 est trié globalement par longueur au niveau de toutes les époques (voir sequence). */
    static List<List<Seg05.Item>> blocks(List<Tri> ts, String D) { List<List<Seg05.Item>> b = new ArrayList<>(); for (Tri t : ts) switch (D) {
            case "D2": b.add(Arrays.asList(t.base, t.var)); b.add(Collections.singletonList(t.con)); break;
            case "D3": b.add(Arrays.asList(t.base, t.con)); b.add(Collections.singletonList(t.var)); break;
            default: b.add(Collections.singletonList(t.base)); b.add(Collections.singletonList(t.var)); b.add(Collections.singletonList(t.con)); } return b; }
    /** séquence complète d'entraînement pour `epochs` époques. D0/D2/D3 : blocs mélangés par époque ; D1 : tous les éléments triés par longueur (K du triplet), ordre aléatoire à K égal. */
    static List<Seg05.Item> sequence(List<Tri> ts, String D, int epochs, Random r) { List<Seg05.Item> seq = new ArrayList<>();
        if (D.equals("D1")) { List<Object[]> all = new ArrayList<>(); for (int e = 0; e < epochs; e++) for (Tri t : ts) for (Seg05.Item it : new Seg05.Item[] { t.base, t.var, t.con }) all.add(new Object[] { t.K, r.nextDouble(), it }); all.sort((p, q) -> { int c = Integer.compare((Integer) p[0], (Integer) q[0]); return c != 0 ? c : Double.compare((Double) p[1], (Double) q[1]); }); for (Object[] o : all) seq.add((Seg05.Item) o[2]); return seq; }
        for (int e = 0; e < epochs; e++) { List<List<Seg05.Item>> b = blocks(ts, D); Collections.shuffle(b, r); for (List<Seg05.Item> bl : b) seq.addAll(bl); } return seq; }
    /** entraînement sur une séquence ordonnée (lots de 32 consécutifs) + 16 expériences T2 en ligne (identiques entre régimes en loi). */
    void trainSeq(Seg05.Model m, List<Seg05.Item> seq, int fromIdx, int upd, Random r, int stepOffset) { int p = fromIdx; for (int st = 0; st < upd; st++) { m.psU.zeroGrad(); m.psO.zeroGrad(); int n = 0;
            for (int b = 0; b < 32; b++) { Seg05.Item it = seq.get(p++ % seq.size()); Tape.reset(); Tape.backward(m.lossOn(it.x0, it.L, it.from, it.to, it.target, r, -1)); n++; m.t1++; }
            for (int b = 0; b < 16; b++) { Seg05.Item it = W.t2Item(m, r, 1, 4); Tape.reset(); Tape.backward(m.lossOn(it.x0, it.L, it.from, it.to, it.target, r, -1)); n++; m.t2++; }
            double lr = 1e-3 * Math.min(1.0, (stepOffset + st + 1) / 100.0); Seg05.step(m.psU, n, lr); Seg05.step(m.psO, n, lr); } }

    // ================================================================ évaluations sensibles à la segmentation et à la profondeur
    /** exactitude à K exact pour les 3 parenthésages (0 aléatoire, 1 gauche, 2 équilibré). */
    double[] accK(Seg05.Model m, int K, int N, long seed) { Random r = new Random(seed), rb = new Random(seed + 1); double[] ok = new double[3]; for (int i = 0; i < N; i++) { AbsWorld.Ex e = W.trainable(W.w.gen(r, 0, K, K)); int[] L = Seg05.letters(e); int x0 = r.nextInt(6); int tgt = W.exec(x0, L, 0, L.length); int[] u = m.lib.parse(L, 0, L.length, null, -1); long sd = rb.nextLong(); for (int br = 0; br < 3; br++) if (Seg05Diag.predictUnits(m, x0, u, br, new Random(sd)) == tgt) ok[br]++; } for (int b = 0; b < 3; b++) ok[b] /= N; return ok; }
    /** exactitude par profondeur d'arbre (parenthésage aléatoire, découpage propre), K = 1…10 mélangés. */
    String byDepth(Seg05.Model m, int N, long seed) { Random r = new Random(seed), rb = new Random(seed + 1); int[] ok = new int[12], n = new int[12]; for (int i = 0; i < N; i++) { int K = 1 + r.nextInt(10); AbsWorld.Ex e = W.trainable(W.w.gen(r, 0, K, K)); int[] L = Seg05.letters(e); int x0 = r.nextInt(6); int[] u = m.lib.parse(L, 0, L.length, null, -1); long sd = rb.nextLong(); int d = Math.min(11, Seg05Diag.treeDepth(0, u.length + 1, new Random(sd))); n[d]++; if (Seg05Diag.predictUnits(m, x0, u, 0, new Random(sd)) == W.exec(x0, L, 0, L.length)) ok[d]++; }
        StringBuilder sb = new StringBuilder(); int a = 0, an = 0, c = 0, cn = 0, e2 = 0, en = 0; for (int d = 1; d < 12; d++) { if (d <= 4) { a += ok[d]; an += n[d]; } else if (d <= 6) { c += ok[d]; cn += n[d]; } else { e2 += ok[d]; en += n[d]; } }
        return "profondeur<=4=" + f3(a / (double) Math.max(1, an)) + " 5-6=" + f3(c / (double) Math.max(1, cn)) + " >=7=" + f3(e2 / (double) Math.max(1, en)) + " (n " + an + "/" + cn + "/" + en + ")"; }
    String evalAll(Seg05.Model m) { StringBuilder sb = new StringBuilder(); double[] b = W.bounds(m, 200, 1061); double[] t3b = W.t3(m, 200, 1041, 8); double[] su = W.substitution(m, 200, 1071);
        sb.append("BIBLIOTHEQUE candidats_actifs=").append(m.lib.activeCandidates()).append(" vrais_mots_actifs=").append(trueActive(m)).append("/").append(W.trueWords.size()).append('\n');
        sb.append("DECOUPAGE F1_frontieres=").append(f3(b[0])).append(" unites/mots=").append(f3(b[1])).append('\n');
        sb.append("T3_BUDGET8 reussite=").append(f3(t3b[0])).append(" hasard=").append(f3(t3b[1])).append('\n');
        sb.append("SUBSTITUTION meme_effet_inchange=").append(f3(su[0])).append(" ressemblant_effet_different_correct=").append(f3(su[1])).append('\n');
        sb.append("ACC_K_EXACT[aleatoire/gauche/equilibre]"); for (int K : new int[] { 1, 2, 3, 4, 6, 8, 10 }) { double[] a = accK(m, K, 200, 9000 + K); sb.append(" K").append(K).append("=").append(f3(a[0])).append("/").append(f3(a[1])).append("/").append(f3(a[2])); } sb.append('\n');
        sb.append("PROFONDEUR_ARBRE ").append(byDepth(m, 1000, 9100)).append('\n'); return sb.toString(); }

    // ================================================================ exécutions
    static List<int[]> proposals(Seg05 W, String src, long init, long lex, int N) { Random rp = new Random(lex * 1000 + 1); List<int[]> prop = new ArrayList<>(); for (int i = 0; i < 2000; i++) prop.add(Seg05.letters(W.trainable(W.w.gen(rp, 0, 1, 4))));
        List<int[]> stat = Seg05.statCandidates(prop, N); return src.equals("STAT") ? stat : Seg05.randCandidates(prop, stat, new Random(lex * 1000 + init + 2)); }

    /** SEG-05 : cond = SRC_SCHED avec SRC ∈ {STAT, RAND}, SCHED ∈ {single (2 rondes, abandon), iter (5 rondes, abandon), reorg (5 rondes, toutes opérations)}. */
    static void seg05(String cond, long init, long lex, int upd, int N) { long t0 = System.currentTimeMillis(); Seg05 W = new Seg05(lex); Seg06 x = new Seg06(W); String[] cs = cond.split("_"); String src = cs[0], sched = cs[1];
        Seg05.Model m = new Seg05.Model(W, src.equals("STAT") ? "S2" : "S3", init); for (int[] c : proposals(W, src, init, lex, N)) m.lib.add(c, src.equals("STAT") ? "statistique" : "aleatoire");
        System.out.println("SEG05 cond=" + cond + " init=" + init + " lex=" + lex + " upd=" + upd + " N=" + N + " candidats_initiaux=" + m.lib.activeCandidates() + " vrais_mots=" + x.trueActive(m));
        Opts o = new Opts(); int rounds; if (sched.equals("single")) { rounds = 2; o.valPerRound = 400; } else { rounds = 5; o.valPerRound = 160; } if (sched.equals("reorg")) { o.merge = o.split = o.domain = o.modify = true; }
        Random r = new Random(init * 104729L + lex); int blocks = rounds + 1, per = upd / blocks; Map<Integer, Integer> validatedAt = new HashMap<>(); int done = 0;
        for (int k = 0; k < blocks; k++) { int u = k == blocks - 1 ? upd - done : per; W.train(m, u, r, done, false, null); done += u; if (k < rounds) { Set<Integer> before = new HashSet<>(validatedAt.keySet()); System.out.println("RONDE " + (k + 1) + " apres_maj=" + done + " " + x.reorgRound(m, lex * 100 + init * 10 + k, o, before)); for (int a : x.activeSet(m)) validatedAt.putIfAbsent(a, k + 1); for (int a : new ArrayList<>(validatedAt.keySet())) if (!m.lib.active.get(a)) validatedAt.remove(a); } }
        System.out.println("COUTS secs_entrainement=" + (System.currentTimeMillis() - t0) / 1000 + " requetes_env=" + m.envQueries + " requetes_experiences_reorganisation=" + x.expQueries + " compositions=" + m.compose);
        System.out.print(x.evalAll(m)); System.out.println(W.fewShot(m, 20, 200, lex * 10 + 5));
        // changement du monde : 3 motifs changent d'effet ; conservation des autres unités, remise en question des unités touchées
        x.worldChange(m, sched, init, lex, o); System.out.println("TOTAL_SECS " + (System.currentTimeMillis() - t0) / 1000); }

    void worldChange(Seg05.Model m, String sched, long init, long lex, Opts o) { Random rc = new Random(lex * 7 + init); List<Integer> mot = new ArrayList<>(); for (int q = 0; q < AbsWorld.NM; q++) mot.add(q); Collections.shuffle(mot, rc); Set<Integer> changed = new HashSet<>(mot.subList(0, 3));
        Set<Integer> before = activeSet(m); Map<Integer, Boolean> touched = new HashMap<>(); for (int u : before) touched.put(u, touches(m.lib.seq.get(u), changed));
        int[] old = W.w.lex.effect.clone(); for (int q : changed) W.w.lex.effect[q] = (W.w.lex.effect[q] + 1 + rc.nextInt(5)) % 6;
        double pre = accK(m, 3, 200, 9203)[0]; Random r = new Random(init * 7 + lex + 99); int per = 300; Set<Integer> vb = new HashSet<>(before);
        for (int k = 0; k < 3; k++) { W.train(m, per, r, 3000 + k * per, false, null); if (!sched.equals("single") || k == 2) System.out.println("CHANGEMENT_RONDE " + (k + 1) + " " + reorgRound(m, lex * 1000 + init * 10 + k, o, vb)); }
        int keptUntouched = 0, nUntouched = 0, okUntouched = 0, keptTouched = 0, nTouched = 0, okTouched = 0; Random rb = new Random(5);
        for (int u : before) { int[] s = m.lib.seq.get(u); boolean ok = true; for (int x0 = 0; x0 < 6; x0++) if (m.predict(x0, s, 0, s.length, rb) != W.exec(x0, s, 0, s.length)) ok = false;
            if (touched.get(u)) { nTouched++; if (m.lib.active.get(u)) { keptTouched++; if (ok) okTouched++; } } else { nUntouched++; if (m.lib.active.get(u)) { keptUntouched++; if (ok) okUntouched++; } } }
        System.out.println("CHANGEMENT_MONDE motifs=" + changed + " K3_avant_adaptation=" + f3(pre) + " K3_apres=" + f3(accK(m, 3, 200, 9203)[0]) + " | unites_non_touchees: conservees=" + keptUntouched + "/" + nUntouched + " fonctionnellement_correctes=" + okUntouched
            + " | unites_touchees: conservees=" + keptTouched + "/" + nTouched + " correctes_si_conservees=" + okTouched + " | T3_BUDGET8=" + f3(W.t3(m, 200, 1041, 8)[0]) + " vrais_mots_actifs=" + trueActive(m));
        System.arraycopy(old, 0, W.w.lex.effect, 0, old.length); }
    boolean touches(int[] s, Set<Integer> changed) { for (int ci = 0; ci < W.w.lex.code.size(); ci++) { int mo = W.w.lex.motifOfCode.get(ci); if (mo < 0 || !changed.contains(mo)) continue; int[] c = W.w.lex.code.get(ci); for (int i = 0; i + c.length <= s.length; i++) if (Arrays.equals(Arrays.copyOfRange(s, i, i + c.length), c)) return true; } return false; }

    /** DEV-SEG : D ∈ {D0, D1, D2, D3} ; lib ∈ {S2 (proposition statistique + sélection unique), S4 (mots exacts, privilégié)}. */
    static void dev(String D, String lib, long init, long lex, int upd, int N) { long t0 = System.currentTimeMillis(); Seg05 W = new Seg05(lex); Seg06 x = new Seg06(W); Seg05.Model m = new Seg05.Model(W, lib, init);
        if (lib.equals("S2")) for (int[] c : proposals(W, "STAT", init, lex, N)) m.lib.add(c, "statistique"); else for (int[] t : W.trueWords) m.lib.add(t, "privilegie");
        List<Tri> ts = x.triplets(lex * 100 + 7, 4000, 1, 6); int epochs = (int) Math.ceil(upd * 32.0 / (3 * ts.size())); Random ro = new Random(lex * 13 + init); List<Seg05.Item> seq = sequence(ts, D, epochs, ro);
        Map<String, Integer> expo = new HashMap<>(); for (int i = 0; i < upd * 32; i++) expo.merge(System.identityHashCode(seq.get(i)) + "", 1, Integer::sum);
        System.out.println("DEVSEG D=" + D + " lib=" + lib + " init=" + init + " lex=" + lex + " upd=" + upd + " triplets=" + ts.size() + " epoques=" + epochs + " elements_distincts_vus=" + expo.size() + " K_triplets=1-6");
        Random r = new Random(init * 104729L + lex); int done = 0; boolean select = lib.equals("S2");
        for (int k = 0; k < 3; k++) { int u = upd / 3; x.trainSeq(m, seq, done * 32, u, r, done); done += u; if (select && k < 2) System.out.println("SELECTION ronde=" + (k + 1) + " " + W.selectRound(m, lex * 10 + k, true) + " candidats_actifs=" + m.lib.activeCandidates()); }
        System.out.println("COUTS secs_entrainement=" + (System.currentTimeMillis() - t0) / 1000 + " exemples_T1=" + m.t1 + " experiences_T2=" + m.t2 + " compositions=" + m.compose);
        System.out.print(x.evalAll(m)); System.out.println("TOTAL_SECS " + (System.currentTimeMillis() - t0) / 1000); }

    public static void main(String[] a) { if (a[0].equals("seg05")) seg05(a[1], Long.parseLong(a[2]), Long.parseLong(a[3]), Integer.parseInt(a[4]), Integer.parseInt(a[5]));
        else if (a[0].equals("dev")) dev(a[1], a[2], Long.parseLong(a[3]), Long.parseLong(a[4]), Integer.parseInt(a[5]), Integer.parseInt(a[6])); else throw new IllegalArgumentException(a[0]); }
}
