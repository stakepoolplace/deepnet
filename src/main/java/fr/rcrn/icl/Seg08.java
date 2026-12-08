package fr.rcrn.icl;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — CONS-UNIT (PREREGISTRATION_V21_CONSUNIT.md) : conservation et révision des UNITÉS conceptuelles lors d'un changement du monde (3 motifs changent d'effet).
 * Point de départ : modèle SEG-05 STAT_reorg (Seg06, inchangé ; reconstruit à l'identique). Adaptation : 3 rondes × 300 mises à jour sur le monde changé + révision selon la condition :
 *  C0  réorganisation GLOBALE actuelle (Seg06.reorgRound : toutes les unités réévaluées, fusion, subdivision, domaine, modification ; toutes les unités plastiques) ;
 *  C1  réorganisation LOCALE guidée par les erreurs de prédiction : détection = unités dont la prédiction isolée après le préfixe diffère de la conséquence observée
 *      (expériences comptées) ; seules les unités détectées sont réévaluées (utilité), modifiées (représentation réinitialisée), subdivisées/révisées ; seules elles sont plastiques
 *      (les autres plongements d'unités sont figés) ; l'opérateur reste plastique ;
 *  C2  C1 + rejeu diversifié : expériences anciennes stockées avant le changement (couverture équilibrée des unités), revérifiées par exécution avant rejeu (requêtes comptées) ;
 *  C3  C0 + le même rejeu (contrôle) ;
 *  CO  C1 avec la liste EXACTE des unités touchées (oracle) ;
 *  CT  entraînement seul, sans révision (référence : « préserver en empêchant la révision » n'est pas un succès).
 * Mesures : unités touchées (vérité du générateur, évaluation seulement) corrigées (actives et correctes) / abandonnées / fausses ; unités non touchées CORRECTES AVANT
 * le changement : conservées et correctes ; regroupements touchés (conséquences indirectes) ; détection (rappel/précision) ; K3 sur flux avec/sans motif changé ; coûts.
 */
public final class Seg08 {
    static String f3(double x) { return String.format(Locale.US, "%.3f", x); }
    final Seg05 W; final Seg06 x; long detQueries = 0, replayQueries = 0;
    Seg08(Seg05 W) { this.W = W; this.x = new Seg06(W); }

    /** reconstruction du modèle STAT_reorg de SEG-05 (même code que Seg06.seg05 jusqu'à la fin de l'entraînement). */
    Seg05.Model build(long init, long lex, int upd, int N) { Seg05.Model m = new Seg05.Model(W, "S2", init); for (int[] c : Seg06.proposals(W, "STAT", init, lex, N)) m.lib.add(c, "statistique");
        Seg06.Opts o = reorgOpts(); int rounds = 5; Random r = new Random(init * 104729L + lex); int blocks = rounds + 1, per = upd / blocks; int done = 0; Set<Integer> vb = new HashSet<>();
        for (int k = 0; k < blocks; k++) { int u = k == blocks - 1 ? upd - done : per; W.train(m, u, r, done, false, null); done += u; if (k < rounds) x.reorgRound(m, lex * 100 + init * 10 + k, o, vb); } return m; }
    static Seg06.Opts reorgOpts() { Seg06.Opts o = new Seg06.Opts(); o.valPerRound = 160; o.merge = o.split = o.domain = o.modify = true; return o; }

    boolean isolatedCorrect(Seg05.Model m, int u, Random rb) { int[] s = m.lib.seq.get(u); for (int x0 = 0; x0 < 6; x0++) if (m.predict(x0, s, 0, s.length, rb) != W.exec(x0, s, 0, s.length)) return false; return true; }
    /** détection par erreurs de prédiction : pour les occurrences des unités dans le découpage de flux frais, prédiction isolée de l'unité après le préfixe (état observé) vs conséquence observée. */
    Set<Integer> detect(Seg05.Model m, Random r, int nStreams) { Map<Integer, int[]> c = new HashMap<>(); Random rb = new Random(r.nextLong());
        for (int i = 0; i < nStreams; i++) { int[] L = Seg05.letters(W.trainable(W.w.gen(r, 0, 1, 4))); List<Integer> ends = new ArrayList<>(); int[] u = m.lib.parse(L, 0, L.length, ends, -1); int x0 = r.nextInt(6);
            for (int k = 0; k < u.length; k++) { if (m.lib.isLetter(u[k])) continue; int st = k == 0 ? 0 : ends.get(k - 1), en = ends.get(k); int pre = W.exec(x0, L, 0, st), obs = W.exec(x0, L, 0, en); detQueries += 2; int pred = m.predict(pre, L, st, en, rb); int[] cc = c.computeIfAbsent(u[k], z -> new int[2]); cc[0]++; if (pred != obs) cc[1]++; } }
        Set<Integer> f = new HashSet<>(); for (Map.Entry<Integer, int[]> e : c.entrySet()) if (e.getValue()[0] >= 3 && e.getValue()[1] >= Math.max(1, (int) Math.ceil(0.25 * e.getValue()[0]))) f.add(e.getKey()); return f; }
    /** révision LOCALE des unités détectées : utilité (abandon si ≤ 0), modification de la représentation si la prédiction isolée est fausse, subdivision/domaine si incohérentes. */
    String localRevision(Seg05.Model m, Set<Integer> flagged, long seed) { List<Seg05.Item> val = W.valSet(m, seed * 7 + 1, 80); double[][] u = W.utilities(m, val); int ab = 0, mod = 0, sp = 0; Random rb = new Random(seed + 3);
        for (int f : flagged) { if (m.lib.isLetter(f) || !m.lib.active.get(f)) continue; if (u[0][f] + u[1][f] <= 0) { m.lib.abandon(f); ab++; continue; } if (!isolatedCorrect(m, f, rb)) { Random ri = new Random(seed * 31 + f); for (int k = 0; k < Seg05.D; k++) m.U.E.v[f * Seg05.D + k] = ri.nextGaussian() * 0.1; mod++; } }
        Map<Integer, Map<Integer, int[]>> byPrev = new HashMap<>(); Map<Integer, int[]> cons = x.consistency(m, new Random(seed + 5), 100, byPrev); for (int f : flagged) { int[] c = cons.get(f); if (c == null || c[0] < 4 || c[1] < Math.max(1, c[0] / 4)) continue; int[] s = m.lib.seq.get(f); for (int k = 1; k < s.length; k++) { m.lib.add(Arrays.copyOfRange(s, 0, k), "subdivision"); m.lib.add(Arrays.copyOfRange(s, k, s.length), "subdivision"); } sp++; }
        return "detectees=" + flagged.size() + " abandonnees=" + ab + " representation_modifiee=" + mod + " subdivisees=" + sp + " requetes_validation=" + val.size(); }

    /** tampon d'expériences anciennes (avant changement), couverture équilibrée des unités : au plus `per` items par unité, total ≤ cap. */
    List<Seg05.Item> buffer(Seg05.Model m, long seed, int cap, int per) { Random r = new Random(seed); Map<Integer, Integer> cnt = new HashMap<>(); List<Seg05.Item> b = new ArrayList<>();
        for (int t = 0; t < 30 * cap && b.size() < cap; t++) { Seg05.Item it = W.t1Item(r, 1, 4); int[] u = m.lib.parse(it.L, 0, it.L.length, null, -1); boolean useful = false; for (int v : u) if (!m.lib.isLetter(v) && cnt.getOrDefault(v, 0) < per) useful = true; if (!useful) continue; for (int v : u) cnt.merge(v, 1, Integer::sum); b.add(it); } return b; }
    /** rejeu : items revérifiés par exécution dans le monde courant (1 requête chacun) ; seuls les items dont la conséquence stockée est encore valide sont rejoués. */
    List<Seg05.Item> verified(List<Seg05.Item> buf) { List<Seg05.Item> v = new ArrayList<>(); for (Seg05.Item it : buf) { replayQueries++; if (W.exec(it.x0, it.L, it.from, it.to) == it.target) v.add(it); } return v; }
    /** entraînement d'adaptation : 32 T1 + 16 T2 du monde changé (+ 16 rejeux si fournis) ; plastic = unités dont le plongement peut changer (null = toutes). */
    void adapt(Seg05.Model m, int upd, Random r, int stepOffset, List<Seg05.Item> replay, Set<Integer> plastic) { for (int st = 0; st < upd; st++) { m.psU.zeroGrad(); m.psO.zeroGrad(); int n = 0;
            for (int b = 0; b < 32; b++) { Seg05.Item it = W.t1Item(r, 1, 4); Tape.reset(); Tape.backward(m.lossOn(it.x0, it.L, it.from, it.to, it.target, r, -1)); n++; }
            for (int b = 0; b < 16; b++) { Seg05.Item it = W.t2Item(m, r, 1, 4); Tape.reset(); Tape.backward(m.lossOn(it.x0, it.L, it.from, it.to, it.target, r, -1)); n++; }
            if (replay != null && !replay.isEmpty()) for (int b = 0; b < 16; b++) { Seg05.Item it = replay.get(r.nextInt(replay.size())); Tape.reset(); Tape.backward(m.lossOn(it.x0, it.L, it.from, it.to, it.target, r, -1)); n++; }
            double lr = 1e-3 * Math.min(1.0, (stepOffset + st + 1) / 100.0); double[] saved = plastic == null ? null : m.U.E.v.clone(); Seg05.step(m.psU, n, lr); Seg05.step(m.psO, n, lr);
            if (saved != null) for (int u = 0; u < m.lib.seq.size(); u++) if (!plastic.contains(u)) System.arraycopy(saved, u * Seg05.D, m.U.E.v, u * Seg05.D, Seg05.D); } }

    /** exactitude K3 sur flux contenant (ou non) un motif changé. */
    double accK3(Seg05.Model m, Set<Integer> changed, boolean withChanged, int N, long seed) { Random r = new Random(seed), rb = new Random(seed + 1); int ok = 0, n = 0; for (int t = 0; t < 50 * N && n < N; t++) { AbsWorld.Ex e = W.trainable(W.w.gen(r, 0, 3, 3)); boolean has = false; for (int mo : e.motifs) if (changed.contains(mo)) has = true; if (has != withChanged) continue; int[] L = Seg05.letters(e); int x0 = r.nextInt(6); n++; if (m.predict(x0, L, 0, L.length, rb) == W.exec(x0, L, 0, L.length)) ok++; } return n == 0 ? Double.NaN : (double) ok / n; }

    static void run(String cond, long init, long lex, int upd, int N) { long t0 = System.currentTimeMillis(); Seg05 W = new Seg05(lex); Seg08 s = new Seg08(W); Seg05.Model m = s.build(init, lex, upd, N); long tBuild = (System.currentTimeMillis() - t0) / 1000;
        Random rc = new Random(lex * 7 + init); List<Integer> mot = new ArrayList<>(); for (int q = 0; q < AbsWorld.NM; q++) mot.add(q); Collections.shuffle(mot, rc); Set<Integer> changed = new HashSet<>(mot.subList(0, 3));
        Set<Integer> before = s.x.activeSet(m); Random rb0 = new Random(5); Map<Integer, Boolean> touched = new HashMap<>(), correctBefore = new HashMap<>(); for (int u : before) { touched.put(u, s.x.touches(m.lib.seq.get(u), changed)); correctBefore.put(u, s.isolatedCorrect(m, u, rb0)); }
        List<Seg05.Item> buf = (cond.equals("C2") || cond.equals("C3")) ? s.buffer(m, lex * 3 + init, 1000, 40) : null;
        int[] old = W.w.lex.effect.clone(); for (int q : changed) W.w.lex.effect[q] = (W.w.lex.effect[q] + 1 + rc.nextInt(5)) % 6;
        double preK3 = s.x.accK(m, 3, 200, 9203)[0]; List<Seg05.Item> replay = buf == null ? null : s.verified(buf);
        System.out.println("CONSUNIT cond=" + cond + " init=" + init + " lex=" + lex + " motifs_changes=" + changed + " unites_avant=" + before.size() + " touchees=" + touched.values().stream().filter(b -> b).count() + " correctes_avant=" + correctBefore.values().stream().filter(b -> b).count() + " secs_construction=" + tBuild
            + (buf == null ? "" : " tampon=" + buf.size() + " rejouables_apres_verification=" + replay.size()));
        Random r = new Random(init * 7 + lex + 99); int per = 300; Seg06.Opts o = reorgOpts(); Set<Integer> vb = new HashSet<>(before); int tp = 0, fp = 0, fn = 0;
        for (int k = 0; k < 3; k++) { boolean local = cond.equals("C1") || cond.equals("C2") || cond.equals("CO"); Set<Integer> flagged = null; String rev = "";
            if (local) { if (cond.equals("CO")) { flagged = new HashSet<>(); for (int u : s.x.activeSet(m)) if (s.x.touches(m.lib.seq.get(u), changed)) flagged.add(u); } else flagged = s.detect(m, new Random(lex * 1000 + init * 10 + k), 150);
                for (int u : s.x.activeSet(m)) { boolean t = s.x.touches(m.lib.seq.get(u), changed), f = flagged.contains(u); if (t && f) tp++; else if (f) fp++; else if (t) fn++; }
                rev = s.localRevision(m, flagged, lex * 1000 + init * 10 + k); }
            Set<Integer> plastic = null; if (local) { plastic = new HashSet<>(flagged); for (int u = 0; u < m.lib.seq.size(); u++) if (!before.contains(u)) plastic.add(u); }
            s.adapt(m, per, r, 3000 + k * per, replay, plastic);
            if (cond.equals("C0") || cond.equals("C3")) rev = s.x.reorgRound(m, lex * 1000 + init * 10 + k, o, vb);
            System.out.println("RONDE " + (k + 1) + " " + rev); }
        int nT = 0, tOk = 0, tAb = 0, tWrong = 0, nU = 0, uOk = 0, uAb = 0, nG = 0, gOk = 0, gAb = 0; Random rb = new Random(5);
        for (int u : before) { boolean act = m.lib.active.get(u), ok = act && s.isolatedCorrect(m, u, rb); boolean grouping = Seg07.category(W, m.lib.seq.get(u)) == 1;
            if (touched.get(u)) { nT++; if (ok) tOk++; else if (!act) tAb++; else tWrong++; if (grouping) { nG++; if (ok) gOk++; else if (!act) gAb++; } }
            else if (correctBefore.get(u)) { nU++; if (ok) uOk++; else if (!act) uAb++; } }
        System.out.println("UNITES_TOUCHEES n=" + nT + " corrigees(actives_correctes)=" + tOk + " abandonnees=" + tAb + " actives_fausses=" + tWrong + " | dont_regroupements(consequences_indirectes) n=" + nG + " corriges=" + gOk + " abandonnes=" + gAb);
        System.out.println("UNITES_NON_TOUCHEES_CORRECTES_AVANT n=" + nU + " conservees_correctes=" + uOk + " abandonnees=" + uAb + " | taux_conservation=" + f3(uOk / (double) Math.max(1, nU)) + " taux_correction=" + f3(tOk / (double) Math.max(1, nT)));
        System.out.println("DETECTION vrais_positifs=" + tp + " faux_positifs=" + fp + " manques=" + fn + " rappel=" + f3(tp / (double) Math.max(1, tp + fn)) + " precision=" + f3(tp / (double) Math.max(1, tp + fp)));
        System.out.println("PERFORMANCE K3_avant_adaptation=" + f3(preK3) + " K3_apres=" + f3(s.x.accK(m, 3, 200, 9203)[0]) + " K3_avec_motif_change=" + f3(s.accK3(m, changed, true, 200, 9301)) + " K3_sans_motif_change=" + f3(s.accK3(m, changed, false, 200, 9302)) + " T3_BUDGET8=" + f3(W.t3(m, 200, 1041, 8)[0]) + " vrais_mots_actifs=" + s.x.trueActive(m) + " candidats_actifs=" + m.lib.activeCandidates());
        System.out.println("COUTS requetes_detection=" + s.detQueries + " requetes_verification_rejeu=" + s.replayQueries + " requetes_experiences_reorganisation=" + s.x.expQueries + " maj_adaptation=" + 3 * per);
        System.arraycopy(old, 0, W.w.lex.effect, 0, old.length); System.out.println("TOTAL_SECS " + (System.currentTimeMillis() - t0) / 1000); }

    public static void main(String[] a) { run(a[0], Long.parseLong(a[1]), Long.parseLong(a[2]), Integer.parseInt(a[3]), Integer.parseInt(a[4])); }
}
