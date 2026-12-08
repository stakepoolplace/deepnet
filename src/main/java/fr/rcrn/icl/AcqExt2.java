package fr.rcrn.icl;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — ACQ-EXT2 : contenu des expériences vs curriculum pour intégrer une transformation réellement absente (PREREGISTRATION_V21_ACQEXT2.md).
 * Même monde, même réseau et mêmes évaluations qu'AcqExt (inchangé). Nouveautés :
 *  - Ensemble H de 4 transformations nouvelles TENUES À PART (choisies hors de old·c ∪ c·old, gloutonnement parmi les moins présentes comme sous-produits, tant que les étapes restent constructibles ; |H| ≤ 4 rapporté) : aucune expérience d'acquisition (ni le tampon ancien) n'a de produit dans H, ni comme résultat final ni comme
 *    résultat intermédiaire (tout sous-mot contigu — les parenthésages ne composent que des sous-mots contigus). Évaluation « inédite » : mots dont le produit ∈ H.
 *  - Données enrichies : 5 étapes (c depuis plusieurs états ; conséquences ; composition avec des connues ; c avec lui-même ; plusieurs nouvelles et anciennes), ensemble FIXE
 *    identique pour A1, A1r, A2, A3, A4 ; seul l'ordre change (curriculum = fenêtres exclusives proportionnelles aux tailles d'étape : expositions attendues identiques).
 *  - Conditions : A0 données initiales (filtrées par H) + rejeu ; A1 enrichi aléatoire ; A1r enrichi aléatoire + rejeu ; A2 enrichi curriculum ; A3 enrichi curriculum + rejeu ;
 *    A4 réentraînement complet ; A5 symbolique. Lot : 16 nouvelles (+ 16 anciennes si rejeu) — exposition aux nouvelles identique.
 *  - Intégration (§7) : mêmes données que A1r, parties figées : I_E (plongement de c seul), I_EH (+ lecture), I_EC1 (+ 1re couche de l'opérateur), I_EC2 (+ 2e couche),
 *    I_EC (+ opérateur entier, lecture figée) ; I_Eexh : plongement de c seul, supervision exhaustive, 5 redémarrages (borne de l'espace figé atteinte par optimisation).
 */
public final class AcqExt2 {
    static final int NH = 4, NS = 5; static final int[] STAGE_N = { 15, 32, 40, 48, 48 };
    static final String[] STAGE = { "c_depuis_etats", "consequences", "avec_connues", "avec_elle_meme", "plusieurs_nouvelles" };
    final AcqExt w; final long world; final Set<Integer> H = new LinkedHashSet<>(); final List<List<int[]>> stages = new ArrayList<>(); final List<int[]> enriched = new ArrayList<>(); final List<int[]> a0pool = new ArrayList<>();

    AcqExt2(long world) { this.world = world; w = new AcqExt(world); Random r = new Random(world * 31 + 5); List<Integer> nw = new ArrayList<>(); Set<Integer> coset = new HashSet<>(); for (int o : w.old) { coset.add(AcqExt.MUL[o][w.G[2]]); coset.add(AcqExt.MUL[w.G[2]][o]); } // H évite old·c ∪ c·old (sinon l'étape 1 « c depuis plusieurs états » serait impossible)
        for (int e = 0; e < AcqExt.NE; e++) if (!w.old.contains(e) && !coset.contains(e)) nw.add(e); if (nw.size() < NH) throw new IllegalStateException("H");
        // choix glouton et déterministe : éléments les moins présents comme produits de sous-mots dans les étapes, ajoutés tant que les 5 étapes restent constructibles
        Map<Integer, Integer> cont = new HashMap<>(); Random rs = new Random(world * 41 + 3); for (int st = 0; st < NS; st++) for (int t = 0; t < 3000; t++) { int[] x = stageWord(st, rs); Set<Integer> ps = new HashSet<>(); for (int lo = 0; lo < x.length; lo++) { int q = AcqExt.ID; for (int hi = lo; hi < x.length; hi++) { q = AcqExt.MUL[q][w.G[x[hi]]]; ps.add(q); } } for (int q : ps) cont.merge(q, 1, Integer::sum); }
        nw.sort(Comparator.comparingInt((Integer e) -> cont.getOrDefault(e, 0)).thenComparingInt(e -> e));
        for (int e : nw) { if (H.size() >= NH) break; H.add(e); if (!buildStages(new Random(world * 37 + 11))) H.remove(e); }
        if (H.isEmpty() || !buildStages(new Random(world * 37 + 11))) throw new IllegalStateException("aucun H constructible");
        Set<String> seen = new HashSet<>(); for (List<int[]> s : stages) for (int[] x : s) { enriched.add(x); seen.add(Arrays.toString(x)); }
        for (int[] x : w.acquisitionPool(world * 100 + 1, 96)) if (avoidsH(x)) a0pool.add(x);
        for (int[] x : enriched) w.poolStrings.add(Arrays.toString(x)); for (int[] x : a0pool) w.poolStrings.add(Arrays.toString(x)); }
    /** vrai si aucun sous-mot contigu n'a son produit dans H. */
    boolean avoidsH(int[] x) { for (int lo = 0; lo < x.length; lo++) { int s = AcqExt.ID; for (int hi = lo; hi < x.length; hi++) { s = AcqExt.MUL[s][w.G[x[hi]]]; if (H.contains(s)) return false; } } return true; }
    static int nc(int[] x) { int n = 0; for (int g : x) if (g == 2) n++; return n; }
    int[] old(Random r, int L) { return AcqExt.word(r, L, 2); }
    int[] cat(int[]... ps) { int n = 0; for (int[] p : ps) n += p.length; int[] o = new int[n]; int k = 0; for (int[] p : ps) for (int v : p) o[k++] = v; return o; }
    int[] stageWord(int s, Random r) { int[] C = { 2 }; switch (s) {
            case 0: return cat(old(r, r.nextInt(4)), C);
            case 1: { int a = r.nextInt(3), b = 1 + r.nextInt(2); return cat(old(r, a), C, old(r, b)); }
            case 2: { int t = 3 + r.nextInt(3), a = r.nextInt(t + 1); return cat(old(r, a), C, old(r, t - a)); }
            case 3: { int L = 2 + r.nextInt(4); return AcqExt.wordC(r, L, 2); }
            default: { int L = 5 + r.nextInt(3); return AcqExt.wordC(r, L, 2 + r.nextInt(2)); } } }
    boolean buildStages(Random r) { stages.clear(); Set<String> seen = new HashSet<>(); for (int s = 0; s < NS; s++) { List<int[]> st = new ArrayList<>(); int guard = 0; while (st.size() < STAGE_N[s]) { if (guard++ > 20000) return false; int[] x = stageWord(s, r); if (!avoidsH(x) || !seen.add(Arrays.toString(x))) continue; st.add(x); } stages.add(st); } return true; }

    // ---------------------------------------------------------------- échantillonnage
    interface Src { int[] draw(Random r, int st); }
    Src random(List<int[]> pool) { return (r, st) -> pool.get(r.nextInt(pool.size())); }
    /** curriculum : fenêtres exclusives proportionnelles aux tailles d'étape (expositions attendues par élément identiques à l'ordre aléatoire). */
    Src curriculum(int upd) { int tot = enriched.size(); int[] end = new int[NS]; int acc = 0; for (int s = 0; s < NS; s++) { acc += stages.get(s).size(); end[s] = (int) Math.round((double) upd * acc / tot); }
        return (r, st) -> { int s = 0; while (s < NS - 1 && st >= end[s]) s++; List<int[]> p = stages.get(s); return p.get(r.nextInt(p.size())); }; }

    // ---------------------------------------------------------------- entraînement avec parties sélectionnées
    static final class Cost { long upd, newEx, oldEx, params, secs, comps; }
    /** parts : "Ec" plongement de c seul, "Eall" tous les plongements, "C1", "C2" couches de l'opérateur, "H" lecture. */
    Cost train(AcqExt.Net n, Set<String> parts, Src src, boolean replay, List<int[]> buffer, int upd, long seed) { Random r = new Random(seed); Cost c = new Cost(); long t0 = System.currentTimeMillis(), c0 = n.compose;
        for (int st = 0; st < upd; st++) { n.psE.zeroGrad(); n.psC.zeroGrad(); n.psH.zeroGrad(); int nb = 0;
            for (int b = 0; b < 16; b++) { int[] x = src.draw(r, st); c.newEx++; nb++; Tape.reset(); Tape.backward(n.loss(n.tree(x, 0, x.length, r, 0), w.prod(x))); }
            if (replay) for (int b = 0; b < 16; b++) { int[] x = buffer.get(r.nextInt(buffer.size())); c.oldEx++; nb++; Tape.reset(); Tape.backward(n.loss(n.tree(x, 0, x.length, r, 0), w.prod(x))); }
            if (!parts.contains("Eall")) { if (parts.contains("Ec")) { for (int k = 0; k < 2 * AcqExt.D; k++) n.emb.E.g[k] = 0; } else n.psE.zeroGrad(); }
            for (Param p : n.psC.all()) if (!(parts.contains("C1") && p.name.startsWith("cmp.l1")) && !(parts.contains("C2") && p.name.startsWith("cmp.l2"))) Arrays.fill(p.g, 0);
            if (!parts.contains("H")) n.psH.zeroGrad();
            double lr = AcqExt.warm(st); stepIf(n.psE, nb, lr); stepIf(n.psC, nb, lr); stepIf(n.psH, nb, lr); }
        c.upd = upd; c.secs = (System.currentTimeMillis() - t0) / 1000; c.comps = n.compose - c0; c.params = paramCount(n, parts); return c; }
    /** Adam sur un magasin seulement si un de ses gradients est non nul (un magasin figé reste strictement inchangé). */
    static void stepIf(ParamStore ps, int n, double lr) { boolean any = false; for (Param p : ps.all()) { for (double g : p.g) if (g != 0) { any = true; break; } if (any) break; } if (any) AcqExt.step(ps, n, lr); }
    static long paramCount(AcqExt.Net n, Set<String> parts) { long k = 0; if (parts.contains("Eall")) k += n.count(n.psE); else if (parts.contains("Ec")) k += AcqExt.D; for (Param p : n.psC.all()) if ((parts.contains("C1") && p.name.startsWith("cmp.l1")) || (parts.contains("C2") && p.name.startsWith("cmp.l2"))) k += p.v.length; if (parts.contains("H")) k += n.count(n.psH); return k; }
    static void resetC(AcqExt.Net n, long seed) { Random ri = new Random(seed * 3 + 1); for (int k = 0; k < AcqExt.D; k++) n.emb.E.v[2 * AcqExt.D + k] = ri.nextGaussian() * 0.1; }

    // ---------------------------------------------------------------- évaluations supplémentaires
    /** compositions inédites : mots sur {a, b, c} (longueur 3–8) dont le produit ∈ H ; absents de l'entraînement. mode 0 aléatoire, 2 gauche. */
    double novel(AcqExt.Net n, int N, long seed, int mode) { Random r = new Random(seed), rb = new Random(seed + 1); int ok = 0, m = 0, guard = 0; while (m < N && guard++ < 2000000) { int[] x = AcqExt.word(r, 3 + r.nextInt(6), 3); if (!H.contains(w.prod(x)) || w.poolStrings.contains(Arrays.toString(x))) continue; m++; Tape.reset(); if (n.predict(n.tree(x, 0, x.length, rb, mode)) == w.prod(x)) ok++; } return m == 0 ? Double.NaN : (double) ok / m; }
    double cAlone(AcqExt.Net n) { Tape.reset(); return n.predict(n.leaf(2)) == w.G[2] ? 1 : 0; }
    /** exactitude sur les expériences d'acquisition elles-mêmes, par étape (apprentissage du contenu). */
    String perStage(AcqExt.Net n) { StringBuilder sb = new StringBuilder(); Random rb = new Random(3); for (int s = 0; s < NS; s++) { int ok = 0; for (int[] x : stages.get(s)) { Tape.reset(); if (n.predict(n.tree(x, 0, x.length, rb, 0)) == w.prod(x)) ok++; } sb.append(s == 0 ? "" : "/").append(AcqExt.f3((double) ok / stages.get(s).size())); } return sb.toString(); }
    String eval(AcqExt.Net n) { return AcqExt.fmt(w.evaluate(n)) + " | inedites_H aleatoire=" + AcqExt.f3(novel(n, 300, 21, 0)) + " gauche=" + AcqExt.f3(novel(n, 300, 21, 2)) + " c_seul=" + AcqExt.f3(cAlone(n)) + " | apprentissage_par_etape=" + perStage(n); }
    static String fmtCost(Cost c) { return "COUT mises_a_jour=" + c.upd + " exemples_nouveaux=" + c.newEx + " exemples_anciens_rejoues=" + c.oldEx + " parametres_mis_a_jour=" + c.params + " compositions=" + c.comps + " secs=" + c.secs; }

    String verify() { StringBuilder sb = new StringBuilder("monde=" + world + " fixe=" + w.fixed + " |<a,b>|=" + w.old.size() + " |<a,b,c>|=" + AcqExt.closure(w.G).size() + " H(tenues a part)=" + H + " c=" + w.G[2] + " (c dans H: " + H.contains(w.G[2]) + ")\n");
        List<int[]> cum = new ArrayList<>(); int viol = 0; for (int s = 0; s < NS; s++) { cum.addAll(stages.get(s)); for (int[] x : stages.get(s)) if (!avoidsH(x)) viol++; sb.append("   etape ").append(s + 1).append(" ").append(STAGE[s]).append(" n=").append(stages.get(s).size()).append(" candidats_c_coherents(etape seule)=").append(w.consistentCandidates(stages.get(s))).append(" (cumule)=").append(w.consistentCandidates(cum)).append('\n'); }
        int oldViol = 0; Random r = new Random(9); for (int t = 0; t < 20000; t++) if (!avoidsH(AcqExt.word(r, 1 + r.nextInt(6), 2))) oldViol++;
        sb.append("   violations H (enrichi)=").append(viol).append(" (anciens mots)=").append(oldViol).append(" | A0 filtre : ").append(a0pool.size()).append("/96 observations, candidats_coherents=").append(w.consistentCandidates(a0pool)).append(" | total enrichi=").append(enriched.size());
        return sb.toString(); }

    static Set<String> P(String... s) { return new HashSet<>(Arrays.asList(s)); }
    public static void main(String[] a) { if (a[0].equals("verify")) { for (int i = 1; i < a.length; i++) System.out.println(new AcqExt2(Long.parseLong(a[i])).verify()); return; }
        long init = Long.parseLong(a[0]), world = Long.parseLong(a[1]); int upd0 = Integer.parseInt(a[2]), updA = Integer.parseInt(a[3]); long t0 = System.currentTimeMillis(); AcqExt2 x = new AcqExt2(world); AcqExt w = x.w;
        System.out.println("ACQEXT2 init=" + init + " monde=" + world + " upd0=" + upd0 + " updA=" + updA); System.out.println(x.verify());
        AcqExt.Net base = new AcqExt.Net(init); List<int[]> buffer = new ArrayList<>(); w.trainOld(base, upd0, init, buffer);
        int bufViol = 0; for (int[] b : buffer) if (!x.avoidsH(b)) bufViol++; System.out.println("INITIAL anciennes=" + AcqExt.f3(w.acc(base, 300, 13, 2, 0)) + " tampon=" + buffer.size() + " violations_H_tampon=" + bufViol);
        Set<String> FULL = P("Eall", "C1", "C2", "H");
        Object[][] conds = { { "A0", FULL, x.random(x.a0pool), true }, { "A1", FULL, x.random(x.enriched), false }, { "A1r", FULL, x.random(x.enriched), true }, { "A2", FULL, x.curriculum(updA), false }, { "A3", FULL, x.curriculum(updA), true },
            { "I_E", P("Ec"), x.random(x.enriched), true }, { "I_EH", P("Ec", "H"), x.random(x.enriched), true }, { "I_EC1", P("Ec", "C1"), x.random(x.enriched), true }, { "I_EC2", P("Ec", "C2"), x.random(x.enriched), true }, { "I_EC", P("Ec", "C1", "C2"), x.random(x.enriched), true } };
        for (Object[] c : conds) { AcqExt.Net n = new AcqExt.Net(init); n.copyFrom(base); resetC(n, init); @SuppressWarnings("unchecked") Set<String> parts = (Set<String>) c[1]; Cost k = x.train(n, parts, (Src) c[2], (Boolean) c[3], buffer, updA, init * 29 + 7);
            System.out.println("COND " + c[0] + " | " + x.eval(n) + " | " + fmtCost(k)); }
        { double best = -1; String bestS = ""; long secs = 0; for (int rs = 0; rs < 5; rs++) { AcqExt.Net n = new AcqExt.Net(init); n.copyFrom(base); resetC(n, init * 100 + rs); Cost k = x.train(n, P("Ec"), (r, st) -> { int[] y; do y = AcqExt.word(r, 1 + r.nextInt(6), 3); while (!x.avoidsH(y)); return y; }, false, buffer, updA, init * 31 + rs); secs += k.secs;
                AcqExt.Res e = w.evaluate(n); double sc = e.one + e.multi; if (sc > best) { best = sc; bestS = x.eval(n); } } System.out.println("COND I_Eexh (meilleur de 5 redemarrages, supervision exhaustive hors H) | " + bestS + " | COUT redemarrages=5 mises_a_jour=" + 5L * updA + " secs=" + secs); }
        { AcqExt.Net n = new AcqExt.Net(init + 1000); Random r = new Random(init * 7 + 3); long tA = System.currentTimeMillis(); long c0 = n.compose; int U = upd0 + updA;
            for (int st = 0; st < U; st++) { n.psE.zeroGrad(); n.psC.zeroGrad(); n.psH.zeroGrad(); for (int b = 0; b < 32; b++) { int[] y = b % 2 == 0 ? AcqExt.word(r, 1 + r.nextInt(6), 2) : x.enriched.get(r.nextInt(x.enriched.size())); Tape.reset(); Tape.backward(n.loss(n.tree(y, 0, y.length, r, 0), w.prod(y))); } double lr = AcqExt.warm(st); AcqExt.step(n.psE, 32, lr); AcqExt.step(n.psC, 32, lr); AcqExt.step(n.psH, 32, lr); }
            System.out.println("COND A4 | " + x.eval(n) + " | COUT mises_a_jour=" + U + " exemples_nouveaux=" + 16L * U + " exemples_anciens=" + 16L * U + " parametres_mis_a_jour=" + n.count(n.psE, n.psC, n.psH) + " compositions=" + (n.compose - c0) + " secs=" + (System.currentTimeMillis() - tA) / 1000); }
        { int c = w.symbolicInduce(x.stages.get(0)); System.out.println("COND A5 symbolique (etape 1 seule) : c_induit_exact=" + (c == w.G[2]) + " | toutes evaluations (dont inedites H) = " + (c == w.G[2] ? "1.000" : "echec") + " | COUT verifications=" + (24L * x.stages.get(0).size()) + " stockage=1 entier"); }
        System.out.println("TOTAL_SECS " + (System.currentTimeMillis() - t0) / 1000); }
}
