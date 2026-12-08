package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — ACQ-EXT3 : curriculum cumulatif pour intégrer une transformation nouvelle (PREREGISTRATION_V21_ACQEXT3.md). Monde, réseau (opérateur TREE adaptable), ensemble H tenu à
 * part et 5 étapes d'expériences enrichies : AcqExt / AcqExt2 (inchangés).
 * Plan factoriel ORDRE × MAINTIEN DES ANCIENNES ACQUISITIONS, à expériences IDENTIQUES (chaque expérience enrichie vue exactement E fois ; mêmes mises à jour) :
 *  ordre ∈ {MIX (mélange), SEQ (séquentiel strict par étape), CUM (cumulatif : les expositions d'une expérience de l'étape s réparties sur les étapes s…5 ; les expériences anciennes
 *  restent présentes jusqu'à la fin)} ; rejeu des anciennes acquisitions (mots sur {a, b}) ∈ {non, oui (16 par mise à jour)}.
 *  A0 = MIX, A1 = SEQ, A2 = CUM, A3 = CUM + rejeu ; contrôles MIXr, SEQr ; A4 = réentraînement conjoint (référence de coût).
 * Évaluations SÉPARÉES (aux 5 frontières d'étape et à la fin) : maîtrise de c (c seul, mots à un c), anciennes acquisitions, compositions mixtes (un c + anciens, produit ∉ H, inédites),
 * plusieurs occurrences de c (≥ 2 c, produit ∉ H, inédites), séquences INÉDITES dont le résultat fonctionnel était DÉJÀ CONNU (produit observé à l'entraînement, ∉ H), et
 * transformations fonctionnellement ABSENTES (produit ∈ H) ; exactitude sur les expériences de chaque étape (localisation de l'oubli).
 */
public final class AcqExt3 {
    final AcqExt2 x; final AcqExt w; final Set<Integer> knownProducts = new HashSet<>();
    AcqExt3(long world) { x = new AcqExt2(world); w = x.w; for (int[] y : x.enriched) addProducts(y); }
    void addProducts(int[] y) { for (int lo = 0; lo < y.length; lo++) { int s = AcqExt.ID; for (int hi = lo; hi < y.length; hi++) { s = AcqExt.MUL[s][w.G[y[hi]]]; knownProducts.add(s); } } }
    static final int E = 262; // 183 expériences × 262 ≈ 48 000 expositions ≈ 3 000 mises à jour de 16 (budget d'ACQ-EXT2)
    int[] lastStageSizes;

    // ---------------------------------------------------------------- organisation à expositions identiques
    List<int[]> organize(String order, Random r) { List<int[]> seq = new ArrayList<>(); int NS = AcqExt2.NS;
        if (order.equals("MIX")) { for (int e = 0; e < E; e++) seq.addAll(x.enriched); Collections.shuffle(seq, r); return seq; }
        List<List<int[]>> st = new ArrayList<>(); for (int s = 0; s < NS; s++) st.add(new ArrayList<>());
        for (int s = 0; s < NS; s++) for (int[] y : x.stages.get(s)) for (int e = 0; e < E; e++) { int target = order.equals("SEQ") ? s : s + (int) Math.round(e * (NS - 1 - s) / (double) (E - 1)); st.get(target).add(y); }
        lastStageSizes = new int[NS]; for (int s = 0; s < NS; s++) { List<int[]> l = st.get(s); lastStageSizes[s] = l.size(); Collections.shuffle(l, r); seq.addAll(l); } return seq; }
    /** fins d'étape (en mises à jour) d'après les tailles d'étape de la séquence organisée ; MIX : indices de SEQ (comparabilité). */
    int[] boundaries(int[] sizes, int perUpd) { int[] b = new int[AcqExt2.NS]; int acc = 0; for (int s = 0; s < AcqExt2.NS; s++) { acc += sizes != null ? sizes[s] : x.stages.get(s).size() * E; b[s] = (int) Math.ceil(acc / (double) perUpd); } return b; }

    // ---------------------------------------------------------------- évaluations séparées
    double accSet(AcqExt.Net n, int N, long seed, int kind) { Random r = new Random(seed), rb = new Random(seed + 1); int ok = 0, m = 0, guard = 0;
        while (m < N && guard++ < 3000000) { int[] y; switch (kind) {
                case 0: y = AcqExt.wordC(r, 3 + r.nextInt(6), 1); break;             // mixte : un c + anciens
                case 1: { int L = 3 + r.nextInt(6); y = AcqExt.wordC(r, L, 2 + r.nextInt(Math.min(3, L - 1))); break; } // plusieurs c (2–4, ≤ L)
                default: y = AcqExt.word(r, 3 + r.nextInt(6), 3); if (AcqExt2.nc(y) == 0) continue; }
            if (w.poolStrings.contains(Arrays.toString(y))) continue; int p = w.prod(y); boolean inH = x.H.contains(p);
            if (kind <= 1 && inH) continue; if (kind == 2 && (inH || !knownProducts.contains(p))) continue; if (kind == 3 && !inH) continue;
            m++; Tape.reset(); if (n.predict(n.tree(y, 0, y.length, rb, 0)) == p) ok++; } return m == 0 ? Double.NaN : (double) ok / m; }
    double accH(AcqExt.Net n, int N, long seed) { Random r = new Random(seed), rb = new Random(seed + 1); int ok = 0, m = 0, guard = 0; while (m < N && guard++ < 3000000) { int[] y = AcqExt.word(r, 3 + r.nextInt(6), 3); if (!x.H.contains(w.prod(y)) || w.poolStrings.contains(Arrays.toString(y))) continue; m++; Tape.reset(); if (n.predict(n.tree(y, 0, y.length, rb, 0)) == w.prod(y)) ok++; } return m == 0 ? Double.NaN : (double) ok / m; }
    String evalLine(AcqExt.Net n) { AcqExt.Res e = w.evaluate(n); return "c_seul=" + AcqExt.f3(x.cAlone(n)) + " nouvelle_1c=" + AcqExt.f3(e.one) + " compositions_2-3c=" + AcqExt.f3(e.multi) + " anciennes=" + AcqExt.f3(e.old) + " fermeture_min=" + AcqExt.f3(Math.min(e.slot13, Math.min(e.slot31, e.slot33))) + " mixtes_inedites=" + AcqExt.f3(accSet(n, 300, 31, 0)) + " plusieurs_c_inedites=" + AcqExt.f3(accSet(n, 300, 32, 1))
        + " inedites_resultat_connu=" + AcqExt.f3(accSet(n, 300, 33, 2)) + " absentes_H=" + AcqExt.f3(accH(n, 300, 34)) + " | par_etape=" + x.perStage(n); }

    // ---------------------------------------------------------------- entraînement
    void trainSeq(AcqExt.Net n, List<int[]> seq, boolean replay, List<int[]> buffer, long seed, int[] bnd, String name, long[] cost) { Random r = new Random(seed); int perUpd = 16; int upd = (int) Math.ceil(seq.size() / (double) perUpd); int nextB = 0; long t0 = System.currentTimeMillis(), c0 = n.compose;
        for (int st = 0; st < upd; st++) { n.psE.zeroGrad(); n.psC.zeroGrad(); n.psH.zeroGrad(); int nb = 0;
            for (int b = 0; b < perUpd && st * perUpd + b < seq.size(); b++) { int[] y = seq.get(st * perUpd + b); nb++; cost[1]++; Tape.reset(); Tape.backward(n.loss(n.tree(y, 0, y.length, r, 0), w.prod(y))); }
            if (replay) for (int b = 0; b < 16; b++) { int[] y = buffer.get(r.nextInt(buffer.size())); nb++; cost[2]++; Tape.reset(); Tape.backward(n.loss(n.tree(y, 0, y.length, r, 0), w.prod(y))); }
            double lr = AcqExt.warm(st); AcqExt.step(n.psE, nb, lr); AcqExt.step(n.psC, nb, lr); AcqExt.step(n.psH, nb, lr); cost[0]++;
            while (nextB < bnd.length && st + 1 == Math.min(bnd[nextB], upd)) { if (nextB < bnd.length - 1) System.out.println("ETAPE " + name + " fin_etape=" + (nextB + 1) + " maj=" + (st + 1) + " | " + evalLine(n)); nextB++; } }
        cost[3] = (System.currentTimeMillis() - t0) / 1000; cost[4] = n.compose - c0; }

    public static void main(String[] a) { long init = Long.parseLong(a[0]), world = Long.parseLong(a[1]); int upd0 = Integer.parseInt(a[2]); long t0 = System.currentTimeMillis(); AcqExt3 z = new AcqExt3(world); AcqExt w = z.w;
        System.out.println("ACQEXT3 init=" + init + " monde=" + world + " upd0=" + upd0 + " expositions_par_experience=" + E + " experiences_uniques=" + z.x.enriched.size()); System.out.println(z.x.verify());
        AcqExt.Net base = new AcqExt.Net(init); List<int[]> buffer = new ArrayList<>(); w.trainOld(base, upd0, init, buffer); System.out.println("INITIAL anciennes=" + AcqExt.f3(w.acc(base, 300, 13, 2, 0)) + " tampon=" + buffer.size() + " produits_connus=" + z.knownProducts.size() + " H=" + z.x.H);
        int[] bnd = z.boundaries(null, 16); System.out.println("FRONTIERES_ETAPES SEQ/MIX (maj) " + Arrays.toString(bnd));
        String[][] conds = { { "A0", "MIX", "0" }, { "MIXr", "MIX", "1" }, { "A1", "SEQ", "0" }, { "SEQr", "SEQ", "1" }, { "A2", "CUM", "0" }, { "A3", "CUM", "1" } };
        for (String[] c : conds) { AcqExt.Net n = new AcqExt.Net(init); n.copyFrom(base); AcqExt2.resetC(n, init); z.lastStageSizes = null; List<int[]> seq = z.organize(c[1], new Random(init * 13 + world)); long[] cost = new long[5]; int[] bc = z.boundaries(c[1].equals("MIX") ? null : z.lastStageSizes, 16);
            if (c[1].equals("CUM")) System.out.println("FRONTIERES_ETAPES CUM (maj) " + Arrays.toString(bc));
            z.trainSeq(n, seq, c[2].equals("1"), buffer, init * 29 + 7, bc, c[0], cost);
            System.out.println("COND " + c[0] + " ordre=" + c[1] + " rejeu_anciennes=" + c[2] + " | " + z.evalLine(n) + " | COUT mises_a_jour=" + cost[0] + " expositions_nouvelles=" + cost[1] + " experiences_uniques=" + z.x.enriched.size() + " repetitions=" + E + " anciennes_rejouees=" + cost[2] + " compositions=" + cost[4] + " secs=" + cost[3]); }
        { AcqExt.Net n = new AcqExt.Net(init + 1000); Random r = new Random(init * 7 + 3); long tA = System.currentTimeMillis(), c0 = n.compose; int U = upd0 + bnd[bnd.length - 1];
            for (int st = 0; st < U; st++) { n.psE.zeroGrad(); n.psC.zeroGrad(); n.psH.zeroGrad(); for (int b = 0; b < 32; b++) { int[] y = b % 2 == 0 ? AcqExt.word(r, 1 + r.nextInt(6), 2) : z.x.enriched.get(r.nextInt(z.x.enriched.size())); Tape.reset(); Tape.backward(n.loss(n.tree(y, 0, y.length, r, 0), w.prod(y))); } double lr = AcqExt.warm(st); AcqExt.step(n.psE, 32, lr); AcqExt.step(n.psC, 32, lr); AcqExt.step(n.psH, 32, lr); }
            System.out.println("COND A4 conjoint | " + z.evalLine(n) + " | COUT mises_a_jour=" + U + " exemples=" + 32L * U + " compositions=" + (n.compose - c0) + " secs=" + (System.currentTimeMillis() - tA) / 1000); }
        System.out.println("TOTAL_SECS " + (System.currentTimeMillis() - t0) / 1000); }
}
