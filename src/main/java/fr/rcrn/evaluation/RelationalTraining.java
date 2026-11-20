package fr.rcrn.evaluation;

import fr.rcrn.math.Operation;
import fr.rcrn.math.TypedValue;
import fr.rcrn.neural.CestModel;
import fr.rcrn.neural.ModelTrainer;
import fr.rcrn.neural.LossFunctions;
import fr.rcrn.neural.ad.Mat;
import fr.rcrn.neural.ad.Ops;
import fr.rcrn.reasoning.CestReasoner;
import fr.rcrn.world.cest.*;

import java.util.*;

/**
 * Fiabiliser l'apprentissage de la pertinence relationnelle (pré-enregistrement RELATIONAL_RELIABILITY_PREREGISTRATION.md).
 *  - partenaires d'un épisode : P1 distracteurs ajoutés, P2 identifiants permutés (ordre des faits et sujets de même unité), P3 relation pertinente modifiée ;
 *  - contrainte d'invariance : P1 et P2 PRÉSERVENT la solution (même trace de référence ; aucune étiquette propre au partenaire) ; on impose la cohérence des
 *    distributions de décision (compétence, pointeur A, pointeur B) avec correspondance EXPLICITE des candidats ; P3 CHANGE la solution : le partenaire reçoit
 *    sa propre trace de référence (supervision ordinaire), aucune cohérence avec le graphe de base.
 */
public final class RelationalTraining {
    private RelationalTraining() { }

    /** Mode de supervision des partenaires. */
    public enum Mode {
        /** Aucun partenaire (A2, B2, D). */
        NONE,
        /** C, E : cohérence (sans étiquette) pour P1 et P2 ; supervision de P3. */
        CONSISTENCY,
        /** Contrôle C′ : partenaires P1, P2, P3 SUPERVISÉS (étiquette), sans cohérence. */
        SUPERVISED_AUGMENTATION
    }

    /** Partenaire : scénario transformé et correspondance {@code perm[i]} = position dans le partenaire du fait i de la base (null = identité). */
    public record Partner(CestScenario sc, int[] perm) { }

    // ------------------------------------------------------------------------------------------------------ partenaires
    static CestScenario copy(CestScenario b) {
        CestScenario c = new CestScenario(b.family, b.domain, b.goalConcept, b.goalSubject);
        c.facts.addAll(b.facts);
        for (int[] e : b.follows) c.follows.add(e.clone());
        for (int[] e : b.cross) c.cross.add(e.clone());
        c.gold.addAll(b.gold);
        c.answer = b.answer; c.answerFact = b.answerFact; c.conventionOp = b.conventionOp; c.explicitOperatorGiven = b.explicitOperatorGiven; c.depth = b.depth;
        c.diagAbout.addAll(b.diagAbout);
        return c;
    }

    private static String goalUnit(CestScenario b) {
        for (CestFact f : b.facts) if (f.subject.equals(b.goalSubject) && f.value != null && f.value.unit() != null) return f.value.unit();
        return null;
    }

    /** P1 : ajoute 1 à 3 faits SANS relation pertinente (modificateurs de même forme, hors chaîne, ou bases d'autres sujets). Indices des faits existants inchangés. */
    public static Partner distractors(CestScenario b, Random r) {
        String unit = goalUnit(b);
        if (unit == null) return null;
        CestScenario c = copy(b);
        boolean explicit = "EXPLICIT".equals(b.family);
        List<String> words = explicit ? List.of("OP_ADD", "OP_SUB") : List.of("REL_PLUS", "REL_MINUS", "TAKEN_AWAY", "ADDED_TO");
        List<String> others = new ArrayList<>();
        for (String s : CestVocabulary.PHYS_TRAIN.keySet()) if (!s.equals(b.goalSubject)) others.add(s);
        int k = 1 + r.nextInt(3);
        for (int i = 0; i < k; i++) {
            if (r.nextBoolean() || others.isEmpty()) {
                TypedValue v = TypedValue.quantity(1 + r.nextInt(20), unit);
                c.facts.add(new CestFact(explicit ? CestVocabulary.EXPR : CestVocabulary.AJUST, words.get(r.nextInt(words.size())), CestVocabulary.num(v.number()), CestVocabulary.unitConcept(unit), v));
            } else {
                String s2 = others.get(r.nextInt(others.size()));
                String u2 = CestVocabulary.PHYS_TRAIN.get(s2);
                TypedValue v = TypedValue.quantity(3 + r.nextInt(28), u2);
                c.facts.add(new CestFact(s2, CestVocabulary.HAS_VALUE, CestVocabulary.num(v.number()), CestVocabulary.unitConcept(u2), v));
            }
        }
        return new Partner(c, null);
    }

    /** P2 : identifiants permutés = nouvel ordre des faits (donc nouveaux identifiants de nœud) et, si possible, échange de sujets de MÊME unité. */
    public static Partner permuted(CestScenario b, Random r) {
        int n = b.facts.size();
        Integer[] p = new Integer[n];
        for (int i = 0; i < n; i++) p[i] = i;
        Collections.shuffle(Arrays.asList(p), r);
        int[] perm = new int[n];
        for (int i = 0; i < n; i++) perm[i] = p[i];                      // fait i de la base -> position perm[i]
        String unit = goalUnit(b);
        Map<String, String> swap = new HashMap<>();
        if (unit != null && r.nextBoolean()) {
            List<String> same = new ArrayList<>();
            for (Map.Entry<String, String> e : CestVocabulary.PHYS_TRAIN.entrySet()) if (e.getValue().equals(unit)) same.add(e.getKey());
            if (same.size() > 1 && same.contains(b.goalSubject)) {
                int shift = 1 + r.nextInt(same.size() - 1);
                for (int i = 0; i < same.size(); i++) swap.put(same.get(i), same.get((i + shift) % same.size()));
            }
        }
        CestScenario c = new CestScenario(b.family, b.domain, b.goalConcept, swap.getOrDefault(b.goalSubject, b.goalSubject));
        CestFact[] fs = new CestFact[n];
        for (int i = 0; i < n; i++) { CestFact f = b.facts.get(i); fs[perm[i]] = swap.containsKey(f.subject) ? new CestFact(swap.get(f.subject), f.predicate, f.valueConcept, f.unitConcept, f.value) : f; }
        c.facts.addAll(Arrays.asList(fs));
        for (int[] e : b.follows) c.follows.add(new int[] { perm[e[0]], perm[e[1]] });
        for (int[] e : b.cross) c.cross.add(new int[] { perm[e[0]], perm[e[1]] });
        for (GoldStep g : b.gold) c.gold.add(new GoldStep(g.skill, g.op, remap(g.a, perm), remap(g.b, perm), g.result));
        c.answer = b.answer; c.answerFact = b.answerFact < 0 ? -1 : perm[b.answerFact]; c.conventionOp = b.conventionOp; c.explicitOperatorGiven = b.explicitOperatorGiven; c.depth = b.depth;
        for (int i : b.diagAbout) c.diagAbout.add(perm[i]);
        return new Partner(c, perm);
    }

    private static int remap(int ref, int[] perm) { return ref >= 0 ? perm[ref] : ref; }

    /** P3 : la relation du k-ième modificateur de la chaîne pertinente est supprimée ; la solution CHANGE (arrêt après k pas). Null si pas de chaîne. */
    public static CestScenario broken(CestScenario b, Random r) {
        if (b.depth < 1 || b.follows.isEmpty() || b.gold.size() < b.depth + 1) return null;
        int k = r.nextInt(b.depth);
        int cut = b.gold.get(k).b;
        if (cut < 0) return null;
        CestScenario c = copy(b);
        c.follows.removeIf(f -> f[0] == cut);
        if (c.follows.size() == b.follows.size()) return null;
        c.gold.clear();
        for (int i = 0; i < k; i++) c.gold.add(b.gold.get(i));
        int accRef = k == 0 ? b.gold.get(0).a : GoldStep.resultRef(k - 1);
        c.gold.add(new GoldStep("LOOKUP", Operation.NONE, accRef, GoldStep.NULL_REF, null));
        c.answer = k == 0 ? b.facts.get(b.gold.get(0).a).value : b.gold.get(k - 1).result;
        c.answerFact = -1;
        c.depth = k;
        return c;
    }

    // ------------------------------------------------------------------------------------------------------ perte d'invariance
    /**
     * Cohérence (cible = distribution de la BASE, sans gradient) : somme sur les pas de CE(cible, partenaire) pour la compétence et les deux pointeurs ;
     * les candidats sont appariés par identifiant (fait i -> fait perm[i]) ; la masse du partenaire sur des candidats non appariés (distracteurs) n'a pas
     * de cible : elle est repoussée parce que la cible lui attribue 0.
     */
    public static Mat invarianceLoss(CestReasoner.Episode base, CestReasoner.Episode partner, int[] perm) {
        List<Mat> parts = new ArrayList<>();
        int T = Math.min(base.stepPtrA.size(), partner.stepPtrA.size());
        for (int t = 0; t < T; t++) {
            Mat sb = base.stepSkillLogits.get(t), sp = partner.stepSkillLogits.get(t);
            if (sb != null && sp != null && sb.c == sp.c) parts.add(Ops.softCrossEntropyRows(sp, new double[][] { softmax(sb.v) }));
            pointerTerm(parts, base.stepPtrA.get(t), partner.stepPtrA.get(t), base.pointerNodes.get(t), partner.pointerNodes.get(t), perm);
            pointerTerm(parts, base.stepPtrB.get(t), partner.stepPtrB.get(t), base.pointerNodes.get(t), partner.pointerNodes.get(t), perm);
        }
        return parts.isEmpty() ? null : LossFunctions.sum(parts);
    }

    private static double[] softmax(double[] z) {
        double mx = Double.NEGATIVE_INFINITY, s = 0;
        for (double x : z) mx = Math.max(mx, x);
        double[] o = new double[z.length];
        for (int i = 0; i < z.length; i++) { o[i] = Math.exp(z[i] - mx); s += o[i]; }
        for (int i = 0; i < z.length; i++) o[i] /= s;
        return o;
    }

    private static void pointerTerm(List<Mat> parts, Mat pb, Mat pp, List<String> idsB, List<String> idsP, int[] perm) {
        Map<String, Integer> where = new HashMap<>();
        for (int j = 0; j < idsP.size(); j++) where.put(idsP.get(j), j);
        for (int i = 0; i < idsB.size(); i++) {
            double w = pb.v[i];
            if (w < 1e-6) continue;
            String id = idsB.get(i);
            if (perm != null && id.startsWith("F") && id.length() > 1 && Character.isDigit(id.charAt(1))) id = "F" + perm[Integer.parseInt(id.substring(1))];
            Integer j = where.get(id);
            if (j == null) continue;
            parts.add(LossFunctions.weighted(Ops.nll(pp, j), w));
        }
    }

    // ------------------------------------------------------------------------------------------------------ échantillons
    /**
     * Échantillons d'entraînement. {@code lambda} = poids de la cohérence. Les partenaires sont tirés à chaque passage (générateur propre au modèle : reproductible
     * à graine égale puisque chaque modèle est entraîné par un seul fil).
     */
    public static List<ModelTrainer.Sample> samples(CestModel m, List<CestSession> sessions, List<CestScenario> exposure, Mode mode, double lambda, long seed) {
        CestReasoner rr = new CestReasoner(m);
        Random r = new Random(31 * seed + 5);
        List<ModelTrainer.Sample> out = new ArrayList<>();
        for (CestSession s : sessions) {
            if (mode == Mode.NONE || s.episodes.size() != 1) out.add(() -> CestReasoner.sessionLoss(rr.runSession(s, CestReasoner.Mode.TRAIN, true, false)));
            else out.add(() -> partnered(rr, s.episodes.get(0), mode, lambda, r));
        }
        for (CestScenario e : exposure) out.add(() -> rr.groundingLoss(e));
        return out;
    }

    private static Mat partnered(CestReasoner rr, CestScenario b, Mode mode, double lambda, Random r) {
        CestReasoner.Episode base = rr.run(b, null, CestReasoner.Mode.TRAIN, false);
        List<Mat> l = new ArrayList<>();
        if (base.loss != null) l.add(base.loss);
        Partner p1 = distractors(b, r), p2 = permuted(b, r);
        CestScenario p3 = broken(b, r);
        for (Partner p : new Partner[] { p1, p2 }) {
            if (p == null) continue;
            CestReasoner.Episode ep = rr.run(p.sc(), null, CestReasoner.Mode.TRAIN, false);
            if (mode == Mode.CONSISTENCY) {
                Mat inv = invarianceLoss(base, ep, p.perm());
                if (inv != null) l.add(LossFunctions.weighted(inv, lambda));
            } else if (ep.loss != null) l.add(ep.loss);
        }
        if (p3 != null) { CestReasoner.Episode e3 = rr.run(p3, null, CestReasoner.Mode.TRAIN, false); if (e3.loss != null) l.add(e3.loss); }
        return LossFunctions.sum(l);
    }
}
