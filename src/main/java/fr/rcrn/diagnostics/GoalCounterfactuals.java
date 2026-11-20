package fr.rcrn.diagnostics;

import fr.rcrn.math.*;
import fr.rcrn.world.cest.*;

import java.util.*;

/**
 * Contrefactuels SUPPLÉMENTAIRES (voisine de {@link Counterfactuals}, qu'elle ne modifie pas). Chaque transformation recalcule la trace de référence
 * par l'exécuteur typé (jamais par le modèle) et renvoie null si elle n'est pas applicable. Aucun jeton ni type de relation n'est ajouté au vocabulaire.
 */
public final class GoalCounterfactuals {
    private GoalCounterfactuals() { }

    private static CestScenario copy(CestScenario s, List<CestFact> facts, String goalSubject) {
        CestScenario n = new CestScenario(s.family, s.domain, s.goalConcept, goalSubject);
        n.facts.addAll(facts);
        n.follows.addAll(s.follows);
        n.cross.addAll(s.cross);
        n.depth = s.depth;
        return n;
    }

    /** Indices de faits de la chaîne pertinente : base + modificateurs des pas de calcul de la trace de référence. */
    public static Set<Integer> relevantFacts(CestScenario s) {
        Set<Integer> r = new HashSet<>();
        r.add(s.gold.get(0).a);
        for (GoldStep g : s.gold) if (g.skill.equals("ARITHMETIC") && g.b >= 0) r.add(g.b);
        return r;
    }

    // ------------------------------------------------------------------------------------------------ 1. identités inédites (jetons NEW)
    /** Classe ontologique -> jeton NEW de remplacement (même type de valeur / même unité). */
    private static String newToken(String t) {
        int i;
        if ((i = CestVocabulary.EVENTS_TRAIN.indexOf(t)) >= 0) return CestVocabulary.EVENTS_NEW.get(i);
        if ((i = CestVocabulary.ROLES_TRAIN.indexOf(t)) >= 0) return CestVocabulary.ROLES_NEW.get(i);
        String u = CestVocabulary.PHYS_TRAIN.get(t);
        if (u == null) return null;
        for (Map.Entry<String, String> e : CestVocabulary.PHYS_NEW.entrySet()) if (e.getValue().equals(u)) return e.getKey();
        return null;
    }

    /**
     * Remplace chaque sujet d'entraînement par un jeton NEW de la MÊME classe ontologique (jamais vu en raisonnement), mêmes relations, mêmes valeurs.
     * La trace est inchangée (positions identiques). Null si aucun sujet d'entraînement ou si la correspondance n'est pas injective (collision).
     */
    public static CestScenario renameToNew(CestScenario s) {
        Map<String, String> map = new LinkedHashMap<>();
        Set<String> used = new HashSet<>();
        for (CestFact f : s.facts) used.add(f.subject);
        for (CestFact f : s.facts) {
            String t = f.subject;
            if (t.equals(CestVocabulary.AJUST) || t.equals(CestVocabulary.EXPR) || map.containsKey(t)) continue;
            String to = newToken(t);
            if (to != null) map.put(t, to);
        }
        if (map.isEmpty()) return null;
        Set<String> targets = new HashSet<>(map.values());
        if (targets.size() != map.size()) return null;                                   // deux sujets vers le même jeton : identités confondues
        for (String t : targets) if (used.contains(t) && !map.containsKey(t)) return null;   // collision avec un sujet déjà présent
        List<CestFact> nf = new ArrayList<>();
        for (CestFact f : s.facts) nf.add(map.containsKey(f.subject) ? new CestFact(map.get(f.subject), f.predicate, f.valueConcept, f.unitConcept, f.value) : f);
        CestScenario n = copy(s, nf, map.getOrDefault(s.goalSubject, s.goalSubject));
        n.gold.addAll(s.gold);
        n.answer = s.answer;
        return n;
    }

    // ------------------------------------------------------------------------------------------------ 2. permutation des relations
    /** Rotation d'un cran des modificateurs de la chaîne pertinente (mêmes concepts, relations de séquence différentes) ; trace recalculée par l'exécuteur. */
    public static CestScenario permuteRelations(CestScenario s) {
        return Counterfactuals.permuteRelations(s);      // null si moins de 2 modificateurs
    }

    // ------------------------------------------------------------------------------------------------ 3. concepts sans relation pertinente
    /** Ajoute k faits SANS relation (sujets absents de l'épisode, jetons des deux surfaces) ; indices existants et trace inchangés. Null si plus de jeton libre. */
    public static CestScenario addUnrelatedConcepts(CestScenario s, int k, long seed) {
        Random r = new Random(seed);
        boolean temporal = s.facts.get(s.gold.get(0).a).predicate.equals(CestVocabulary.AT_TIME);
        Set<String> used = new HashSet<>();
        for (CestFact f : s.facts) used.add(f.subject);
        List<String> pool = new ArrayList<>();
        if (temporal) { pool.addAll(CestVocabulary.EVENTS_TRAIN); pool.addAll(CestVocabulary.EVENTS_NEW); }
        else { pool.addAll(CestVocabulary.PHYS_TRAIN.keySet()); pool.addAll(CestVocabulary.PHYS_NEW.keySet()); }
        pool.removeAll(used);
        if (pool.isEmpty()) return null;
        Collections.shuffle(pool, r);
        List<CestFact> nf = new ArrayList<>(s.facts);
        for (int i = 0; i < k; i++) {
            String subj = pool.get(i % pool.size());
            if (temporal) { int h = r.nextInt(24); nf.add(new CestFact(subj, CestVocabulary.AT_TIME, CestVocabulary.num(h), "UNIT_HEURE_ABS", TypedValue.clock(h))); }
            else {
                String u = CestVocabulary.PHYS_TRAIN.containsKey(subj) ? CestVocabulary.PHYS_TRAIN.get(subj) : CestVocabulary.PHYS_NEW.get(subj);
                int v = 1 + r.nextInt(30);
                nf.add(new CestFact(subj, CestVocabulary.HAS_VALUE, CestVocabulary.num(v), CestVocabulary.unitConcept(u), TypedValue.quantity(v, u)));
            }
        }
        CestScenario n = copy(s, nf, s.goalSubject);
        n.gold.addAll(s.gold);
        n.answer = s.answer;
        return n;
    }

    // ------------------------------------------------------------------------------------------------ 4. suppression d'une relation essentielle
    /** Supprime la relation entre le modificateur n° k (0-based, k = 1..L-1) et le précédent ; la chaîne pertinente s'arrête après k pas. Null si k hors bornes. */
    public static CestScenario removeEssential(CestScenario s, int k) { return Counterfactuals.removeRelation(s, k); }

    // ------------------------------------------------------------------------------------------------ 5. déplacement d'une branche concurrente
    /**
     * Re-câble une branche CONCURRENTE : le prédécesseur de la première arête de séquence hors chaîne pertinente est remplacé par un autre fait hors chaîne.
     * Mêmes concepts, même chaîne pertinente, même trace. Null si aucune arête hors chaîne ou aucune cible possible.
     */
    public static CestScenario moveCompetingBranch(CestScenario s, long seed) {
        Set<Integer> rel = relevantFacts(s);
        List<int[]> parasitic = new ArrayList<>();
        for (int[] f : s.follows) if (!(rel.contains(f[0]) && rel.contains(f[1]))) parasitic.add(f);
        if (parasitic.isEmpty()) return null;
        Random r = new Random(seed);
        int[] e = parasitic.get(r.nextInt(parasitic.size()));
        // faits atteignables depuis e[0] (ses successeurs) : exclus pour ne pas créer de cycle
        Set<Integer> down = new HashSet<>(List.of(e[0]));
        boolean grew = true;
        while (grew) { grew = false; for (int[] f : s.follows) if (down.contains(f[1]) && down.add(f[0])) grew = true; }
        List<Integer> cand = new ArrayList<>();
        for (int q = 0; q < s.facts.size(); q++) if (!rel.contains(q) && !down.contains(q) && q != e[1]) cand.add(q);
        if (cand.isEmpty()) return null;
        int q = cand.get(r.nextInt(cand.size()));
        CestScenario n = copy(s, s.facts, s.goalSubject);
        n.follows.clear();
        for (int[] f : s.follows) n.follows.add(f == e ? new int[] { e[0], q } : f);
        n.gold.addAll(s.gold);
        n.answer = s.answer;
        return n;
    }
}
