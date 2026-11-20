package fr.rcrn.diagnostics;

import fr.rcrn.math.*;
import fr.rcrn.world.cest.*;

import java.util.*;

/**
 * Transformations CONTREFACTUELLES d'un problème de chaîne (la trace de référence est recalculée par l'exécuteur typé, jamais par le modèle) :
 * permuter les identités sans changer les relations ; permuter les relations sans changer les concepts ; ajouter des concepts sans relation
 * pertinente ; supprimer une relation essentielle. Chaque méthode renvoie null si la transformation n'est pas applicable à ce problème.
 */
public final class Counterfactuals {
    private Counterfactuals() { }

    private static CestScenario copy(CestScenario s, List<CestFact> facts, String goalSubject) {
        CestScenario n = new CestScenario(s.family, s.domain, s.goalConcept, goalSubject);
        n.facts.addAll(facts);
        n.follows.addAll(s.follows);
        n.cross.addAll(s.cross);
        n.depth = s.depth;
        return n;
    }

    /** Indices de faits des modificateurs de la chaîne pertinente, dans l'ordre. */
    public static List<Integer> chainMods(CestScenario s) {
        List<Integer> mods = new ArrayList<>();
        for (GoldStep g : s.gold) if (g.skill.equals("ARITHMETIC")) mods.add(g.b);
        return mods;
    }

    static int baseIndex(CestScenario s) { return s.gold.get(0).a; }

    private static String shift(List<String> cls, String token) {
        int i = cls.indexOf(token);
        return i < 0 ? null : cls.get((i + 1) % cls.size());
    }

    /** Remplace chaque jeton de sujet par son successeur DANS SA CLASSE (événements, rôles, sujets physiques en OBJETS) : mêmes relations, autres identités. */
    public static CestScenario renameSubjects(CestScenario s) {
        List<String> objects = List.of("STOCK_BOITES", "STOCK_LIVRES", "STOCK_POMMES");
        Map<String, String> map = new HashMap<>();
        for (CestFact f : s.facts) {
            String t = f.subject, to;
            if (t.equals(CestVocabulary.AJUST) || t.equals(CestVocabulary.EXPR)) continue;
            if ((to = shift(CestVocabulary.EVENTS_TRAIN, t)) == null && (to = shift(CestVocabulary.ROLES_TRAIN, t)) == null && (to = shift(objects, t)) == null) return null;
            map.put(t, to);
        }
        if (map.isEmpty()) return null;
        List<CestFact> nf = new ArrayList<>();
        for (CestFact f : s.facts) nf.add(map.containsKey(f.subject) ? new CestFact(map.get(f.subject), f.predicate, f.valueConcept, f.unitConcept, f.value) : f);
        CestScenario n = copy(s, nf, map.getOrDefault(s.goalSubject, s.goalSubject));
        n.gold.addAll(s.gold);
        n.answer = s.answer;
        return n;
    }

    /** Réordonne la chaîne (rotation d'un cran des modificateurs) : mêmes concepts, relations de séquence différentes ; trace recalculée. */
    public static CestScenario permuteRelations(CestScenario s) {
        List<Integer> mods = chainMods(s);
        if (mods.size() < 2) return null;
        int base = baseIndex(s);
        List<Integer> neu = new ArrayList<>(mods.subList(1, mods.size()));
        neu.add(mods.get(0));
        Set<Integer> chain = new HashSet<>(mods);
        chain.add(base);
        CestScenario n = copy(s, s.facts, s.goalSubject);
        n.follows.clear();
        for (int[] f : s.follows) if (!(chain.contains(f[0]) && chain.contains(f[1]))) n.follows.add(f);
        int prev = base;
        for (int m : neu) { n.follows.add(new int[] { m, prev }); prev = m; }
        try {
            TypedValue acc = s.facts.get(base).value;
            int accRef = base, k = 0;
            for (int m : neu) {
                Operation op = CestVocabulary.WORD_OP.get(s.facts.get(m).predicate);
                TypedValue res = ArithmeticExecutor.execute(op, acc, s.facts.get(m).value);
                n.gold.add(new GoldStep("ARITHMETIC", op, accRef, m, res));
                acc = res;
                accRef = GoldStep.resultRef(k++);
            }
            n.gold.add(new GoldStep("LOOKUP", Operation.NONE, accRef, GoldStep.NULL_REF, null));
            n.answer = acc;
        } catch (IncompatibleOperandsException e) { return null; }
        return n;
    }

    /** Ajoute k faits SANS relation pertinente (valeurs d'autres sujets) ; indices existants inchangés, trace inchangée. */
    public static CestScenario addUnrelated(CestScenario s, int k, long seed) {
        Random r = new Random(seed);
        List<CestFact> nf = new ArrayList<>(s.facts);
        boolean temporal = s.facts.get(baseIndex(s)).predicate.equals(CestVocabulary.AT_TIME);
        List<String> pool = temporal ? new ArrayList<>(CestVocabulary.EVENTS_TRAIN) : new ArrayList<>(CestVocabulary.PHYS_TRAIN.keySet());
        pool.remove(s.goalSubject);
        for (int i = 0; i < k; i++) {
            String subj = pool.get(r.nextInt(pool.size()));
            if (temporal) nf.add(new CestFact(subj, CestVocabulary.AT_TIME, CestVocabulary.num(r.nextInt(24)), "UNIT_HEURE_ABS", TypedValue.clock(r.nextInt(24))));
            else { String u = CestVocabulary.PHYS_TRAIN.get(subj); int v = 1 + r.nextInt(30); nf.add(new CestFact(subj, CestVocabulary.HAS_VALUE, CestVocabulary.num(v), CestVocabulary.unitConcept(u), TypedValue.quantity(v, u))); }
        }
        CestScenario n = copy(s, nf, s.goalSubject);
        n.gold.addAll(s.gold);
        n.answer = s.answer;
        return n;
    }

    /** Supprime la relation qui relie le modificateur n° k (0-based, k >= 1) au précédent : la chaîne s'arrête après k étapes. */
    public static CestScenario removeRelation(CestScenario s, int k) {
        List<Integer> mods = chainMods(s);
        if (k < 1 || k >= mods.size()) return null;
        int cut = mods.get(k);
        CestScenario n = copy(s, s.facts, s.goalSubject);
        n.follows.clear();
        for (int[] f : s.follows) if (f[0] != cut) n.follows.add(f);
        for (int i = 0; i < k; i++) n.gold.add(s.gold.get(i));
        n.gold.add(new GoldStep("LOOKUP", Operation.NONE, k == 0 ? baseIndex(s) : GoldStep.resultRef(k - 1), GoldStep.NULL_REF, null));
        n.answer = s.gold.get(k - 1).result;
        n.depth = k;
        return n;
    }
}
