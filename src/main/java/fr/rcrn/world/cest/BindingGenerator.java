package fr.rcrn.world.cest;

import fr.rcrn.math.Operation;
import fr.rcrn.math.TypedValue;

import java.util.*;

/**
 * Banc de LIAISON RÔLE / ENTITÉ (pré-enregistrement experiments/roles/PREREGISTRATION.md). Classe VOISINE de {@link CestGenerator} et {@link GoalGenerator} : n'en
 * modifie ni le comportement ni l'état aléatoire, n'ajoute AUCUN jeton au vocabulaire (l'encodeur est fixe).
 *
 * Un épisode : 2 à 6 entités, chacune avec deux faits (HAS_ID n°, ARRIVES_AT n° + lieu) ; l'objectif demande un RÔLE (GOAL_IDENTIFY -> HAS_ID, GOAL_LOCATE ->
 * ARRIVES_AT) pour une entité cible ; réponse = le fait (cible, rôle demandé). Aucune affectation de rôle n'est fournie au réseau : la trace de référence est une
 * simple lecture. Aucune arithmétique.
 *
 * Cellules (entité cible x rôle) : dans les pools D1 et P1, e0 n'est cible que de IDENTIFY, e1 que de LOCATE, les autres entités des deux ; les cellules
 * (e0, LOCATE) et (e1, IDENTIFY) sont RETENUES (jamais vues dans le corpus K, présentes seulement dans les cellules de test COMBO).
 */
public final class BindingGenerator {
    private BindingGenerator() { }

    public enum Role {
        IDENTIFY("GOAL_IDENTIFY", CestVocabulary.HAS_ID), LOCATE("GOAL_LOCATE", CestVocabulary.ARRIVES_AT);
        public final String goal, predicate;
        Role(String g, String p) { goal = g; predicate = p; }
        public Role other() { return this == IDENTIFY ? LOCATE : IDENTIFY; }
    }

    public static final List<String> V = CestVocabulary.VEHICLES;
    public static final List<String> D1 = CestVocabulary.EVENTS_TRAIN;
    public static final List<String> P1 = List.copyOf(CestVocabulary.PHYS_TRAIN.keySet());
    public static final List<String> E_NEW = CestVocabulary.EVENTS_NEW;
    public static final List<String> P_NEW = List.copyOf(CestVocabulary.PHYS_NEW.keySet());
    public static final List<String> TRAIN_DOMAINS = List.of("GESTION_STOCK", "COURSES", "CUISINE", "ATELIER", "GESTION_STATION");
    public static final List<String> TEST_DOMAINS = List.of("PLANIFIER_LIVRAISON", "ORGANISER_VOYAGE");
    public static final long K_BASE_SEED = 9_800_000L, TEST_BASE_SEED = 9_900_000L;

    public enum Cell { IID_V, SEEN_D, SEEN_P, COMBO_D, COMBO_P, NEWENT_E, NEWENT_P, DOM_V, DOM_NEW, MIXED, SIZE }

    /** Cellule (rang de l'entité dans son pool, rôle) autorisée dans le corpus K ? Rang 0 : IDENTIFY seul ; rang 1 : LOCATE seul ; autres : les deux. */
    public static boolean permitted(int rank, Role role) { return !((rank == 0 && role == Role.LOCATE) || (rank == 1 && role == Role.IDENTIFY)); }

    /** Vrai si la cellule (entité, rôle) est une cellule RETENUE d'un pool à cellules (D1 ou P1). */
    public static boolean heldOut(String entity, Role role) {
        for (List<String> pool : List.of(D1, P1)) { int i = pool.indexOf(entity); if (i >= 0) return !permitted(i, role); }
        return false;
    }

    public static String signature(CestScenario s) { return GoalGenerator.signature(s); }

    // ------------------------------------------------------------------------------------------------------ épisode
    private static CestFact fact(String subject, String predicate, TypedValue v, String unitOverride) {
        return new CestFact(subject, predicate, CestVocabulary.num(v.number()), unitOverride != null ? unitOverride : CestVocabulary.unitConcept(v.unit()), v);
    }

    /** Épisode : entités distinctes dans l'ordre donné, cible = entities.get(targetIdx), faits mélangés. */
    public static CestScenario episode(Random r, String family, String domain, List<String> entities, int targetIdx, Role role) {
        CestScenario s = new CestScenario(family, domain, role.goal, entities.get(targetIdx));
        List<CestFact> fs = new ArrayList<>();
        int answerLogical = -1;
        for (int i = 0; i < entities.size(); i++) {
            String e = entities.get(i);
            fs.add(fact(e, CestVocabulary.HAS_ID, TypedValue.identifier(1 + r.nextInt(99)), null));
            if (i == targetIdx && role == Role.IDENTIFY) answerLogical = fs.size() - 1;
            fs.add(fact(e, CestVocabulary.ARRIVES_AT, TypedValue.identifier(1 + r.nextInt(20)), CestVocabulary.PLACES.get(r.nextInt(CestVocabulary.PLACES.size()))));
            if (i == targetIdx && role == Role.LOCATE) answerLogical = fs.size() - 1;
        }
        Integer[] perm = new Integer[fs.size()];
        for (int i = 0; i < perm.length; i++) perm[i] = i;
        Collections.shuffle(Arrays.asList(perm), r);
        int[] pos = new int[perm.length];
        for (int p = 0; p < perm.length; p++) { s.facts.add(fs.get(perm[p])); pos[perm[p]] = p; }
        s.answerFact = pos[answerLogical];
        s.gold.add(new GoldStep("LOOKUP", Operation.NONE, s.answerFact, GoldStep.NULL_REF, null));
        return s;
    }

    /** Relation inversée : mêmes faits, rôle demandé opposé ; la réponse change (l'autre fait du même sujet). */
    public static CestScenario invert(CestScenario b) {
        Role cur = b.goalConcept.equals(Role.IDENTIFY.goal) ? Role.IDENTIFY : Role.LOCATE;
        Role inv = cur.other();
        CestScenario s = new CestScenario(b.family + "_INV", b.domain, inv.goal, b.goalSubject);
        s.facts.addAll(b.facts);
        int ans = -1;
        for (int i = 0; i < b.facts.size(); i++) if (b.facts.get(i).subject.equals(b.goalSubject) && b.facts.get(i).predicate.equals(inv.predicate)) ans = i;
        s.answerFact = ans;
        s.gold.add(new GoldStep("LOOKUP", Operation.NONE, ans, GoldStep.NULL_REF, null));
        return s;
    }

    public static Role roleOf(CestScenario s) { return s.goalConcept.equals(Role.IDENTIFY.goal) ? Role.IDENTIFY : Role.LOCATE; }

    // ------------------------------------------------------------------------------------------------------ outils d'échantillonnage
    private static <T> T pick(Random r, List<T> l) { return l.get(r.nextInt(l.size())); }

    private static List<String> sample(Random r, List<String> pool, int n, String mustInclude) {
        List<String> l = new ArrayList<>(pool);
        if (mustInclude != null) l.remove(mustInclude);
        Collections.shuffle(l, r);
        List<String> out = new ArrayList<>(l.subList(0, n - (mustInclude == null ? 0 : 1)));
        if (mustInclude != null) out.add(mustInclude);
        Collections.shuffle(out, r);
        return out;
    }

    /** Épisode sur un pool à cellules : cible tirée parmi les cellules permises (retained = false) ou retenues (retained = true). */
    private static CestScenario cellEpisode(Random r, String family, String domain, List<String> pool, int n, boolean retained) {
        List<int[]> cells = new ArrayList<>();
        for (int i = 0; i < pool.size(); i++) for (Role ro : Role.values()) if (permitted(i, ro) != retained) cells.add(new int[] { i, ro.ordinal() });
        int[] c = pick(r, cells);
        List<String> ents = sample(r, pool, n, pool.get(c[0]));
        return episode(r, family, domain, ents, ents.indexOf(pool.get(c[0])), Role.values()[c[1]]);
    }

    private static CestScenario freeEpisode(Random r, String family, String domain, List<String> pool, int n) {
        List<String> ents = sample(r, pool, n, null);
        return episode(r, family, domain, ents, r.nextInt(ents.size()), r.nextBoolean() ? Role.IDENTIFY : Role.LOCATE);
    }

    private static List<String> union(List<String>... pools) {
        List<String> u = new ArrayList<>();
        for (List<String> p : pools) u.addAll(p);
        return u;
    }

    // ------------------------------------------------------------------------------------------------------ corpus K (entraînement)
    /** 500 sessions de liaison pour la graine d'entraînement s (cellules retenues exclues ; environ 40 % d'épisodes accompagnés de leur inverse). */
    public static List<CestSession> trainSessions(long seed, int total) {
        Random r = new Random(K_BASE_SEED + 1000 * seed);
        List<CestSession> out = new ArrayList<>();
        Set<String> seen = new HashSet<>();
        int quotaD = total * 2 / 5, quotaP = total * 2 / 5;
        int nD = 0, nP = 0, nV = 0;
        int guard = 0;
        while (out.size() < total && guard++ < 100000) {
            int which = nD < quotaD ? 0 : nP < quotaP ? 1 : 2;
            String dom = pick(r, TRAIN_DOMAINS);
            CestScenario b = which == 0 ? cellEpisode(r, "BIND_K", dom, D1, 2 + r.nextInt(2), false)
                    : which == 1 ? cellEpisode(r, "BIND_K", dom, P1, 2 + r.nextInt(3), false)
                    : freeEpisode(r, "BIND_K", dom, V, 2 + r.nextInt(3));
            if (!seen.add(signature(b))) continue;
            List<CestScenario> add = new ArrayList<>(List.of(b));
            if (r.nextDouble() < 0.4 && out.size() + 2 <= total) {
                CestScenario inv = invert(b);
                boolean ok = which == 2 || permittedTarget(which == 0 ? D1 : P1, inv);
                if (ok && seen.add(signature(inv))) add.add(inv);
            }
            if (out.size() + add.size() > total) continue;
            for (CestScenario s : add) out.add(CestSession.single(s));
            if (which == 0) nD += add.size(); else if (which == 1) nP += add.size(); else nV += add.size();
        }
        return out;
    }

    private static boolean permittedTarget(List<String> pool, CestScenario s) {
        int i = pool.indexOf(s.goalSubject);
        return i >= 0 && permitted(i, roleOf(s));
    }

    // ------------------------------------------------------------------------------------------------------ jeux de test
    /** Cellules de test : {@code exclude} = signatures à éviter (corpus d'entraînement, jeux historiques). Graines réservées TEST_BASE_SEED + rang de cellule. */
    public static List<CestScenario> testCell(Cell cell, int n, Set<String> exclude) {
        Random r = new Random(TEST_BASE_SEED + cell.ordinal());
        List<CestScenario> out = new ArrayList<>();
        Set<String> seen = new HashSet<>(exclude);
        String fam = "BIND_" + cell.name();
        int guard = 0;
        while (out.size() < n && guard++ < 200000) {
            CestScenario s = switch (cell) {
                case IID_V -> freeEpisode(r, fam, "GESTION_STATION", V, 2 + r.nextInt(2));
                case SEEN_D -> cellEpisode(r, fam, pick(r, TRAIN_DOMAINS), D1, 2 + r.nextInt(2), false);
                case SEEN_P -> cellEpisode(r, fam, pick(r, TRAIN_DOMAINS), P1, 2 + r.nextInt(3), false);
                case COMBO_D -> cellEpisode(r, fam, pick(r, TRAIN_DOMAINS), D1, 2 + r.nextInt(2), true);
                case COMBO_P -> cellEpisode(r, fam, pick(r, TRAIN_DOMAINS), P1, 2 + r.nextInt(3), true);
                case NEWENT_E -> freeEpisode(r, fam, pick(r, TRAIN_DOMAINS), E_NEW, 2 + r.nextInt(2));
                case NEWENT_P -> freeEpisode(r, fam, pick(r, TRAIN_DOMAINS), P_NEW, 2 + r.nextInt(3));
                case DOM_V -> freeEpisode(r, fam, pick(r, TEST_DOMAINS), V, 2 + r.nextInt(2));
                case DOM_NEW -> freeEpisode(r, fam, pick(r, TEST_DOMAINS), r.nextBoolean() ? E_NEW : P_NEW, 2 + r.nextInt(2));
                case MIXED -> mixed(r, fam, 3 + r.nextInt(2));
                case SIZE -> freeEpisode(r, fam, pick(r, union(TRAIN_DOMAINS, TEST_DOMAINS)), union(V, D1, P1, E_NEW, P_NEW), 5 + r.nextInt(2));
            };
            if (seen.add(signature(s))) out.add(s);
        }
        if (out.size() < n) throw new IllegalStateException("cellule " + cell + " : génération impossible sans collision");
        return out;
    }

    /** MIXED : entités d'au moins deux pools dont au moins une inédite en raisonnement, domaine réservé. */
    private static CestScenario mixed(Random r, String fam, int n) {
        List<String> seen = union(V, D1, P1), fresh = union(E_NEW, P_NEW);
        List<String> ents = new ArrayList<>(sample(r, fresh, 1 + r.nextInt(2), null));
        ents.addAll(sample(r, seen, n - ents.size(), null));
        Collections.shuffle(ents, r);
        return episode(r, fam, pick(r, TEST_DOMAINS), ents, r.nextInt(ents.size()), r.nextBoolean() ? Role.IDENTIFY : Role.LOCATE);
    }

    /** Signatures de tout ce que les bras 1..maxSeed ont pu voir (corpus d'origine PHYSICAL_ONLY, validation, exposition, jeux historiques, corpus K). */
    public static Set<String> trainSignatures(int maxSeed) {
        Set<String> t = new HashSet<>();
        for (long seed = 1; seed <= maxSeed; seed++) {
            CestData d = new CestData(seed, 500, CestData.Regime.PHYSICAL_ONLY);
            for (CestSession s : d.train) for (CestScenario e : s.episodes) t.add(signature(e));
            for (CestSession s : d.validation) for (CestScenario e : s.episodes) t.add(signature(e));
            for (CestScenario e : d.exposure) t.add(signature(e));
            for (List<CestSession> l : d.tests.values()) for (CestSession s : l) for (CestScenario e : s.episodes) t.add(signature(e));
            for (List<CestSession> l : d.extraTests.values()) for (CestSession s : l) for (CestScenario e : s.episodes) t.add(signature(e));
            for (CestSession s : trainSessions(seed, 500)) for (CestScenario e : s.episodes) t.add(signature(e));
        }
        return t;
    }

    /** Tous les jeux de test (100 épisodes par cellule par défaut), construits une fois pour toutes les graines 1..10. */
    public static Map<Cell, List<CestScenario>> tests(int n) {
        Set<String> ex = trainSignatures(10);
        Map<Cell, List<CestScenario>> m = new LinkedHashMap<>();
        for (Cell c : Cell.values()) { List<CestScenario> l = testCell(c, n, ex); m.put(c, l); for (CestScenario s : l) ex.add(signature(s)); }
        return m;
    }

    public static List<CestScenario> inverted(List<CestScenario> l) {
        List<CestScenario> o = new ArrayList<>();
        for (CestScenario s : l) o.add(invert(s));
        return o;
    }
}
