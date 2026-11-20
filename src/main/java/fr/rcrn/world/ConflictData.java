package fr.rcrn.world;

import java.util.*;

/**
 * Paires de propositions pour la détection de conflit. Conflit : même sujet et même prédicat FONCTIONNEL avec des
 * objets différents (heure d'un événement, durée d'une activité, lieu de l'agent) ou états exclusifs (OUVERT/FERMÉ).
 * Compatible : sujets différents, mêmes valeurs ou prédicats sans exclusion.
 */
public final class ConflictData {
    public record Pair(List<String> a, List<String> b, boolean conflict) { }

    public static final Set<String> FUNCTIONAL = Set.of(WorldVocabulary.AT_TIME, WorldVocabulary.HAS_DURATION, "AT_LOC");

    private ConflictData() { }

    /** Appartenance déterministe au jeu de test (~25 % des combinaisons sujet/valeurs : jamais vues à l'entraînement). */
    public static boolean heldOut(Pair p) {
        return Math.floorMod((p.a() + "|" + p.b()).hashCode(), 4) == 0;
    }

    public static List<Pair> generate(long seed, int n) {
        Random r = new Random(seed);
        List<Pair> out = new ArrayList<>();
        while (out.size() < n) {
            boolean conflict = r.nextBoolean();
            switch (r.nextInt(4)) {
                case 0 -> {                                     // événement ancre : heure
                    String ev = pick(r, WorldVocabulary.TRANSPORT_ANCHORS, WorldVocabulary.DELIVERY_ANCHORS);
                    int h1 = r.nextInt(24), h2 = conflict ? (h1 + 1 + r.nextInt(23)) % 24 : h1;
                    String ev2 = conflict ? ev : (r.nextBoolean() ? ev : pick(r, WorldVocabulary.TRANSPORT_ANCHORS, WorldVocabulary.DELIVERY_ANCHORS));
                    if (!conflict && !ev2.equals(ev)) { h2 = r.nextInt(24); }
                    out.add(new Pair(List.of(ev, WorldVocabulary.AT_TIME, WorldVocabulary.hour(h1)), List.of(ev2, WorldVocabulary.AT_TIME, WorldVocabulary.hour(h2)),
                            ev.equals(ev2) && h1 != h2));
                }
                case 1 -> {                                     // activité : durée
                    String role = pick(r, WorldVocabulary.TRANSPORT_ROLES, WorldVocabulary.DELIVERY_ROLES);
                    int d1 = 1 + r.nextInt(8), d2 = conflict ? 1 + (d1 + r.nextInt(7)) % 8 : d1;
                    String role2 = conflict ? role : (r.nextBoolean() ? role : pick(r, WorldVocabulary.TRANSPORT_ROLES, WorldVocabulary.DELIVERY_ROLES));
                    if (!conflict && !role2.equals(role)) d2 = 1 + r.nextInt(8);
                    out.add(new Pair(List.of(role, WorldVocabulary.HAS_DURATION, WorldVocabulary.dur(d1)), List.of(role2, WorldVocabulary.HAS_DURATION, WorldVocabulary.dur(d2)),
                            role.equals(role2) && d1 != d2));
                }
                case 2 -> {                                     // état exclusif : OUVERT / FERMÉ
                    String c1 = PlanningWorld.CONTAINERS.get(r.nextInt(4)), c2 = conflict ? c1 : PlanningWorld.CONTAINERS.get(r.nextInt(4));
                    boolean sameState = !conflict && r.nextBoolean();
                    out.add(new Pair(List.of("OPEN", c1), List.of(sameState ? "OPEN" : "CLOSED", c2), c1.equals(c2) && !sameState));
                }
                default -> {                                    // lieu de l'agent
                    String p1 = PlanningWorld.PLACES.get(r.nextInt(3)), p2 = conflict ? PlanningWorld.PLACES.get((PlanningWorld.PLACES.indexOf(p1) + 1 + r.nextInt(2)) % 3) : p1;
                    out.add(new Pair(List.of("AT_LOC", p1), List.of("AT_LOC", p2), !p1.equals(p2)));
                }
            }
        }
        return out;
    }

    @SafeVarargs
    private static String pick(Random r, List<String>... lists) {
        List<String> all = new ArrayList<>();
        for (List<String> l : lists) all.addAll(l);
        return all.get(r.nextInt(all.size()));
    }
}
