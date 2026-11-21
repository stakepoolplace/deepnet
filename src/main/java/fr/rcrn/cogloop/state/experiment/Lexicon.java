package fr.rcrn.cogloop.state.experiment;

import java.util.*;

/**
 * Monde contrôlé du générateur. Les formes A (A_*) sont celles que le contrôle textuel connaît (calibrées sur la
 * validation) ; les formes B (B_*) sont des paraphrases RÉSERVÉES : elles ne sont jamais utilisées par les extracteurs.
 */
public final class Lexicon {
    private Lexicon() { }

    public static final List<String> PREDICATES = List.of("emplacement", "etat", "responsable", "couleur", "niveau");

    public static final Map<String, List<String>> VALUES = Map.of(
            "emplacement", List.of("zone_nord", "zone_sud", "atelier", "quai", "stock"),
            "etat", List.of("actif", "arrete", "en_panne", "en_veille"),
            "responsable", List.of("equipe_a", "equipe_b", "equipe_c", "equipe_d"),
            "couleur", List.of("rouge", "bleu", "vert", "jaune"),
            "niveau", List.of("bas", "moyen", "haut", "critique"));

    /** Verbes de la forme A (connus du contrôle textuel). */
    public static final Map<String, String> VERB_A = Map.of(
            "emplacement", "se trouve dans", "etat", "est dans l'état", "responsable", "est confié à",
            "couleur", "est de couleur", "niveau", "affiche le niveau");

    /** Verbes de paraphrase (forme B3) : INCONNUS des extracteurs. */
    public static final Map<String, String> VERB_B = Map.of(
            "emplacement", "est installé à", "etat", "se présente comme", "responsable", "relève de",
            "couleur", "arbore le coloris", "niveau", "présente un niveau de");

    public static final Map<String, String> NOUN = Map.of(
            "emplacement", "emplacement", "etat", "état", "responsable", "responsable", "couleur", "couleur", "niveau", "niveau");

    public static final List<String> GOAL_VERBS = List.of("inspecter", "reparer", "calibrer", "remplacer");
    /** Synonymes de paraphrase des verbes d'objectif : INCONNUS des extracteurs. */
    public static final Map<String, String> GOAL_VERB_B = Map.of(
            "inspecter", "controler", "reparer", "depanner", "calibrer", "etalonner", "remplacer", "substituer");

    public static final List<String> RESOURCES = List.of("R1", "R2", "R3", "R4", "R5", "R6");
    public static final List<String> BASES = List.of("valve", "pompe", "capteur", "relais", "moteur", "filtre", "vanne", "module", "bras", "rail");

    public enum Split { VAL, TEST }

    /** Sujets : jeux de noms DISJOINTS entre VAL (suffixes 1-3) et TEST (suffixes 4-6). */
    public static List<String> subjects(Split s) {
        List<String> out = new ArrayList<>();
        for (String b : BASES) for (int i = 0; i < 3; i++) out.add(b + "_" + ((s == Split.VAL ? 1 : 4) + i));
        return out;
    }

    /** Tout le vocabulaire nommé (pour la couche vectorielle). */
    public static List<String> vocabulary() {
        List<String> v = new ArrayList<>(PREDICATES);
        for (String p : PREDICATES) v.addAll(VALUES.get(p));
        v.addAll(subjects(Split.VAL));
        v.addAll(subjects(Split.TEST));
        return v;
    }

    /** Valeur -> prédicat (les domaines sont disjoints). */
    public static Map<String, String> valueToPredicate() {
        Map<String, String> m = new LinkedHashMap<>();
        for (String p : PREDICATES) for (String x : VALUES.get(p)) m.put(x, p);
        return m;
    }
}
