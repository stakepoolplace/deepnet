package fr.rcrn.world;

import fr.rcrn.concept.ConceptType;
import fr.rcrn.concept.VocabEntry;

import java.util.*;

/**
 * Monde des contextes d'un véhicule : les concepts pertinents changent selon l'état de l'agent.
 * La pertinence de référence est ÉNONCÉE par la structure du monde (actions possibles dans l'état) ; elle sert de
 * supervision et d'étalon, pas de règle de décision du modèle.
 */
public final class ContextWorld {
    private ContextWorld() { }

    public static final String OUTSIDE = "DEHORS_VOITURE", INSIDE = "DANS_VOITURE", MOVING = "VOITURE_EN_MOUVEMENT";
    public static final List<String> CONTEXTS = List.of(OUTSIDE, INSIDE, MOVING);

    /** Concepts pertinents par contexte (exemple du cahier des charges). */
    public static final Map<String, List<String>> RELEVANT = new LinkedHashMap<>();
    /** Distracteurs : concepts d'autres domaines. */
    public static final List<String> DISTRACTORS = List.of("FOUR", "REFRIGERATEUR", "LIVRE", "POMME", "AEROPORT", "MAISON");
    /** Véhicules (le contexte est le même quel que soit le véhicule : variation sans effet sur la pertinence). */
    public static final List<String> VEHICLES = List.of("VOITURE", "TAXI", "BUS");

    static {
        RELEVANT.put(OUTSIDE, List.of("PORTIERE", "CLE", "OUVRIR", "ENTRER"));
        RELEVANT.put(INSIDE, List.of("SIEGE", "CEINTURE", "DEMARRER", "PEDALE", "FREIN"));
        RELEVANT.put(MOVING, List.of("FREINAGE", "TRAJECTOIRE", "VITESSE", "DISTANCE", "OBSTACLE"));
    }

    public static List<String> allCandidates() {
        List<String> c = new ArrayList<>();
        for (List<String> l : RELEVANT.values()) for (String s : l) if (!c.contains(s)) c.add(s);
        for (String s : DISTRACTORS) if (!c.contains(s)) c.add(s);
        return c;
    }

    public static List<VocabEntry> vocabulary() {
        List<VocabEntry> v = new ArrayList<>();
        for (String c : CONTEXTS) v.add(new VocabEntry(c, ConceptType.STATE));
        Set<String> seen = new LinkedHashSet<>();
        for (List<String> l : RELEVANT.values()) seen.addAll(l);
        for (String s : seen) v.add(new VocabEntry(s, ConceptType.ENTITY));
        v.add(new VocabEntry("GOAL_ENTER", ConceptType.ABSTRACTION));
        v.add(new VocabEntry("GOAL_DRIVE", ConceptType.ABSTRACTION));
        v.add(new VocabEntry("GOAL_STOP", ConceptType.ABSTRACTION));
        return v;
    }
}
