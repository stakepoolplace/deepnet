package fr.rcrn.world;

import fr.rcrn.concept.ConceptType;
import fr.rcrn.concept.VocabEntry;

import java.util.*;

import static fr.rcrn.world.ActionSchema.not;
import static fr.rcrn.world.ActionSchema.p;

/** Définition des domaines de planification (manipulation d'objets, cuisine, transport) et de leurs entités. */
public final class PlanningWorld {
    private PlanningWorld() { }

    public static final List<String> CONTAINERS = List.of("BOITE", "REFRIGERATEUR", "ARMOIRE", "FOUR");
    public static final List<String> ITEMS = List.of("POMME", "LIVRE", "CLE_A", "CLE_B", "PAIN");
    public static final List<String> PLACES = List.of("MAISON", "GARE", "AEROPORT");
    public static final List<String> MODES = List.of("TAXI", "VOITURE", "TRAIN", "BUS");
    public static final List<String> PREDICATES = List.of("CLOSED", "OPEN", "IN", "HOLDING", "LOCKED", "KEY_OF", "OVEN",
            "COOKED", "AT_LOC", "AVAILABLE", "CONNECTED");

    public static final Map<String, ActionSchema> SCHEMAS = new LinkedHashMap<>();

    static {
        reg(new ActionSchema("OUVRIR", List.of("CONTAINER"), List.of(p("CLOSED", "$0"), not("LOCKED", "$0")),
                List.of(p("OPEN", "$0")), List.of(p("CLOSED", "$0")), 0));
        reg(new ActionSchema("FERMER", List.of("CONTAINER"), List.of(p("OPEN", "$0")),
                List.of(p("CLOSED", "$0")), List.of(p("OPEN", "$0")), 0));
        reg(new ActionSchema("PRENDRE", List.of("ITEM", "CONTAINER"), List.of(p("OPEN", "$1"), p("IN", "$0", "$1")),
                List.of(p("HOLDING", "$0")), List.of(p("IN", "$0", "$1")), 0));
        reg(new ActionSchema("DEVERROUILLER", List.of("CONTAINER", "ITEM"),
                List.of(p("LOCKED", "$0"), p("HOLDING", "$1"), p("KEY_OF", "$1", "$0")), List.of(), List.of(p("LOCKED", "$0")), 0));
        reg(new ActionSchema("METTRE_DANS", List.of("ITEM", "CONTAINER"), List.of(p("HOLDING", "$0"), p("OPEN", "$1")),
                List.of(p("IN", "$0", "$1")), List.of(p("HOLDING", "$0")), 0));
        reg(new ActionSchema("CUIRE", List.of("ITEM", "CONTAINER"), List.of(p("IN", "$0", "$1"), p("CLOSED", "$1"), p("OVEN", "$1")),
                List.of(p("COOKED", "$0")), List.of(), 1));
        reg(new ActionSchema("ALLER", List.of("MODE", "PLACE", "PLACE"),
                List.of(p("AT_LOC", "$1"), p("AVAILABLE", "$0"), p("CONNECTED", "$0", "$1", "$2")),
                List.of(p("AT_LOC", "$2")), List.of(p("AT_LOC", "$1")), 2));
    }

    private static void reg(ActionSchema s) { SCHEMAS.put(s.name, s); }

    public static List<VocabEntry> vocabulary() {
        List<VocabEntry> v = new ArrayList<>();
        for (String s : SCHEMAS.keySet()) v.add(new VocabEntry(s, ConceptType.ACTION));
        for (String s : PREDICATES) v.add(new VocabEntry(s, ConceptType.STATE));
        for (String s : CONTAINERS) v.add(new VocabEntry(s, ConceptType.ENTITY));
        for (String s : ITEMS) v.add(new VocabEntry(s, ConceptType.ENTITY));
        for (String s : PLACES) v.add(new VocabEntry(s, ConceptType.ENTITY));
        for (String s : MODES) v.add(new VocabEntry(s, ConceptType.ENTITY));
        v.addAll(ContextWorld.vocabulary());
        return v;
    }

    public static String typeOf(String entity) {
        if (CONTAINERS.contains(entity)) return "CONTAINER";
        if (ITEMS.contains(entity)) return "ITEM";
        if (PLACES.contains(entity)) return "PLACE";
        if (MODES.contains(entity)) return "MODE";
        throw new IllegalArgumentException("entité inconnue : " + entity);
    }
}
