package fr.rcrn.world;

import fr.rcrn.concept.ConceptType;
import fr.rcrn.concept.VocabEntry;

import java.util.ArrayList;
import java.util.List;

/** Vocabulaire des concepts ÉLÉMENTAIRES partagé par toutes les tâches (les noms ne servent qu'à l'inspection). */
public final class WorldVocabulary {
    private WorldVocabulary() { }

    // ---- temps
    public static String hour(int h) { return "HOUR_" + h; }
    public static String dur(int d) { return "DUR_" + d; }
    public static final int MAX_HOUR = 23, MAX_DUR = 8;

    // ---- prédicats / opérateurs
    public static final String AT_TIME = "AT_TIME", HAS_DURATION = "HAS_DURATION", REQUIRES = "REQUIRES";
    public static final String BEFORE_BY = "BEFORE_BY", AFTER_BY = "AFTER_BY", NULL = "<NULL>";
    public static final String GOAL_LATEST_DEPARTURE = "GOAL_LATEST_DEPARTURE", GOAL_EARLIEST_ARRIVAL = "GOAL_EARLIEST_ARRIVAL";

    // ---- domaines
    public static final String DOMAIN_TRANSPORT = "DOMAIN_TRANSPORT", DOMAIN_DELIVERY = "DOMAIN_DELIVERY";
    public static final String DOMAIN_OBJECTS = "DOMAIN_OBJECTS", DOMAIN_KITCHEN = "DOMAIN_KITCHEN";

    public static final List<String> TRANSPORT_ROLES = List.of("TRAJET_MAISON_AEROPORT", "MARGE_AVANT_DECOLLAGE",
            "ENREGISTREMENT", "CONTROLE_SECURITE", "ATTENTE_TAXI", "TRAJET_GARE", "EMBARQUEMENT", "RETRAIT_BAGAGES");
    public static final List<String> DELIVERY_ROLES = List.of("PREPARATION_COLIS", "CHARGEMENT_CAMION", "TRAJET_ENTREPOT",
            "TRAJET_LIVRAISON", "ATTENTE_CLIENT", "SIGNATURE", "MARGE_CLIENT", "VERIFICATION_COLIS");
    public static final List<String> TRANSPORT_ANCHORS = List.of("DECOLLAGE_AVION", "DEPART_TRAIN", "FERMETURE_EMBARQUEMENT");
    public static final List<String> DELIVERY_ANCHORS = List.of("LIVRAISON_CLIENT", "RAMASSAGE_COURSIER", "FERMETURE_MAGASIN");

    public static List<VocabEntry> entries() {
        List<VocabEntry> v = new ArrayList<>();
        for (int h = 0; h <= MAX_HOUR; h++) v.add(new VocabEntry(hour(h), ConceptType.TEMPORAL));
        for (int d = 1; d <= MAX_DUR; d++) v.add(new VocabEntry(dur(d), ConceptType.TEMPORAL));
        for (String s : new String[] { AT_TIME, HAS_DURATION, REQUIRES, BEFORE_BY, AFTER_BY })
            v.add(new VocabEntry(s, ConceptType.RELATION));
        v.add(new VocabEntry(NULL, ConceptType.ABSTRACTION));
        v.add(new VocabEntry(GOAL_LATEST_DEPARTURE, ConceptType.ABSTRACTION));
        v.add(new VocabEntry(GOAL_EARLIEST_ARRIVAL, ConceptType.ABSTRACTION));
        for (String s : new String[] { DOMAIN_TRANSPORT, DOMAIN_DELIVERY, DOMAIN_OBJECTS, DOMAIN_KITCHEN })
            v.add(new VocabEntry(s, ConceptType.ABSTRACTION));
        for (String s : TRANSPORT_ROLES) v.add(new VocabEntry(s, ConceptType.PROCEDURE));
        for (String s : DELIVERY_ROLES) v.add(new VocabEntry(s, ConceptType.PROCEDURE));
        for (String s : TRANSPORT_ANCHORS) v.add(new VocabEntry(s, ConceptType.STATE));
        for (String s : DELIVERY_ANCHORS) v.add(new VocabEntry(s, ConceptType.STATE));
        v.add(new VocabEntry("REJOINDRE", ConceptType.ACTION));
        for (String s : new String[] { "CONTAINER", "ITEM", "PLACE", "MODE", "VEHICLE" })
            v.add(new VocabEntry(s, ConceptType.ABSTRACTION));
        v.addAll(PlanningWorld.vocabulary());
        return v;
    }
}
