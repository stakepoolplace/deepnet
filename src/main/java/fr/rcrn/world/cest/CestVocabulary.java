package fr.rcrn.world.cest;

import fr.rcrn.concept.ConceptType;
import fr.rcrn.concept.VocabEntry;
import fr.rcrn.math.Operation;

import java.util.*;

/** Vocabulaire des concepts élémentaires de CEST (nombres, unités, prédicats, mots de relation, objectifs, domaines, entités). */
public final class CestVocabulary {
    private CestVocabulary() { }

    public static final int MAX_NUM = 240;
    public static String num(int n) { return "NUM_" + n; }
    public static final String NULL = "<NULL>", EXPR = "EXPR", AJUST = "AJUSTEMENT";

    public static final List<String> UNITS = List.of("UNIT_OBJETS", "UNIT_KG", "UNIT_EUROS", "UNIT_MINUTES", "UNIT_HEURES", "UNIT_HEURE_ABS", "UNIT_NONE");
    public static String unitConcept(String unit) { return "UNIT_" + unit; }

    public static final String HAS_VALUE = "HAS_VALUE", AT_TIME = "AT_TIME", HAS_ID = "HAS_ID", ARRIVES_AT = "ARRIVES_AT", HAS_OPERATOR = "HAS_OPERATOR";
    public static final List<String> OPERATOR_WORDS = List.of("OP_ADD", "OP_SUB", "OP_MUL", "OP_CMP");
    public static final List<String> RELATION_WORDS = List.of("REL_PLUS", "REL_MINUS", "REL_TIMES", "BEFORE_BY", "AFTER_BY", "TAKEN_AWAY", "ADDED_TO", "REL_AMBIG");

    /** Vérité de terrain du sens des mots (utilisée par le générateur et les validateurs, JAMAIS par le réseau). */
    public static final Map<String, Operation> WORD_OP = new LinkedHashMap<>();
    static {
        WORD_OP.put("OP_ADD", Operation.ADD); WORD_OP.put("OP_SUB", Operation.SUB); WORD_OP.put("OP_MUL", Operation.MUL); WORD_OP.put("OP_CMP", Operation.CMP);
        WORD_OP.put("REL_PLUS", Operation.ADD); WORD_OP.put("REL_MINUS", Operation.SUB); WORD_OP.put("REL_TIMES", Operation.MUL);
        WORD_OP.put("BEFORE_BY", Operation.SUB); WORD_OP.put("AFTER_BY", Operation.ADD);
        WORD_OP.put("TAKEN_AWAY", Operation.SUB); WORD_OP.put("ADDED_TO", Operation.ADD);
    }

    public static final List<String> GOALS = List.of("GOAL_COMPUTE", "GOAL_COMPARE", "GOAL_ARRIVAL_TIME", "GOAL_LOCATE", "GOAL_IDENTIFY");
    public static final List<String> DOMAINS = List.of("ORGANISER_VOYAGE", "PLANIFIER_LIVRAISON", "GESTION_STOCK", "COURSES", "CUISINE", "GESTION_STATION", "ATELIER");

    // surfaces d'entraînement (TRAIN) et de transfert (NEW)
    public static final Map<String, String> PHYS_TRAIN = new LinkedHashMap<>();   // sujet -> unité
    public static final Map<String, String> PHYS_NEW = new LinkedHashMap<>();
    static {
        PHYS_TRAIN.put("STOCK_BOITES", "OBJETS"); PHYS_TRAIN.put("STOCK_LIVRES", "OBJETS"); PHYS_TRAIN.put("STOCK_POMMES", "OBJETS");
        PHYS_TRAIN.put("PANIER", "KG"); PHYS_TRAIN.put("CAISSE", "EUROS");
        PHYS_NEW.put("STOCK_PAINS", "OBJETS"); PHYS_NEW.put("SAC", "KG"); PHYS_NEW.put("VALISE", "KG"); PHYS_NEW.put("CAGNOTTE", "EUROS");
    }
    public static final List<String> EVENTS_TRAIN = List.of("DECOLLAGE_AVION", "DEPART_TRAIN", "FERMETURE_EMBARQUEMENT");
    public static final List<String> ROLES_TRAIN = List.of("MARGE", "TRAJET_AEROPORT", "ENREGISTREMENT", "CONTROLE_SECURITE", "ATTENTE_TAXI", "TRAJET_GARE", "EMBARQUEMENT");
    public static final List<String> EVENTS_NEW = List.of("LIVRAISON_CLIENT", "RAMASSAGE_COURSIER", "FERMETURE_MAGASIN");
    public static final List<String> ROLES_NEW = List.of("PREPARATION_COLIS", "CHARGEMENT_CAMION", "TRAJET_LIVRAISON", "ATTENTE_CLIENT", "SIGNATURE", "MARGE_CLIENT", "VERIFICATION_COLIS");
    public static final List<String> VEHICLES = List.of("BUS", "VOL_AF123", "TRAIN_TGV", "TRAM");
    public static final List<String> PLACES = List.of("QUAI", "PORTE", "VOIE", "ARRET");

    public static List<VocabEntry> entries() {
        List<VocabEntry> v = new ArrayList<>();
        v.add(new VocabEntry(NULL, ConceptType.ABSTRACTION));
        for (int n = 0; n <= MAX_NUM; n++) v.add(new VocabEntry(num(n), ConceptType.PROPERTY));
        for (String u : UNITS) v.add(new VocabEntry(u, ConceptType.PROPERTY));
        for (String s : List.of(HAS_VALUE, AT_TIME, HAS_ID, ARRIVES_AT, HAS_OPERATOR)) v.add(new VocabEntry(s, ConceptType.RELATION));
        for (String s : OPERATOR_WORDS) v.add(new VocabEntry(s, ConceptType.RELATION));
        for (String s : RELATION_WORDS) v.add(new VocabEntry(s, ConceptType.RELATION));
        for (String s : GOALS) v.add(new VocabEntry(s, ConceptType.ABSTRACTION));
        for (String s : DOMAINS) v.add(new VocabEntry(s, ConceptType.ABSTRACTION));
        for (String s : List.of(EXPR, AJUST, "RESULTAT", "BOOL_TRUE", "BOOL_FALSE")) v.add(new VocabEntry(s, ConceptType.ENTITY));
        for (String s : PHYS_TRAIN.keySet()) v.add(new VocabEntry(s, ConceptType.ENTITY));
        for (String s : PHYS_NEW.keySet()) v.add(new VocabEntry(s, ConceptType.ENTITY));
        for (String s : EVENTS_TRAIN) v.add(new VocabEntry(s, ConceptType.STATE));
        for (String s : EVENTS_NEW) v.add(new VocabEntry(s, ConceptType.STATE));
        for (String s : ROLES_TRAIN) v.add(new VocabEntry(s, ConceptType.PROCEDURE));
        for (String s : ROLES_NEW) v.add(new VocabEntry(s, ConceptType.PROCEDURE));
        for (String s : VEHICLES) v.add(new VocabEntry(s, ConceptType.ENTITY));
        for (String s : PLACES) v.add(new VocabEntry(s, ConceptType.ENTITY));
        return v;
    }
}
