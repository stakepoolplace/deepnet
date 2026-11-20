package fr.rcrn.world;

import fr.rcrn.graph.RelationType;

import java.util.*;

/** Connaissances de fond (triplets typés) dérivées des domaines : sert à l'apprentissage et à l'évaluation des relations. */
public final class Ontology {
    public record Triple(String head, RelationType rel, String tail) { }

    public static final List<RelationType> CLASSES = List.of(RelationType.IS_A, RelationType.PART_OF, RelationType.LOCATED_IN,
            RelationType.REQUIRES, RelationType.PRECONDITION_OF, RelationType.EFFECT_OF);
    public static final int NONE = CLASSES.size();

    public final List<Triple> triples = new ArrayList<>();

    public Ontology() {
        for (String c : PlanningWorld.CONTAINERS) t(c, RelationType.IS_A, "CONTAINER");
        for (String c : PlanningWorld.ITEMS) t(c, RelationType.IS_A, "ITEM");
        for (String c : PlanningWorld.PLACES) t(c, RelationType.IS_A, "PLACE");
        for (String c : PlanningWorld.MODES) t(c, RelationType.IS_A, "MODE");
        for (String v : ContextWorld.VEHICLES) t(v, RelationType.IS_A, "VEHICLE");
        for (String v : ContextWorld.VEHICLES)
            for (String part : new String[] { "PORTIERE", "SIEGE", "CEINTURE", "PEDALE", "FREIN" }) t(part, RelationType.PART_OF, v);
        t("POMME", RelationType.LOCATED_IN, "REFRIGERATEUR"); t("PAIN", RelationType.LOCATED_IN, "REFRIGERATEUR");
        t("LIVRE", RelationType.LOCATED_IN, "BOITE"); t("CLE_A", RelationType.LOCATED_IN, "REFRIGERATEUR");
        t("CLE_B", RelationType.LOCATED_IN, "BOITE"); t("REFRIGERATEUR", RelationType.LOCATED_IN, "MAISON");
        t("FOUR", RelationType.LOCATED_IN, "MAISON"); t("ARMOIRE", RelationType.LOCATED_IN, "MAISON");
        t("BOITE", RelationType.LOCATED_IN, "MAISON");
        for (String[] pe : new String[][] { { "CLOSED", "OUVRIR" }, { "OPEN", "PRENDRE" }, { "HOLDING", "METTRE_DANS" }, { "OPEN", "METTRE_DANS" },
                { "AT_LOC", "ALLER" }, { "AVAILABLE", "ALLER" }, { "CONNECTED", "ALLER" }, { "LOCKED", "DEVERROUILLER" },
                { "KEY_OF", "DEVERROUILLER" }, { "OVEN", "CUIRE" }, { "IN", "CUIRE" }, { "OPEN", "FERMER" }, { "IN", "PRENDRE" } })
            t(pe[0], RelationType.PRECONDITION_OF, pe[1]);
        for (String[] ef : new String[][] { { "OPEN", "OUVRIR" }, { "CLOSED", "FERMER" }, { "HOLDING", "PRENDRE" }, { "IN", "METTRE_DANS" },
                { "COOKED", "CUIRE" }, { "AT_LOC", "ALLER" } })
            t(ef[0], RelationType.EFFECT_OF, ef[1]);
        for (String[] rq : new String[][] { { "ENTRER", "PORTIERE" }, { "OUVRIR", "CLE" }, { "DEMARRER", "CLE" }, { "DEMARRER", "CEINTURE" },
                { "FREINAGE", "FREIN" }, { "FREINAGE", "PEDALE" }, { "ENTRER", "OUVRIR" }, { "DEVERROUILLER", "CLE_A" }, { "CUIRE", "FOUR" } })
            t(rq[0], RelationType.REQUIRES, rq[1]);
    }

    private void t(String h, RelationType r, String t) { triples.add(new Triple(h, r, t)); }

    public static int classOf(RelationType r) { return CLASSES.indexOf(r); }

    public boolean related(String a, String b) {
        for (Triple t : triples) if ((t.head().equals(a) && t.tail().equals(b)) || (t.head().equals(b) && t.tail().equals(a))) return true;
        return false;
    }

    public Set<String> entities() {
        Set<String> s = new LinkedHashSet<>();
        for (Triple t : triples) { s.add(t.head()); s.add(t.tail()); }
        return s;
    }

    /** Un triplet est « de test » selon un hachage déterministe : ~25 % des triplets (couples tête/queue jamais vus). */
    public static boolean heldOut(Triple t) {
        return Math.floorMod((t.head() + "|" + t.tail()).hashCode() * 31 + t.rel().ordinal(), 4) == 0;
    }
}
