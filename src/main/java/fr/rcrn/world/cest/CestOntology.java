package fr.rcrn.world.cest;

import java.util.*;

/**
 * CONNAISSANCE de fond fournie au moteur de zoom : arêtes « est un » entre jetons (physiques ET temporels) et abstractions communes.
 * C'est une donnée du MONDE (comme une base de connaissances), pas une règle du modèle : aucune arête ne mentionne « physique → temporel »,
 * et le moteur ne sait pas ce que signifie une abstraction ; il doit APPRENDRE à s'en servir.
 * Les variantes de contrôle servent à tester si la décision SUIT le graphe : permutation (deux mots échangent leur abstraction) et
 * suppression des arêtes des jetons temporels.
 */
public final class CestOntology {
    public record Edge(String child, String parent) { }

    private final List<Edge> edges = new ArrayList<>();

    private void add(String child, String parent) { edges.add(new Edge(child, parent)); }

    public List<Edge> edges() { return Collections.unmodifiableList(edges); }

    /** Jetons propres au domaine TEMPOREL (ceux dont les arêtes sont retirées dans le contrôle « suppression »). */
    public static final Set<String> TEMPORAL_TOKENS = new HashSet<>();
    static {
        TEMPORAL_TOKENS.addAll(List.of("UNIT_HEURES", "UNIT_MINUTES", "UNIT_HEURE_ABS", "AT_TIME", "BEFORE_BY", "AFTER_BY", "GOAL_ARRIVAL_TIME", "ORGANISER_VOYAGE", "PLANIFIER_LIVRAISON"));
        TEMPORAL_TOKENS.addAll(CestVocabulary.EVENTS_TRAIN);
        TEMPORAL_TOKENS.addAll(CestVocabulary.EVENTS_NEW);
        TEMPORAL_TOKENS.addAll(CestVocabulary.ROLES_TRAIN);
        TEMPORAL_TOKENS.addAll(CestVocabulary.ROLES_NEW);
    }

    /** Noms des abstractions : ordre DÉTERMINISTE (ordre d'apparition dans l'ontologie standard), calculé une seule fois à l'initialisation de la classe (sûr entre threads). */
    private static final List<String> NAMES;
    static {
        List<String> names = new ArrayList<>();
        for (Edge e : build(false, false).edges) {
            if (e.child().startsWith("ABS_") && !names.contains(e.child())) names.add(e.child());
            if (e.parent().startsWith("ABS_") && !names.contains(e.parent())) names.add(e.parent());
        }
        NAMES = Collections.unmodifiableList(names);
    }

    public static List<String> abstractionNames() { return NAMES; }

    public static CestOntology standard() { return build(false, false); }

    /** @param swapOps BEFORE_BY et AFTER_BY échangent leur abstraction opératoire ; @param dropTemporal retire toutes les arêtes des jetons temporels */
    public static CestOntology build(boolean swapOps, boolean dropTemporal) {
        CestOntology o = new CestOntology();
        // --- mots d'opération : abstractions opératoires communes
        for (String w : List.of("REL_PLUS", "ADDED_TO", "OP_ADD")) o.add(w, "ABS_INCREASE");
        for (String w : List.of("REL_MINUS", "TAKEN_AWAY", "OP_SUB")) o.add(w, "ABS_DECREASE");
        o.add("AFTER_BY", swapOps ? "ABS_DECREASE" : "ABS_INCREASE");
        o.add("BEFORE_BY", swapOps ? "ABS_INCREASE" : "ABS_DECREASE");
        for (String w : List.of("REL_TIMES", "OP_MUL")) o.add(w, "ABS_SCALE");
        o.add("OP_CMP", "ABS_COMPARE");
        o.add("REL_AMBIG", "ABS_OPWORD");
        for (String a : List.of("ABS_INCREASE", "ABS_DECREASE", "ABS_SCALE", "ABS_COMPARE")) o.add(a, "ABS_OPWORD");
        o.add("ABS_OPWORD", "ABS_RELWORD");
        // --- prédicats
        for (String p : List.of("HAS_VALUE", "AT_TIME")) o.add(p, "ABS_VALUE_PRED");
        for (String p : List.of("HAS_ID", "ARRIVES_AT")) o.add(p, "ABS_ID_PRED");
        o.add("ABS_VALUE_PRED", "ABS_PRED");
        o.add("ABS_ID_PRED", "ABS_PRED");
        // --- unités
        for (String u : List.of("UNIT_OBJETS", "UNIT_KG", "UNIT_EUROS")) o.add(u, "ABS_AMOUNT_UNIT");
        for (String u : List.of("UNIT_HEURES", "UNIT_MINUTES")) o.add(u, "ABS_SPAN_UNIT");
        o.add("UNIT_HEURE_ABS", "ABS_POINT_UNIT");
        for (String a : List.of("ABS_AMOUNT_UNIT", "ABS_SPAN_UNIT", "ABS_POINT_UNIT")) o.add(a, "ABS_MEASURE_UNIT");
        o.add("UNIT_NONE", "ABS_NO_UNIT");
        // --- objectifs
        for (String gl : List.of("GOAL_COMPUTE", "GOAL_COMPARE", "GOAL_ARRIVAL_TIME")) o.add(gl, "ABS_GOAL_VALUE");
        for (String gl : List.of("GOAL_LOCATE", "GOAL_IDENTIFY")) o.add(gl, "ABS_GOAL_LOOKUP");
        o.add("ABS_GOAL_VALUE", "ABS_GOAL");
        o.add("ABS_GOAL_LOOKUP", "ABS_GOAL");
        // --- sujets
        for (String s : CestVocabulary.PHYS_TRAIN.keySet()) o.add(s, "ABS_ENTITY_AMOUNT");
        for (String s : CestVocabulary.PHYS_NEW.keySet()) o.add(s, "ABS_ENTITY_AMOUNT");
        for (String s : CestVocabulary.EVENTS_TRAIN) o.add(s, "ABS_EVENT");
        for (String s : CestVocabulary.EVENTS_NEW) o.add(s, "ABS_EVENT");
        for (String s : CestVocabulary.ROLES_TRAIN) o.add(s, "ABS_ADJUSTMENT");
        for (String s : CestVocabulary.ROLES_NEW) o.add(s, "ABS_ADJUSTMENT");
        o.add("AJUSTEMENT", "ABS_ADJUSTMENT");
        o.add("EXPR", "ABS_ADJUSTMENT");
        for (String s : CestVocabulary.VEHICLES) o.add(s, "ABS_TRANSPORT");
        for (String s : CestVocabulary.PLACES) o.add(s, "ABS_PLACE");
        for (String a : List.of("ABS_ENTITY_AMOUNT", "ABS_EVENT", "ABS_ADJUSTMENT", "ABS_TRANSPORT", "ABS_PLACE")) o.add(a, "ABS_ENTITY");
        // --- domaines
        for (String dm : CestVocabulary.DOMAINS) o.add(dm, "ABS_DOMAIN");
        if (dropTemporal) o.edges.removeIf(e -> TEMPORAL_TOKENS.contains(e.child()));
        return o;
    }

    public Map<String, List<String>> parents() {
        Map<String, List<String>> p = new HashMap<>();
        for (Edge e : edges) p.computeIfAbsent(e.child(), k -> new ArrayList<>()).add(e.parent());
        return p;
    }
}
