package fr.rcrn.world;

import java.util.*;

/**
 * Générateur de scénarios de planification. Les jeux d'évaluation sont CONSTRUITS pour mesurer la généralisation :
 *  - TRAIN : coffres BOITE/REFRIGERATEUR porteurs du but ; ARMOIRE n'est qu'un distracteur ;
 *  - COMP  : le but est dans l'ARMOIRE (primitive connue, jamais sur le chemin du plan à l'entraînement), y compris verrouillée ;
 *  - DEEP  : double verrouillage (plan de 8 actions, jamais vu).
 */
public final class ScenarioGenerator {
    public enum Split { TRAIN, COMP, DEEP }

    private final Random rnd;

    public ScenarioGenerator(long seed) { this.rnd = new Random(seed); }

    private static Fact f(String pred, String... a) { return Fact.of(pred, a); }

    public PlanningScenario objects(Split split) {
        Set<Fact> s = new LinkedHashSet<>();
        List<Fact> goal;
        String item = pick(List.of("POMME", "LIVRE", "PAIN"));
        List<String> others = new ArrayList<>(List.of("POMME", "LIVRE", "PAIN"));
        others.remove(item);
        switch (split) {
            case TRAIN -> {
                String c = pick(List.of("BOITE", "REFRIGERATEUR"));
                String other = c.equals("BOITE") ? "REFRIGERATEUR" : "BOITE";
                int variant = rnd.nextInt(3);                      // 0 : fermé, 1 : déjà ouvert, 2 : verrouillé
                s.add(f("IN", item, c));
                if (variant == 1) s.add(f("OPEN", c)); else s.add(f("CLOSED", c));
                if (variant == 2) {
                    s.add(f("LOCKED", c));
                    s.add(f("KEY_OF", "CLE_A", c));
                    s.add(f("IN", "CLE_A", other));
                    s.add(f("CLOSED", other));
                } else if (rnd.nextBoolean()) {
                    s.add(f("CLOSED", other));
                    s.add(f("IN", others.get(0), other));
                }
                s.add(f("CLOSED", "ARMOIRE"));                    // distracteur : jamais sur le chemin du plan
                if (rnd.nextBoolean()) s.add(f("IN", others.get(1), "ARMOIRE"));
                goal = List.of(f("HOLDING", item));
            }
            case COMP -> {
                s.add(f("IN", item, "ARMOIRE"));
                s.add(f("CLOSED", "ARMOIRE"));
                if (rnd.nextBoolean()) {                          // armoire verrouillée, clé dans un coffre connu
                    String key = pick(List.of("BOITE", "REFRIGERATEUR"));
                    s.add(f("LOCKED", "ARMOIRE"));
                    s.add(f("KEY_OF", "CLE_B", "ARMOIRE"));
                    s.add(f("IN", "CLE_B", key));
                    s.add(f("CLOSED", key));
                }
                goal = List.of(f("HOLDING", item));
            }
            default -> {                                           // DEEP : trois niveaux
                s.add(f("IN", item, "ARMOIRE"));
                s.add(f("CLOSED", "ARMOIRE"));
                s.add(f("LOCKED", "ARMOIRE"));
                s.add(f("KEY_OF", "CLE_B", "ARMOIRE"));
                s.add(f("IN", "CLE_B", "BOITE"));
                s.add(f("CLOSED", "BOITE"));
                s.add(f("LOCKED", "BOITE"));
                s.add(f("KEY_OF", "CLE_A", "BOITE"));
                s.add(f("IN", "CLE_A", "REFRIGERATEUR"));
                s.add(f("CLOSED", "REFRIGERATEUR"));
                goal = List.of(f("HOLDING", item));
            }
        }
        return new PlanningScenario(WorldVocabulary.DOMAIN_OBJECTS, split.name(), new WorldState(s), goal);
    }

    public PlanningScenario kitchen(Split split) {
        Set<Fact> s = new LinkedHashSet<>();
        String item = split == Split.TRAIN ? "POMME" : "PAIN";
        boolean held = rnd.nextInt(3) == 0;
        if (held) s.add(f("HOLDING", item)); else { s.add(f("IN", item, "REFRIGERATEUR")); s.add(f("CLOSED", "REFRIGERATEUR")); }
        s.add(f("CLOSED", "FOUR"));
        s.add(f("OVEN", "FOUR"));
        if (rnd.nextBoolean()) { s.add(f("CLOSED", "BOITE")); s.add(f("IN", "LIVRE", "BOITE")); }
        return new PlanningScenario(WorldVocabulary.DOMAIN_KITCHEN, split.name(), new WorldState(s), List.of(f("COOKED", item)));
    }

    /**
     * Transport : MAISON -> AEROPORT directement (TAXI ou VOITURE) ou via GARE (BUS puis TRAIN).
     * `taxiAvailable == FALSE` force une alternative (test de la négation).
     */
    public PlanningScenario transport(Split split, Boolean taxiAvailable) {
        Set<Fact> s = new LinkedHashSet<>();
        String start = split == Split.TRAIN ? "MAISON" : (rnd.nextBoolean() ? "GARE" : "MAISON");
        s.add(f("AT_LOC", start));
        s.add(f("CONNECTED", "TAXI", "MAISON", "AEROPORT"));
        s.add(f("CONNECTED", "VOITURE", "MAISON", "AEROPORT"));
        s.add(f("CONNECTED", "BUS", "MAISON", "GARE"));
        s.add(f("CONNECTED", "TRAIN", "GARE", "AEROPORT"));
        boolean taxi = taxiAvailable != null ? taxiAvailable : rnd.nextBoolean();
        if (taxi) s.add(f("AVAILABLE", "TAXI"));
        boolean car = rnd.nextBoolean();
        if (car && (taxiAvailable == null || taxiAvailable)) s.add(f("AVAILABLE", "VOITURE"));
        s.add(f("AVAILABLE", "BUS"));
        s.add(f("AVAILABLE", "TRAIN"));
        return new PlanningScenario(WorldVocabulary.DOMAIN_TRANSPORT, split.name(), new WorldState(s), List.of(f("AT_LOC", "AEROPORT")));
    }

    public PlanningScenario any(Split split) {
        for (int i = 0; i < 1000; i++) {
            PlanningScenario sc = switch (rnd.nextInt(3)) {
                case 0 -> objects(split == Split.DEEP ? Split.TRAIN : split);
                case 1 -> kitchen(split == Split.DEEP ? Split.TRAIN : split);
                default -> transport(split == Split.DEEP ? Split.TRAIN : split, null);
            };
            if (sc.solvable()) return sc;
        }
        throw new IllegalStateException("aucun scénario résoluble");
    }

    private <T> T pick(List<T> l) { return l.get(rnd.nextInt(l.size())); }
}
