package fr.rcrn.cogloop.env;

import java.util.*;

/**
 * Jeux entrainement / validation / test : generateurs deterministes (graines fixes), signatures structurelles DISJOINTES par construction
 * (ordre de generation train -> validation -> test, chaque jeu rejette les signatures deja vues), identifiants/ressources/stocks issus de
 * reservoirs disjoints, tailles de test > entrainement, formes de graphe inedites au test (LATTICE, SKIP).
 */
public final class Datasets {
    private Datasets() {}

    public static final long SEED_TRAIN = 1001, SEED_VAL = 2002, SEED_TEST = 3003;
    public static final int TRAIN_N_MIN = 4, TRAIN_N_MAX = 7;
    public static final int[] CAL_TIERS = {8, 10, 12, 14, 16, 18};
    public static final double[] CAL_SLACKS = {0.05, 0.1, 0.2, 0.4, 0.8};

    /** Parametres choisis par la calibration sur validation (voir PREREGISTRATION.md) ; mis a jour UNE fois apres calibration. */
    public static final class Chosen {
        public static int testN = 10;          // PROVISOIRE jusqu'a calibration
        public static double slack = 1.0;      // PROVISOIRE jusqu'a calibration
    }

    private static final List<Family> TRAIN_FAMILIES = List.of(Family.CHAIN_FORK, Family.LAYERED, Family.DIAMOND);

    public static List<Instance> train(int count, double slack, Set<Long> sigsOut) {
        List<Instance> l = new ArrayList<>();
        Generator.Spec sp = new Generator.Spec(Split.TRAIN).sizes(TRAIN_N_MIN, TRAIN_N_MAX).slack(slack);
        for (int i = 0; i < count; i++) { Instance in = Generator.generate(sp, SEED_TRAIN, i, sigsOut); sigsOut.add(in.signature); l.add(in); }
        return l;
    }

    /** Validation "dans la distribution" : memes tailles que l'entrainement, familles connues + INTREE. */
    public static List<Instance> validationId(int count, double slack, Set<Long> forbidden, Set<Long> sigsOut) {
        List<Instance> l = new ArrayList<>();
        Generator.Spec sp = new Generator.Spec(Split.VALIDATION).sizes(TRAIN_N_MIN, TRAIN_N_MAX).slack(slack).families(Family.CHAIN_FORK, Family.LAYERED, Family.DIAMOND, Family.INTREE);
        Set<Long> forb = new HashSet<>(forbidden); forb.addAll(sigsOut);
        for (int i = 0; i < count; i++) { Instance in = Generator.generate(sp, SEED_VAL, i, forb); forb.add(in.signature); sigsOut.add(in.signature); l.add(in); }
        return l;
    }

    /** Validation de calibration : echelle de tailles (nombre de taches necessaires), index offset pour ne pas recouper validationId. */
    public static List<Instance> validationCal(int tier, int count, double slack, Set<Long> forbidden, Set<Long> sigsOut) {
        List<Instance> l = new ArrayList<>();
        Generator.Spec sp = new Generator.Spec(Split.VALIDATION).sizes(tier, tier + 1).slack(slack).families(Family.CHAIN_FORK, Family.LAYERED, Family.DIAMOND, Family.INTREE);
        Set<Long> forb = new HashSet<>(forbidden); forb.addAll(sigsOut);
        for (int i = 0; i < count; i++) { Instance in = Generator.generate(sp, SEED_VAL, 10_000 + tier * 1000 + i, forb); forb.add(in.signature); sigsOut.add(in.signature); l.add(in); }
        return l;
    }

    /** Test final : moitie TAILLE (formes connues, plus grandes, structures inedites), moitie FORME (LATTICE/SKIP jamais vues). */
    public static List<Instance> test(int count, int n, double slack, Set<Long> forbidden) {
        List<Instance> l = new ArrayList<>();
        Generator.Spec known = new Generator.Spec(Split.TEST).sizes(n, n + 1).slack(slack).families(Family.CHAIN_FORK, Family.LAYERED, Family.DIAMOND);
        Generator.Spec novel = new Generator.Spec(Split.TEST).sizes(n, n + 1).slack(slack).families(Family.LATTICE, Family.SKIP);
        Set<Long> forb = new HashSet<>(forbidden);
        for (int i = 0; i < count; i++) {
            Instance in = Generator.generate(i % 2 == 0 ? known : novel, SEED_TEST, i, forb);
            forb.add(in.signature); l.add(in);
        }
        return l;
    }
}
