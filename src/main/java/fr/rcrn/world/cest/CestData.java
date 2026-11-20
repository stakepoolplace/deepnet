package fr.rcrn.world.cest;

import java.util.*;

/**
 * Jeux CEST. TEST (graines fixes) est construit en premier ; TRAIN, VALIDATION et exposition en EXCLUENT tout épisode identique.
 *  - IID                : mêmes familles et même surface que l'entraînement, instances inédites ;
 *  - NEW_SURFACE        : entités / unités / événements jamais vus dans un raisonnement (transfert interdomaines) ;
 *  - CONTROL_*          : mêmes faits, objectifs différents (calcul / lecture) ;
 *  - COMPOSITIONAL      : configurations relationnelles inédites (chaînes mixtes, chaînes plus longues) ;
 *  - CONVENTION         : sessions démonstration + tests (mémoire de contextes).
 */
public final class CestData {
    public static final long TEST_SEED = 6_600_000L;

    public final List<CestSession> train = new ArrayList<>(), validation = new ArrayList<>();
    public final Map<String, List<CestSession>> tests = new LinkedHashMap<>();
    /** Jeux AJOUTÉS après coup (n'interviennent ni dans l'exclusion ni dans la génération des anciens jeux) : TEMPORAL_NATIVE = mots BEFORE_BY / AFTER_BY. */
    public final Map<String, List<CestSession>> extraTests = new LinkedHashMap<>();
    /** Épisodes du domaine NEW servant uniquement à l'ancrage (composition des faits), sans supervision de raisonnement. */
    public final List<CestScenario> exposure = new ArrayList<>();

    public static String signature(CestScenario s) {
        StringBuilder sb = new StringBuilder(s.family + "|" + s.domain + "|" + s.goalConcept + "|" + s.goalSubject);
        for (CestFact f : s.facts) sb.append("|").append(f);
        return sb.toString();
    }

    public static String signature(CestSession s) {
        StringBuilder sb = new StringBuilder();
        for (CestScenario e : s.episodes) sb.append(signature(e)).append("##");
        return sb.toString();
    }

    private static List<CestSession> singles(List<CestScenario> l) {
        List<CestSession> out = new ArrayList<>();
        for (CestScenario s : l) out.add(CestSession.single(s));
        return out;
    }

    /** Régime d'entraînement : MAIN (tous les domaines) ou PHYSICAL_ONLY (quantités physiques seulement : transfert STRICT vers le temps). */
    public enum Regime { MAIN, PHYSICAL_ONLY, PHYSICAL_ONLY_DISTRACTORS }

    public CestData(long seed, int n) { this(seed, n, Regime.MAIN); }

    /** @param n taille de base de l'entraînement (par famille principale) */
    public CestData(long seed, int n, Regime regime) {
        // ------------------------------------------------------------------ TEST (fixe)
        CestGenerator g = new CestGenerator(TEST_SEED);
        List<CestScenario> iid = new ArrayList<>();
        for (int i = 0; i < 80; i++) iid.add(g.explicit(CestGenerator.Surface.TRAIN));
        for (int i = 0; i < 80; i++) iid.add(g.implicitPhys(CestGenerator.Surface.TRAIN));
        for (int i = 0; i < 80; i++) iid.add(g.implicitTemp(CestGenerator.Surface.TRAIN, 1 + i % 2, false, false));
        for (int i = 0; i < 80; i++) iid.add(g.nested(CestGenerator.Surface.TRAIN));
        for (int i = 0; i < 80; i++) iid.add(g.noCompute(CestGenerator.Surface.TRAIN));
        tests.put("IID", singles(iid));

        CestGenerator gn = new CestGenerator(TEST_SEED + 1);
        List<CestScenario> nw = new ArrayList<>();
        for (int i = 0; i < 40; i++) nw.add(gn.explicit(CestGenerator.Surface.NEW));
        for (int i = 0; i < 60; i++) nw.add(gn.implicitPhys(CestGenerator.Surface.NEW));
        for (int i = 0; i < 80; i++) nw.add(gn.implicitTemp(CestGenerator.Surface.NEW, 1 + i % 2, false, false));
        for (int i = 0; i < 60; i++) nw.add(gn.nested(CestGenerator.Surface.NEW));
        for (int i = 0; i < 40; i++) nw.add(gn.noCompute(CestGenerator.Surface.NEW));
        tests.put("NEW_SURFACE", singles(nw));

        CestGenerator gc = new CestGenerator(TEST_SEED + 2);
        List<CestScenario> comp = new ArrayList<>(), ctl = new ArrayList<>();
        for (int i = 0; i < 80; i++) {
            CestScenario b = i % 2 == 0 ? gc.implicitPhys(CestGenerator.Surface.TRAIN) : gc.implicitTemp(CestGenerator.Surface.TRAIN, 1, false, false);
            comp.add(b);
            ctl.add(gc.control(b));
        }
        tests.put("CONTROL_COMPUTE", singles(comp));
        tests.put("CONTROL_LOOKUP", singles(ctl));

        CestGenerator gk = new CestGenerator(TEST_SEED + 3);
        List<CestScenario> cps = new ArrayList<>();
        for (int i = 0; i < 100; i++) cps.add(gk.compositionalPhys(2 + i % 2));
        for (int i = 0; i < 60; i++) cps.add(gk.implicitTemp(CestGenerator.Surface.TRAIN, 3, false, false));
        tests.put("COMPOSITIONAL", singles(cps));

        CestGenerator gv = new CestGenerator(TEST_SEED + 4);
        List<CestSession> conv = new ArrayList<>();
        for (int i = 0; i < 120; i++) conv.add(gv.convention(i % 4 < 2 ? CestGenerator.Surface.TRAIN : CestGenerator.Surface.NEW, i % 2 == 1, 2));
        tests.put("CONVENTION", conv);

        // transfert STRICT : contraintes temporelles exprimées avec les mots abstraits REL_PLUS / REL_MINUS appris sur des quantités
        CestGenerator gs = new CestGenerator(TEST_SEED + 5);
        List<CestScenario> strict = new ArrayList<>();
        for (int i = 0; i < 100; i++) strict.add(gs.implicitTemp(CestGenerator.Surface.TRAIN, 1 + i % 2, false, true));
        tests.put("TEMPORAL_RELWORDS", singles(strict));

        // ---------------------------------------------- exclusion par construction de tout épisode de test
        Set<String> taken = new HashSet<>();
        for (List<CestSession> l : tests.values()) for (CestSession s : l) for (CestScenario e : s.episodes) taken.add(signature(e));

        // ------------------------------------------------------------------ TRAIN
        CestGenerator t = new CestGenerator(10_000 + seed);
        if (regime == Regime.MAIN) fill(train, t, n, taken, true);
        else { fillPhysicalOnly(train, t, n, taken); if (regime == Regime.PHYSICAL_ONLY_DISTRACTORS) addModifierDistractors(train, t, n / 2, taken); }
        // ------------------------------------------------------------- VALIDATION
        CestGenerator v = new CestGenerator(20_000 + seed);
        if (regime == Regime.MAIN) fill(validation, v, Math.max(20, n / 10), taken, false);
        else fillPhysicalOnly(validation, v, Math.max(20, n / 10), taken);
        {
            CestGenerator gnat = new CestGenerator(TEST_SEED + 6);
            List<CestScenario> nat = new ArrayList<>();
            for (int i = 0; i < 100; i++) nat.add(gnat.implicitTemp(CestGenerator.Surface.TRAIN, 1 + i % 2, false, false));
            extraTests.put("TEMPORAL_NATIVE", singles(nat));
        }
        // ---------------------------------------------------------------- exposition
        CestGenerator x = new CestGenerator(30_000 + seed);
        if (regime != Regime.MAIN) {            // ancrage (composition des faits) des concepts temporels, sans aucune supervision de raisonnement
            for (int i = 0; i < 60; i++) exposure.add(x.implicitTemp(CestGenerator.Surface.TRAIN, 1 + i % 2, false, i % 2 == 0));
            exposure.removeIf(e -> taken.contains(signature(e)));
            return;
        }
        for (int i = 0; i < 25; i++) {
            exposure.add(x.explicit(CestGenerator.Surface.NEW));
            exposure.add(x.implicitPhys(CestGenerator.Surface.NEW));
            exposure.add(x.implicitTemp(CestGenerator.Surface.NEW, 1, false, false));
            exposure.add(x.nested(CestGenerator.Surface.NEW));
            exposure.add(x.noCompute(CestGenerator.Surface.NEW));
        }
        exposure.removeIf(e -> taken.contains(signature(e)));
    }

    private static boolean add(List<CestSession> out, CestSession s, Set<String> taken) {
        for (CestScenario e : s.episodes) if (taken.contains(signature(e))) return false;
        for (CestScenario e : s.episodes) taken.add(signature(e));
        out.add(s);
        return true;
    }

    private void fill(List<CestSession> out, CestGenerator g, int n, Set<String> taken, boolean full) {
        CestGenerator.Surface T = CestGenerator.Surface.TRAIN;
        List<CestScenario> bases = new ArrayList<>();
        for (int i = 0; i < n; i++) { CestScenario s = g.explicit(T); if (taken.contains(signature(s))) { i--; continue; } add(out, CestSession.single(s), taken); }
        for (int i = 0; i < n; i++) { CestScenario s = g.implicitPhys(T); if (taken.contains(signature(s))) { i--; continue; } bases.add(s); add(out, CestSession.single(s), taken); }
        for (int i = 0; i < n; i++) { CestScenario s = g.implicitTemp(T, 1 + i % 2, false, false); if (taken.contains(signature(s))) { i--; continue; } bases.add(s); add(out, CestSession.single(s), taken); }
        for (int i = 0; i < n / 2; i++) { CestScenario s = g.nested(T); if (taken.contains(signature(s))) { i--; continue; } add(out, CestSession.single(s), taken); }
        for (int i = 0; i < n / 2; i++) { CestScenario s = g.noCompute(T); if (taken.contains(signature(s))) { i--; continue; } add(out, CestSession.single(s), taken); }
        Collections.shuffle(bases, new Random(7));
        for (int i = 0; i < Math.min(n, bases.size()); i++) { CestScenario c = g.control(bases.get(i)); if (taken.contains(signature(c))) continue; add(out, CestSession.single(c), taken); }
        for (int i = 0; i < n / 2; i++) {
            CestSession c = g.convention(T, i % 2 == 1, 2);
            if (!add(out, c, taken)) i--;
        }
    }

    private void fillPhysicalOnly(List<CestSession> out, CestGenerator g, int n, Set<String> taken) {
        CestGenerator.Surface T = CestGenerator.Surface.TRAIN;
        List<CestScenario> bases = new ArrayList<>();
        for (int i = 0; i < n; i++) { CestScenario s = g.explicit(T); if (taken.contains(signature(s))) { i--; continue; } add(out, CestSession.single(s), taken); }
        for (int i = 0; i < n; i++) { CestScenario s = g.implicitPhys(T); if (taken.contains(signature(s))) { i--; continue; } bases.add(s); add(out, CestSession.single(s), taken); }
        for (int i = 0; i < n / 2; i++) { CestScenario s = g.noCompute(T); if (taken.contains(signature(s))) { i--; continue; } add(out, CestSession.single(s), taken); }
        for (int i = 0; i < Math.min(n / 2, bases.size()); i++) { CestScenario c = g.control(bases.get(i)); if (taken.contains(signature(c))) continue; add(out, CestSession.single(c), taken); }
    }

    /** Amendement 6 : modificateurs distracteurs (même forme qu'un modificateur, hors chaîne) dans le corpus PHYSIQUE ; ajoutés, rien n'est retiré. */
    private void addModifierDistractors(List<CestSession> out, CestGenerator g, int n, Set<String> taken) {
        for (int i = 0; i < n; i++) {
            CestScenario s = g.physWithModifierDistractor(CestGenerator.Surface.TRAIN, i % 2 == 0);
            if (taken.contains(signature(s))) { i--; continue; }
            add(out, CestSession.single(s), taken);
        }
    }
}
