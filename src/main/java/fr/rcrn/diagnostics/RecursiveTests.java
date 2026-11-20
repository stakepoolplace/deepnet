package fr.rcrn.diagnostics;

import fr.rcrn.world.cest.*;

import java.util.*;

/**
 * Jeux de TEST du protocole récursif : générés avec des graines RÉSERVÉES (jamais utilisées dans un diagnostic précédent), identiques pour
 * toutes les variantes et graines d'entraînement ; tout épisode dont la signature figure dans le corpus d'entraînement (graines 1 à 3) est régénéré.
 * Clés : "L|dom|n" (chaîne propre de longueur n), "S|dom|S-k" (familles de sélection), "CF|dom" (base des contrefactuels), "IV|dom" (interventions).
 */
public final class RecursiveTests {
    private RecursiveTests() { }

    public static final long BASE_SEED = 9_100_000L;
    public static final int PER_CELL = 100;
    public static final List<CestGenerator.Dom> DOMS = List.of(CestGenerator.Dom.PHYS, CestGenerator.Dom.TEMP_REL, CestGenerator.Dom.TEMP_NATIVE);
    public static final List<String> FAMILIES = List.of("S-1", "S-2", "S-3", "S-4", "S-5", "S-6", "S-7", "S-8");

    public static CestGenerator.ChainSpec familySpec(CestGenerator.Dom dom, String fam, int len) {
        return switch (fam) {
            case "S-1" -> CestGenerator.ChainSpec.clean(dom, len);
            case "S-2" -> new CestGenerator.ChainSpec(dom, len, 1, 0, 0, 0, false);
            case "S-3" -> new CestGenerator.ChainSpec(dom, len, 2, 2, 0, 0, false);
            case "S-4" -> new CestGenerator.ChainSpec(dom, len, 0, 0, len, 0, false);
            case "S-5" -> new CestGenerator.ChainSpec(dom, len, 0, 0, 1, 0, false);
            case "S-6" -> new CestGenerator.ChainSpec(dom, len, 0, 0, len + 2, 0, false);
            case "S-7" -> new CestGenerator.ChainSpec(dom, len, 0, 1, 0, 3, false);
            case "S-8" -> new CestGenerator.ChainSpec(dom, len, 0, 0, 0, 0, true);
            default -> throw new IllegalArgumentException(fam);
        };
    }

    private static Set<String> trainingSignatures() {
        Set<String> taken = new HashSet<>();
        for (long seed : new long[] { 1, 2, 3 })
            for (CestSession s : new CestData(seed, 500, CestData.Regime.PHYSICAL_ONLY_DISTRACTORS).train) for (CestScenario e : s.episodes) taken.add(CestData.signature(e));
        return taken;
    }

    private static List<CestScenario> cell(String key, int[] lengths, java.util.function.IntFunction<CestGenerator.ChainSpec> spec, Set<String> taken) {
        CestGenerator g = new CestGenerator(BASE_SEED + (key.hashCode() & 0xFFFFF));
        List<CestScenario> out = new ArrayList<>();
        Set<String> seen = new HashSet<>();
        for (int i = 0; i < PER_CELL; i++) {
            int len = lengths[i % lengths.length];
            CestScenario s = null;
            for (int a = 0; a < 200; a++) {
                s = g.chainFamily(spec.apply(len));
                String sig = CestData.signature(s);
                if (!taken.contains(sig) && seen.add(sig)) break;
                s = null;
            }
            if (s == null) throw new IllegalStateException("épisode inédit impossible : " + key);
            out.add(s);
        }
        return out;
    }

    public static Map<String, List<CestScenario>> build() {
        Set<String> taken = trainingSignatures();
        Map<String, List<CestScenario>> t = new LinkedHashMap<>();
        for (CestGenerator.Dom d : DOMS) {
            for (int len = 1; len <= 5; len++) { final int L = len; t.put("L|" + d + "|" + len, cell("L|" + d + "|" + len, new int[] { L }, l -> CestGenerator.ChainSpec.clean(d, l), taken)); }
            for (String f : FAMILIES) t.put("S|" + d + "|" + f, cell("S|" + d + "|" + f, new int[] { 2, 3 }, l -> familySpec(d, f, l), taken));
            t.put("CF|" + d, cell("CF|" + d, new int[] { 2, 3 }, l -> CestGenerator.ChainSpec.clean(d, l), taken));
            t.put("IV|" + d, cell("IV|" + d, new int[] { 2, 3 }, l -> CestGenerator.ChainSpec.clean(d, l), taken));
        }
        return t;
    }
}
