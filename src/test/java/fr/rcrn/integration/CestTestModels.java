package fr.rcrn.integration;

import fr.rcrn.evaluation.CestTraining;
import fr.rcrn.neural.*;
import fr.rcrn.world.cest.CestData;

import java.io.File;
import java.util.EnumMap;
import java.util.Map;

/**
 * Modèles CEST pour les tests : ceux du benchmark (graine 1, experiments/models/) s'ils existent, sinon entraînement local
 * (n = 300, 14 epochs) mis en cache. Les jeux de test sont ceux de CestData (graines fixes), jamais utilisés pour l'entraînement.
 */
public final class CestTestModels {
    private CestTestModels() { }

    private static final Map<CestConfig.Variant, CestModel> CACHE = new EnumMap<>(CestConfig.Variant.class);
    private static CestData data;

    public static synchronized CestData data() {
        if (data == null) data = new CestData(1, 300);
        return data;
    }

    public static synchronized CestModel get(CestConfig.Variant v) throws Exception {
        CestModel m = CACHE.get(v);
        if (m != null) return m;
        File bench = new File("experiments/models/cest_" + v + ".json");
        File local = new File("target/cest-test-models/cest_" + v + ".json");
        if (bench.exists()) m = CestModelSerializer.load(bench);
        else if (local.exists()) m = CestModelSerializer.load(local);
        else {
            CestConfig cfg = new CestConfig();
            cfg.variant = v;
            m = new CestModel(cfg);
            CestTraining.train(m, data(), 14, true, null);
            CestModelSerializer.save(m, local);
        }
        CACHE.put(v, m);
        return m;
    }
}
