package fr.rcrn.core;

import fr.rcrn.concept.ConceptComposer;
import fr.rcrn.concept.ConceptEncoder;
import fr.rcrn.graph.ThoughtReifier;
import fr.rcrn.neural.CestModel;
import fr.rcrn.neural.RcrnModel;
import fr.rcrn.neural.ad.ParamStore;

/** Adaptateurs EN LECTURE : retournent les instances mêmes du modèle (aucune copie, aucune réinitialisation). */
public final class ConceptualCores {
    private ConceptualCores() { }

    public static ConceptualCore of(CestModel m) {
        return new ConceptualCore() {
            public String family() { return "CEST"; }
            public String vocabularyName() { return "CestVocabulary"; }
            public int dimension() { return m.cfg.d; }
            public ConceptEncoder encoder() { return m.encoder; }
            public ConceptComposer composer() { return m.composer; }
            public ThoughtReifier reifier() { return m.reifier; }
            public ParamStore params() { return m.ps; }
        };
    }

    public static ConceptualCore of(RcrnModel m) {
        return new ConceptualCore() {
            public String family() { return "RCRN"; }
            public String vocabularyName() { return "WorldVocabulary"; }
            public int dimension() { return m.encoder.d; }
            public ConceptEncoder encoder() { return m.encoder; }
            public ConceptComposer composer() { return m.composer; }
            public ThoughtReifier reifier() { return m.reifier; }
            public ParamStore params() { return m.ps; }
        };
    }
}
