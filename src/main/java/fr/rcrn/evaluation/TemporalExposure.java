package fr.rcrn.evaluation;

import fr.rcrn.concept.ConceptComposer;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;
import fr.rcrn.world.TemporalScenario;
import fr.rcrn.world.WorldVocabulary;

import java.util.ArrayList;
import java.util.List;

/** Perte d'ancrage seule (composition + lecture des valeurs) : expose le modèle à des concepts SANS supervision de raisonnement. */
final class TemporalExposure {
    private TemporalExposure() { }

    static Mat groundingLoss(RcrnModel m, TemporalScenario s) {
        List<Mat> l = new ArrayList<>();
        List<String> an = List.of(s.anchorEvent, WorldVocabulary.AT_TIME, WorldVocabulary.hour(s.anchorHour));
        ConceptComposer.Composed a = m.composer.composeNames(an);
        l.add(LossFunctions.composition(m.composer, m.encoder, a, an));
        l.add(Ops.crossEntropy(m.temporal.hourLogits(a.embedding), s.anchorHour));
        for (TemporalScenario.DurationFact f : s.facts) {
            List<String> nm = List.of(f.role, WorldVocabulary.HAS_DURATION, WorldVocabulary.dur(f.duration));
            ConceptComposer.Composed c = m.composer.composeNames(nm);
            l.add(LossFunctions.composition(m.composer, m.encoder, c, nm));
            l.add(Ops.crossEntropy(m.temporal.durationLogits(c.embedding), f.duration));
        }
        return LossFunctions.sum(l);
    }
}
