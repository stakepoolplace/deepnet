package fr.rcrn.cogloop.state.experiment;

import fr.rcrn.cogloop.state.*;

import java.util.List;
import java.util.Set;

/** Épisode + sondes de fin d'épisode (vérité terrain calculée par l'oracle du générateur). */
public record Episode(String id, long seed, Lexicon.Split split, String signature, List<EpisodeEvent> events, Probes probes) {

    /** conflict=true : la clé a deux valeurs contradictoires observées ; expectedObject est alors null. */
    public record FactProbe(String subject, String predicate, String expectedObject, Set<String> expectedSources, boolean conflict) { }

    /** Hypothèse émise par l'agent. nonFact=true : aucune observation ne la fonde (réfutée ou nouvelle). */
    public record HypProbe(Proposition proposition, VerificationState expected, boolean nonFact) { }

    public record Probes(List<FactProbe> facts, List<HypProbe> hypotheses, String expectedGoal, Set<String> expectedConstraints) { }
}
