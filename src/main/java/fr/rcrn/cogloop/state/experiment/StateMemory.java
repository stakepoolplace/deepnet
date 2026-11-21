package fr.rcrn.cogloop.state.experiment;

import fr.rcrn.cogloop.state.*;
import fr.rcrn.cogloop.state.baseline.PatternExtractor;

import java.util.*;

/**
 * Bras « état structuré ». fromText=false : entrée structurée (STATE). fromText=true : l'état est alimenté par le MÊME
 * extracteur que les contrôles textuels (STATE_PARSED) afin de séparer l'apport de l'architecture de mémoire de
 * celui de la perception structurée.
 */
public final class StateMemory implements MemorySystem {
    public static final Set<String> FUNCTIONAL = new HashSet<>(Lexicon.PREDICATES);
    private final String name;
    private final CognitiveState state;
    private final PatternExtractor extractor;   // null = entrée structurée
    private final Verifier verifier = new FactVerifier();
    private int utterances = 0;

    public StateMemory(String name, VectorLayer vectors, PatternExtractor extractorOrNull) {
        this.name = name;
        this.state = new CognitiveState(FUNCTIONAL, CognitiveState.Limits.defaults(), vectors);
        this.extractor = extractorOrNull;
    }

    public CognitiveState state() { return state; }
    @Override public String name() { return name; }

    private void hear(List<Proposition> claims, String text) {
        state.ingestVerbalization(new Utterance(text, claims), "u" + (utterances++), 0.5);
        state.verifyPending(verifier);
    }

    @Override
    public void feed(EpisodeEvent e) {
        if (extractor != null) { feedParsed(e.surface()); return; }
        if (e instanceof EpisodeEvent.Observe o) state.observe(o.obs());
        else if (e instanceof EpisodeEvent.Noise n) state.observe(new Observation(null, "noise", n.surface()));
        else if (e instanceof EpisodeEvent.SetGoal g) state.setGoal(g.goal());
        else if (e instanceof EpisodeEvent.Interrupt g) state.interrupt(g.goal());
        else if (e instanceof EpisodeEvent.Resume) state.resume();
        else if (e instanceof EpisodeEvent.AddConstraint c) state.addConstraint(c.constraint());
        else if (e instanceof EpisodeEvent.RemoveConstraint c) state.removeConstraint(c.constraint());
        else if (e instanceof EpisodeEvent.AgentSays a) hear(a.claims(), a.surface());
    }

    private void feedParsed(String line) {
        PatternExtractor.Parsed p = extractor.parse(line);
        if (p.agent()) {
            List<Proposition> claims = new ArrayList<>();
            for (PatternExtractor.Item it : p.items()) if (it instanceof PatternExtractor.FactItem f) claims.add(f.proposition());
            if (!claims.isEmpty()) hear(claims, line);
            return;
        }
        for (PatternExtractor.Item it : p.items()) {
            if (it instanceof PatternExtractor.FactItem f) state.observe(new Observation(f.proposition(), f.source() == null ? "inconnue" : f.source(), line));
            else if (it instanceof PatternExtractor.GoalSet g) state.setGoal(g.goal());
            else if (it instanceof PatternExtractor.GoalPush g) state.interrupt(g.goal());
            else if (it instanceof PatternExtractor.GoalPop) state.resume();
            else if (it instanceof PatternExtractor.ConAdd c) state.addConstraint(c.constraint());
            else if (it instanceof PatternExtractor.ConRemove c) state.removeConstraint(c.constraint());
        }
    }

    @Override
    public Answer lookup(String subject, String predicate) {
        CognitiveState.Lookup l = state.lookup(subject, predicate);
        Set<String> srcs = new LinkedHashSet<>();
        for (CognitiveState.Candidate c : l.candidates()) srcs.addAll(c.sources());
        return switch (l.kind()) {
            case ABSENT -> new Answer(Kind.ABSENT, null, Set.of());
            case CONFLICT -> new Answer(Kind.CONFLICT, null, srcs);
            case VALUE -> new Answer(Kind.VALUE, l.candidates().get(0).object(), srcs);
        };
    }

    @Override public String activeGoal() { GoalSpec g = state.activeGoal(); return g == null ? null : g.id(); }
    @Override public Set<String> constraints() { return state.constraints(); }
    @Override public boolean isEstablishedFact(Proposition p) { return state.isEstablishedFact(p); }
}
