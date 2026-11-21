package fr.rcrn.cogloop.state.experiment;

import fr.rcrn.cogloop.state.*;

import java.util.List;

/** Événement d'un épisode ; surface() = ligne de journal textuelle que verrait un contrôle textuel. */
public interface EpisodeEvent {
    String surface();

    record Observe(Observation obs, String surface) implements EpisodeEvent { }
    record SetGoal(GoalSpec goal, String surface) implements EpisodeEvent { }
    record Interrupt(GoalSpec goal, String surface) implements EpisodeEvent { }
    record Resume(String surface) implements EpisodeEvent { }
    record AddConstraint(ConstraintSpec constraint, String surface) implements EpisodeEvent { }
    record RemoveConstraint(ConstraintSpec constraint, String surface) implements EpisodeEvent { }
    /** Énoncé de l'agent contenant des affirmations (hypothèses) : verbalisation réinjectée dans le journal. */
    record AgentSays(List<Proposition> claims, String surface) implements EpisodeEvent { }
    /** Bruit sans contenu factuel. */
    record Noise(String surface) implements EpisodeEvent { }
}
