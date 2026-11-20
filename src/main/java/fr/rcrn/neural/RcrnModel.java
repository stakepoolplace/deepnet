package fr.rcrn.neural;

import fr.rcrn.attention.ContextualAttention;
import fr.rcrn.concept.*;
import fr.rcrn.graph.ThoughtReifier;
import fr.rcrn.neural.ad.*;
import fr.rcrn.reasoning.TemporalReasoner;
import fr.rcrn.reasoning.ThoughtEvaluator;
import fr.rcrn.world.WorldVocabulary;

import java.util.Random;

/**
 * Modèle RCRN pour le raisonnement temporel récursif : encodeur de concepts, moteur de composition, réificateur,
 * attention contextuelle (deux pointeurs), contrôleur récurrent, module temporel et évaluateur de pensées.
 * Tous les paramètres sont dans un seul {@link ParamStore} (comptage exact, sérialisation, entraînement).
 */
public final class RcrnModel {
    public static final int NREL = 6;   // REQUIRES, DERIVED, CONSUMED, NULL, BEFORE(tip), AFTER(tip)

    public final RcrnConfig cfg;
    public final ParamStore ps = new ParamStore();
    public final Random rnd;
    public final ConceptEncoder encoder;
    public final ConceptComposer composer;
    public final ThoughtReifier reifier;
    public final ContextualAttention attnTime, attnDuration;
    public final Mlp ctrlInit, queryTime, queryDuration;
    public final Linear ctrlUpdate;
    public final TemporalReasoner temporal;
    public final ThoughtEvaluator evaluator;

    public RcrnModel(RcrnConfig cfg) {
        this.cfg = cfg;
        this.rnd = new Random(cfg.seed);
        int d = cfg.d;
        encoder = new ConceptEncoder(ps, d, WorldVocabulary.entries(), rnd);
        composer = new ConceptComposer(ps, encoder, cfg.hidden, rnd);
        reifier = new ThoughtReifier(ps, d, rnd);
        attnTime = new ContextualAttention(ps, "attn.time", d, cfg.heads, NREL, cfg.useRelations, cfg.useContext, rnd);
        attnDuration = new ContextualAttention(ps, "attn.dur", d, cfg.heads, NREL, cfg.useRelations, cfg.useContext, rnd);
        ctrlInit = cfg.useRecurrentState ? new Mlp(ps, "ctrl.init", 2 * d, cfg.hidden, d, rnd) : null;
        queryTime = new Mlp(ps, "q.time", 2 * d, cfg.hidden, d, rnd);
        queryDuration = new Mlp(ps, "q.dur", 3 * d, cfg.hidden, d, rnd);
        ctrlUpdate = cfg.useRecurrentState ? new Linear(ps, "ctrl.update", 2 * d, d, rnd) : null;
        temporal = new TemporalReasoner(ps, d, cfg.hidden, rnd);
        evaluator = new ThoughtEvaluator(ps, d, cfg.hidden, rnd);
    }

    public long parameterCount() { return ps.count(); }
}
