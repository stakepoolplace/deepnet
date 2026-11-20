package fr.rcrn.neural;

import fr.rcrn.attention.ConceptActivation;
import fr.rcrn.attention.ContextualAttention;
import fr.rcrn.concept.ConceptEncoder;
import fr.rcrn.graph.RelationType;
import fr.rcrn.neural.ad.*;
import fr.rcrn.world.*;

import java.util.*;

/**
 * Pertinence contextuelle : à partir du contexte (dehors / dedans / en mouvement), de l'objectif et du véhicule, l'attention
 * apprend QUELS concepts activer. La pertinence de référence vient de la structure du monde (supervision) ; aucune pondération
 * n'est écrite à la main. Caractéristique de relation observable : « le candidat est une PARTIE du véhicule » (ontologie).
 */
public final class ContextModel {
    public final RcrnConfig cfg;
    public final ParamStore ps = new ParamStore();
    public final ConceptEncoder encoder;
    private final ContextualAttention attn;
    private final Mlp query;
    private final Ontology ontology = new Ontology();

    public ContextModel(RcrnConfig cfg) {
        this.cfg = cfg;
        Random rnd = new Random(cfg.seed);
        encoder = new ConceptEncoder(ps, cfg.d, WorldVocabulary.entries(), rnd);
        attn = new ContextualAttention(ps, "ctx", cfg.d, cfg.heads, 1, cfg.useRelations, cfg.useContext, rnd);
        query = new Mlp(ps, "ctx.q", 3 * cfg.d, cfg.hidden, cfg.d, rnd);
    }

    public static String goalFor(String context) {
        return switch (context) {
            case ContextWorld.OUTSIDE -> "GOAL_ENTER";
            case ContextWorld.INSIDE -> "GOAL_DRIVE";
            default -> "GOAL_STOP";
        };
    }

    /** Distribution d'attention [1 × nCandidats]. */
    public Mat attention(String vehicle, String context, String goal, List<String> candidates) {
        Mat v = encoder.embed(vehicle), c = encoder.embed(context), g = encoder.embed(goal);
        Mat q = query.forward(Ops.concatCols(List.of(c, g, v)));
        Mat K = encoder.embedAll(candidates);
        double[][][] rel = new double[1][1][candidates.size()];
        for (int j = 0; j < candidates.size(); j++)
            rel[0][0][j] = ontologyPart(candidates.get(j), vehicle) ? 1 : 0;
        return attn.forward(q, K, rel, c, g, null).weights;
    }

    private boolean ontologyPart(String part, String vehicle) {
        for (Ontology.Triple t : ontology.triples) if (t.rel() == RelationType.PART_OF && t.head().equals(part) && t.tail().equals(vehicle)) return true;
        return false;
    }

    public ConceptActivation activate(String vehicle, String context, List<String> candidates) {
        Mat w = attention(vehicle, context, goalFor(context), candidates);
        return new ConceptActivation(candidates, w.copyOfRow(0));
    }

    /** L_pertinence : -moyenne des log-poids d'attention des concepts pertinents. */
    public Mat loss(String vehicle, String context, List<String> candidates, Set<String> relevant) {
        Mat w = attention(vehicle, context, goalFor(context), candidates);
        Mat sum = null;
        for (int j = 0; j < candidates.size(); j++) {
            if (!relevant.contains(candidates.get(j))) continue;
            Mat l = Ops.nll(w, j);
            sum = sum == null ? l : Ops.add(sum, l);
        }
        return Ops.scale(sum, 1.0 / relevant.size());
    }

    public static List<String> candidates(Random rnd) {
        List<String> c = new ArrayList<>();
        for (List<String> l : ContextWorld.RELEVANT.values()) for (String s : l) if (!c.contains(s)) c.add(s);
        List<String> d = new ArrayList<>(ContextWorld.DISTRACTORS);
        Collections.shuffle(d, rnd);
        c.addAll(d.subList(0, 3 + rnd.nextInt(d.size() - 2)));
        Collections.shuffle(c, rnd);
        return c;
    }
}
