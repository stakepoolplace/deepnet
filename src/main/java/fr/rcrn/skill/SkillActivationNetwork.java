package fr.rcrn.skill;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.List;
import java.util.Random;

/**
 * Réseau d'activation des compétences : projette (contexte, objectif, résumé des concepts actifs) dans l'espace des embeddings de
 * compétences et score chaque compétence ENREGISTRÉE par produit scalaire. L'association contexte -> compétence est APPRISE.
 */
public final class SkillActivationNetwork {
    private final SkillRegistry registry;
    private final Mlp proj;

    public SkillActivationNetwork(ParamStore ps, SkillRegistry registry, int d, int hidden, Random rnd) {
        this.registry = registry;
        this.proj = new Mlp(ps, "skillnet", 3 * d, hidden, d, rnd);
    }

    /** Logits [1 × nbCompétences]. */
    public Mat logits(Mat context, Mat goal, Mat pooled) {
        Mat q = proj.forward(Ops.concatCols(List.of(context, goal, pooled)));
        return Ops.matmul(q, Ops.transpose(registry.embeddings()));
    }
}
