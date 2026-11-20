package fr.rcrn.neural;

import fr.rcrn.concept.ConceptComposer;
import fr.rcrn.concept.ConceptEncoder;
import fr.rcrn.neural.ad.*;

import java.util.List;

/**
 * Définitions des pertes (chacune avec une implémentation réelle et un rôle précis) :
 *  L_composition : la proposition composée doit permettre de retrouver l'identité de CHACUN de ses 4 slots ;
 *  L_valeur      : la pensée réifiée doit être lisible comme une valeur temporelle (heure / durée) ;
 *  L_pointeur    : l'attention doit désigner les opérandes de la dérivation de référence ;
 *  L_operation   : le choix de l'opération (retrancher / ajouter) ;
 *  L_evaluation  : plausibilité d'une composition (positive = dérivation correcte, négative = opérande erroné) ;
 *  L_relations   : classification du type de relation entre deux concepts ;
 *  L_conflit     : détection de conflit entre deux propositions ;
 *  L_planification : imitation des premières actions optimales (cibles douces) ;
 *  L_pertinence  : l'activation doit couvrir les concepts pertinents du contexte.
 */
public final class LossFunctions {
    private LossFunctions() { }

    /** L_composition : somme des entropies croisées des 4 slots (les slots vides ciblent <EMPTY>). */
    public static Mat composition(ConceptComposer composer, ConceptEncoder enc, ConceptComposer.Composed c, List<String> names) {
        Mat sum = null;
        for (int s = 0; s < ConceptComposer.SLOTS; s++) {
            int tgt = s < names.size() ? enc.index(names.get(s)) : enc.index(ConceptEncoder.EMPTY);
            Mat l = Ops.crossEntropy(composer.slotLogits(c.embedding, s), tgt);
            sum = sum == null ? l : Ops.add(sum, l);
        }
        return Ops.scale(sum, 1.0 / ConceptComposer.SLOTS);
    }

    public static Mat weighted(Mat loss, double w) { return Ops.scale(loss, w); }

    public static Mat sum(List<Mat> parts) {
        Mat s = null;
        for (Mat m : parts) s = s == null ? m : Ops.add(s, m);
        return s;
    }
}
