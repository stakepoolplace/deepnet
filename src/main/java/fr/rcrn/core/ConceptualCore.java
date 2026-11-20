package fr.rcrn.core;

import fr.rcrn.concept.ConceptComposer;
import fr.rcrn.concept.ConceptEncoder;
import fr.rcrn.graph.ThoughtReifier;
import fr.rcrn.neural.ad.ParamStore;

import java.util.List;

/**
 * Noyau conceptuel PARTAGÉ (phase 6 du pré-enregistrement RELATIONAL_RELIABILITY) : ce que les modèles RCRN (RcrnModel et ses variantes) et CEST (CestModel)
 * ont réellement en commun. INTERFACE EN LECTURE SEULE : aucun modèle n'est modifié, aucun nom de paramètre, aucun ordre de tirage, aucun format de
 * sauvegarde ne change ; les modèles déjà entraînés se rechargent et décident à l'identique. Une fusion éventuelle fera l'objet d'une décision et d'une
 * validation distinctes (MERGE_RCRN_CEST_PLAN.md).
 */
public interface ConceptualCore {
    /** « RCRN » ou « CEST ». */
    String family();
    /** Nom du vocabulaire élémentaire utilisé par l'encodeur. */
    String vocabularyName();
    int dimension();
    ConceptEncoder encoder();
    ConceptComposer composer();
    ThoughtReifier reifier();
    ParamStore params();

    /** Noms des paramètres appartenant aux modules communs (encodeur, compositeur, réificateur), dans l'ordre de création. */
    default List<String> sharedParameterNames() {
        return params().all().stream().map(p -> p.name).filter(n -> n.startsWith("enc.") || n.startsWith("comp.") || n.startsWith("reif.") || n.startsWith("composer") || n.startsWith("reifier")).toList();
    }
}
