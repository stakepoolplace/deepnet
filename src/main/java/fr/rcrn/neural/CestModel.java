package fr.rcrn.neural;

import fr.rcrn.attention.ContextualAttention;
import fr.rcrn.concept.*;
import fr.rcrn.context.*;
import fr.rcrn.graph.ThoughtReifier;
import fr.rcrn.math.*;
import fr.rcrn.neural.ad.*;
import fr.rcrn.skill.*;
import fr.rcrn.focus.*;
import fr.rcrn.world.cest.CestOntology;
import fr.rcrn.world.cest.CestVocabulary;

import java.util.*;

/**
 * Modèle CEST. Tous les modules partagent l'encodeur de concepts, le moteur de composition et le réificateur de RCRN ; les
 * variantes ne diffèrent QUE par la façon dont le contexte actif est produit :
 *   A : contexte = f(domaine, objectif)            (RCRN initial, aucune création de nœud contextuel)
 *   B : contexte = mélange d'une LISTE FERMÉE de catégories apprises (routeur)
 *   C : contexte = composition de concepts actifs, réifiée comme un nouveau concept (émergence)
 *   D : C + lecture d'une mémoire de contextes construits dans des épisodes précédents
 */
public final class CestModel {
    public static final int NREL_PTR = 6;       // FOCUS, DERIVED, CONSUMED, NULL, NEXT, SUIT_UN_NOEUD
    public static final String[] SKILLS = { "ARITHMETIC", "COMPARISON", "CONVERSION", "LOOKUP" };

    public final CestConfig cfg;
    public final ParamStore ps = new ParamStore();
    public final Random rnd;
    public final ConceptEncoder encoder;
    public final ConceptComposer composer;
    public final ThoughtReifier reifier;
    public final SkillRegistry skills;
    public final SkillActivationNetwork skillNet;
    public final MathematicalOperationSelector opSel;
    public final ContextualAttention pooler, ptrA, ptrB;
    public final Mlp poolQuery, qA, qB;
    public final Linear rootProj, summaryProj, ctxOpHead;
    public final ContextAttentionModulator modulator;
    // variantes
    public final ContextEmergenceNetwork emergence;                 // C, D
    public final ContextualAttention memoryRead;                    // D
    public final Mlp memoryQuery;                                   // D
    public final Mlp router;                                        // B
    public final Param categories;                                  // B
    // FI (interface factorisée) : descripteur relationnel du mot de relation et gain du canal « concept »
    public final Linear relEnc;
    public final Param gate;
    // Z (moteur de zoom) : table des abstractions, nœuds d'épisode partagés, vecteurs de « tâche », moteur et trois attentions focalisées
    public static final int R_IS_A = 0, R_SLOT_SUBJ = 1, R_SLOT_PRED = 2, R_SLOT_UNIT = 3, R_SLOT_GOAL = 4, R_ABOUT = 5, R_AFTER = 6, R_DERIVED = 7, R_SIM = 8;
    /** Jetons rencontrés dans le RAISONNEMENT pendant l'entraînement (pas dans l'ancrage) : sert à reconnaître les jetons non familiers au test. */
    public final Set<String> reasoningTokens = new HashSet<>();
    public final Embedding absEmb;
    public final Param episodeNodes, purposes;      // lignes : fait, objectif, nul, résultat ; tâches : clé, opération, contexte, focus, suivant
    public final ZoomEngine zoom;
    public final FocusAttention keyAtt, opAtt, ctxAtt;
    /** Canal VECTEUR de la pensée réifiée (cfg.resultVector) : projection de l'embedding composé du résultat et porte (init 1). */
    public final Linear resultProj;
    public final Param resultGate;
    /** GA (cfg.zoom && cfg.goalAttention) : attention relationnelle focalisée depuis l'objectif et vecteur de tâche [1 x d] (contrôle du réglage de zoom + terme de la requête). */
    public final FocusAttention relAtt;
    public final Param relTask;
    /** JS : (jointStop) tête de compétence lisant les vecteurs de A et de B choisis ; null sinon. Créée en TOUT dernier. */
    public final Mlp jsSkill;
    /** RB : liaison rôle / entité (cfg.roleBinding) ; null sinon. Créée en TOUT dernier (aucun tirage antérieur n'est modifié). */
    public final RoleBinder roleBinder;

    public static RelationSchema focusSchema() {
        RelationSchema s = new RelationSchema();
        s.register("IS_A", true);
        for (String r : new String[] { "SLOT_SUBJ", "SLOT_PRED", "SLOT_UNIT", "SLOT_GOAL", "ABOUT", "AFTER", "DERIVED", "SIMILAR" }) s.register(r, false);
        return s;
    }

    public CestModel(CestConfig cfg) {
        this.cfg = cfg;
        this.rnd = new Random(cfg.seed);
        int d = cfg.d, h = cfg.hidden;
        encoder = new ConceptEncoder(ps, d, CestVocabulary.entries(), rnd);
        composer = new ConceptComposer(ps, encoder, h, rnd);
        reifier = new ThoughtReifier(ps, d, rnd);
        skills = new SkillRegistry(ps, d, cfg.skillCapacity, rnd);
        skills.register(MathematicalReasoningSkill.arithmetic());
        skills.register(MathematicalReasoningSkill.comparison());
        skills.register(MathematicalReasoningSkill.conversion());
        skills.register(new LookupSkill());
        skillNet = new SkillActivationNetwork(ps, skills, d, h, rnd);
        opSel = new MathematicalOperationSelector(ps, d, h, rnd);
        poolQuery = new Mlp(ps, "pool.q", d, h, d, rnd);
        pooler = new ContextualAttention(ps, "pool", d, cfg.heads, NREL_PTR, true, false, rnd);   // résumé guidé par les relations du graphe
        qA = new Mlp(ps, "ptrA.q", 4 * d, h, d, rnd);
        qB = new Mlp(ps, "ptrB.q", 4 * d, h, d, rnd);
        ptrA = new ContextualAttention(ps, "ptrA", d, cfg.heads, NREL_PTR, true, true, cfg.zoom, rnd);
        ptrB = new ContextualAttention(ps, "ptrB", d, cfg.heads, NREL_PTR, true, true, cfg.zoom, rnd);
        rootProj = new Linear(ps, "root.proj", 2 * d, d, rnd);
        summaryProj = new Linear(ps, "summary.proj", 3, d, rnd);    // comptages structurels observables du graphe
        modulator = new ContextAttentionModulator(ps, d, rnd);
        ctxOpHead = new Linear(ps, "ctx.ophead", d, Operation.values().length, rnd);   // association contexte -> opération (supervision auxiliaire)
        boolean emergent = cfg.variant == CestConfig.Variant.C_EMERGENT || cfg.variant == CestConfig.Variant.D_EMERGENT_MEMORY || cfg.zoomEmergence;
        emergence = emergent ? new ContextEmergenceNetwork(ps, d, h, cfg.heads, rnd) : null;
        boolean mem = cfg.variant == CestConfig.Variant.D_EMERGENT_MEMORY;
        memoryRead = mem ? new ContextualAttention(ps, "memread", d, cfg.heads, 0, false, false, rnd) : null;
        memoryQuery = mem ? new Mlp(ps, "memread.q", 2 * d, h, d, rnd) : null;
        boolean routed = cfg.variant == CestConfig.Variant.B_PREDEFINED_ROUTER;
        router = routed ? new Mlp(ps, "router", 3 * d, h, cfg.routerCategories, rnd) : null;
        relEnc = cfg.factored ? new Linear(ps, "fi.rel", d, d, rnd) : null;
        gate = cfg.factored ? ps.add(Param.constant("fi.gate", 1, d, 0.0)) : null;
        categories = routed ? ps.add(Param.normal("router.categories", cfg.routerCategories, d, 0.5, rnd)) : null;

        // moteur de zoom : paramètres créés en DERNIER pour ne pas modifier l'initialisation des variantes existantes
        if (cfg.zoom) {
            absEmb = new Embedding(ps, "focus.abs", CestOntology.abstractionNames().size(), d, rnd);
            episodeNodes = ps.add(Param.normal("focus.nodes", 4, d, 0.3, rnd));
            purposes = ps.add(Param.normal("focus.purposes", 5, d, 0.5, rnd));
            zoom = new ZoomEngine(ps, "focus.zoom", d, h, 9, cfg.zoomHops, rnd);
            keyAtt = new FocusAttention(ps, "focus.key", d, cfg.focusEps, rnd);
            opAtt = new FocusAttention(ps, "focus.op", d, cfg.focusEps, rnd);
            ctxAtt = new FocusAttention(ps, "focus.ctx", d, cfg.focusEps, rnd);
        } else { absEmb = null; episodeNodes = null; purposes = null; zoom = null; keyAtt = null; opAtt = null; ctxAtt = null; }
        resultProj = (cfg.zoom && cfg.resultVector) ? new Linear(ps, "focus.resproj", d, d, rnd) : null;
        resultGate = (cfg.zoom && cfg.resultVector) ? ps.add(Param.constant("focus.resgate", 1, d, 1.0)) : null;
        // GA : paramètres créés TOUT À LA FIN (aucun tirage antérieur n'est modifié) et seulement si le drapeau est actif
        boolean ga = cfg.zoom && cfg.goalAttention;
        relAtt = ga ? new FocusAttention(ps, "focus.rel", d, cfg.relEps, rnd) : null;
        relTask = ga ? ps.add(Param.normal("focus.relTask", 1, d, 0.5, rnd)) : null;
        // JS : paramètres de la sélection conjointe, créés à la toute fin et seulement si jointStop (n'altère pas les tirages des modèles existants)
        jsSkill = cfg.jointStop ? new Mlp(ps, "js.skill", 2 * d, h, d, rnd) : null;
        if (cfg.roleBinding && !(cfg.zoom && cfg.goalAttention)) throw new IllegalArgumentException("roleBinding exige zoom et goalAttention");
        roleBinder = cfg.roleBinding ? new RoleBinder(ps, d, cfg, rnd) : null;
    }

    public long parameterCount() { return ps.count(); }

    /** Compétence « lecture » : désigne un concept existant, sans calcul. */
    static final class LookupSkill implements CognitiveSkill {
        @Override public String id() { return "LOOKUP"; }
        @Override public boolean supports(Operation op) { return op == Operation.NONE; }
        @Override public SkillResult execute(Operation op, TypedValue a, TypedValue b) { return SkillResult.ok(a); }
    }
}
