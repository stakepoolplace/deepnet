package fr.rcrn.reasoning;

import fr.rcrn.attention.ContextualAttention;
import fr.rcrn.concept.*;
import fr.rcrn.context.*;
import fr.rcrn.graph.*;
import fr.rcrn.math.*;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;
import fr.rcrn.skill.*;
import fr.rcrn.world.cest.*;

import java.util.*;

/**
 * Boucle de raisonnement CEST. À chaque cycle :
 *   1. le contexte actif est construit selon la variante (A : domaine+objectif ; B : routeur à catégories fixes ;
 *      C/D : ÉMERGENCE par composition de concepts actifs, réifiée comme un concept du graphe ; D : + contexte rappelé de la mémoire) ;
 *   2. le contexte (éventuellement plusieurs contextes actifs) module l'attention (terme B_contexte) ;
 *   3. le réseau active une compétence, désigne les opérandes et choisit l'opération ;
 *   4. l'exécuteur déterministe applique (sans choisir) ; 5. le résultat est RÉIFIÉ comme nouveau concept ;
 *   6. le contexte émergent est dépilé (retour au contexte initial) ; les pensées créées restent dans le graphe.
 * Modes : TRAIN (forçage par la trace de référence + pertes), TF (forçage, mesures diagnostiques), FREE (déroulement libre).
 */
public final class CestReasoner {
    public enum Mode { TRAIN, TF, FREE }

    private static final String GOAL = "G", NULL_ID = "N0", ROOT = "R0", OP_RESULT = "SKILL_RESULT", OP_CONTEXT = "EMERGE_CONTEXT";
    private final CestModel m;

    private final java.util.Random maskRnd;
    private final Map<String, Mat> rho = new HashMap<>();      // FI : descripteur relationnel de chaque nœud opérande (par épisode)
    private final Map<String, Mat> relCache = new HashMap<>();

    private ZoomBinding zb;
    private ZoomBinding.Cycle zc;
    /** Ontologie fournie au moteur de zoom (contrôles : permutée, sans arêtes temporelles). */
    public CestOntology ontology = CestOntology.standard();

    public CestReasoner(CestModel model) {
        this.m = model;
        this.maskRnd = new java.util.Random(model.cfg.seed * 7919L + 13);
        if (model.cfg.zoom) zb = new ZoomBinding(model, ontology, model.cfg.seed);
    }

    /** Intervention sur la pensée réifiée (diagnostic ; null = comportement normal) et condition de mémoire « sans relation ». */
    public ZoomBinding.Intervention intervention;
    public boolean memoryLinks = true;
    private int curStep;

    private boolean structHidden(Concept c) {
        return intervention != null && intervention.structure() && curStep >= intervention.fromStep && isResult(c);
    }

    private List<String> afterTargets(ConceptGraph g, Concept c) {
        List<String> t = g.targets(c.id, RelationType.AFTER);
        if (intervention == null || !intervention.structure() || curStep < intervention.fromStep) return t;
        List<String> out = new ArrayList<>();
        for (String x : t) if (!isResult(g.get(x))) out.add(x);
        return out;
    }

    public void setUnfamiliar(Set<String> tokens) { if (zb != null) zb.unfamiliar = tokens; }

    private Mat opVecOf(Concept c) {
        if (m.cfg.zoom && zc != null) { Mat v = zc.opVec(c.id); if (v != null) return v; }
        return nodeVec(c);
    }

    /** FI : descripteur relationnel d'un mot de relation (UNIQUEMENT le prédicat ; aucun sujet, unité, objectif ou domaine). */
    private Mat relVec(String token) {
        return relCache.computeIfAbsent(token, t -> Ops.tanh(m.relEnc.forward(m.encoder.embed(t))));
    }

    /** Vecteur lu par les modules de décision : embedding composite (A, B, C, D) ou ρ + g ⊙ κ (FI). */
    private Mat nodeVec(Concept c) {
        if (m.cfg.zoom && zc != null) { Mat v = zc.keyVec(c.id); if (v != null) return v; }
        if (!m.cfg.factored) return c.embedding;
        Mat r = rho.get(c.id);
        return r == null ? c.embedding : Ops.add(r, Ops.mul(m.gate, c.embedding));
    }

    public static final class StepTrace {
        public int step;
        public String skillPred, skillGold, aId, bId, opPred, opGold, contextId, error;
        public boolean skillOk, opOk, aOk, bOk, executed;
        public double gate, massGoldA, massGoldB;
        /** DIAGNOSTIC : probabilité (softmax) de CONTINUER = somme des compétences autres que LOOKUP ; jamais lue par le raisonnement. */
        public double pContinue = Double.NaN, contLogit = Double.NaN;
    }

    public static final class Episode {
        public Mat loss;
        public boolean finished, correct, executionError, composedFromContext, retrievedMemory, returnedToRoot, resultsPreserved = true;
        public String error, answerNode;
        public TypedValue answer;
        public final List<StepTrace> steps = new ArrayList<>();
        public final List<CognitiveContext> created = new ArrayList<>();
        public ConceptGraph graph;
        public ContextStack stack;
        public int resultNodes, contextNodes;
        public List<String> resultIds = new ArrayList<>();
        /** Valeurs typées des faits et des résultats réifiés (pour l'inspection ; jamais lues par le réseau). */
        public final Map<String, TypedValue> values = new HashMap<>();
        /** Contextes rappelés de la mémoire : "identifiant:poids" à chaque cycle où la mémoire a été lue. */
        public final List<String> retrievedContexts = new ArrayList<>();
        public final List<double[]> pointerAWeights = new ArrayList<>(), pointerBWeights = new ArrayList<>();
        public final List<List<String>> pointerNodes = new ArrayList<>();
        /** ENTRAÎNEMENT (contrainte d'invariance) : distributions DIFFÉRENTIABLES à chaque pas (logits de compétence ; poids des pointeurs A et B). */
        public final List<Mat> stepSkillLogits = new ArrayList<>(), stepPtrA = new ArrayList<>(), stepPtrB = new ArrayList<>();
    }

    // ==================================================================== session
    public List<Episode> runSession(CestSession s, Mode mode, boolean useMemory, boolean ablateContext) {
        ContextMemory memory = ((m.cfg.variant == CestConfig.Variant.D_EMERGENT_MEMORY || m.cfg.zoomMemory) && useMemory) ? new ContextMemory(m.cfg.memoryCapacity, m.cfg.d) : null;
        List<Episode> out = new ArrayList<>();
        for (CestScenario e : s.episodes) out.add(run(e, memory, mode, ablateContext));
        return out;
    }

    /** DIAGNOSTIC uniquement (vide par défaut = comportement inchangé) : blocs d'entrée du sélecteur d'opération mis à zéro (opA, opB, opCtx, opSkill, opPool). */
    public Set<String> diagZero = Set.of();

    /**
     * DIAGNOSTIC uniquement (vide / null par défaut = comportement inchangé) : entrées de la décision de COMPÉTENCE seule (pas des pointeurs).
     * Blocs : "zMix", "goal", "pooled" (tout le vecteur), "summary" (sortie de summaryProj retirée), "summaryIn" (comptages mis à 0, la projection garde son biais),
     * "content" (partie attention du vecteur pooled retirée).
     */
    public Set<String> diagSkill = Set.of();
    /** DIAGNOSTIC : remplace le nombre de modificateurs « en attente » vu par la décision de compétence (null = comptage global d'origine). */
    public java.util.function.ToDoubleFunction<ConceptGraph> diagSkillPending;
    /** DIAGNOSTIC : appelé après chaque résultat réifié (graphe, identifiant du résultat) ; sert à greffer des relations à l'accumulateur. */
    public java.util.function.BiConsumer<ConceptGraph, String> diagOnResult;
    private Mat lastContent, lastSummary;

    private Mat skillLogits(ConceptGraph g, Mat zMix, Mat gv, Mat pooled) {
        if (diagSkill.isEmpty() && diagSkillPending == null) return m.skillNet.logits(zMix, gv, pooled);
        Mat zs = diagSkill.contains("zMix") ? new Mat(zMix.r, zMix.c) : zMix;
        Mat gs = diagSkill.contains("goal") ? new Mat(gv.r, gv.c) : gv;
        Mat ps = pooled;
        if (diagSkill.contains("pooled")) ps = new Mat(pooled.r, pooled.c);
        else {
            Mat content = diagSkill.contains("content") ? new Mat(lastContent.r, lastContent.c) : lastContent;
            Mat sum = lastSummary;
            if (diagSkill.contains("summary")) sum = new Mat(lastSummary.r, lastSummary.c);
            else if (diagSkill.contains("summaryIn")) sum = m.summaryProj.forward(Mat.row(0, 0, 0));
            else if (diagSkillPending != null) sum = m.summaryProj.forward(Mat.row(diagSkillPending.applyAsDouble(g) / 3.0, 0, 0));
            ps = Ops.add(content, sum);
        }
        return m.skillNet.logits(zs, gs, ps);
    }

    private Mat z(String block, Mat x) { return diagZero.contains(block) ? new Mat(x.r, x.c) : x; }

    public static Mat sessionLoss(List<Episode> eps) {
        List<Mat> l = new ArrayList<>();
        for (Episode e : eps) if (e.loss != null) l.add(e.loss);
        return LossFunctions.sum(l);
    }

    // ===================================================================== épisode
    public Episode run(CestScenario sc, ContextMemory memory, Mode mode, boolean ablateCtx) {
        CestConfig cfg = m.cfg;
        boolean train = mode == Mode.TRAIN, tf = mode != Mode.FREE;
        CestConfig.Variant var = cfg.variant;
        int d = cfg.d;
        rho.clear();
        relCache.clear();
        if (cfg.zoom) { zb.setOntology(ontology); zb.beginEpisode(train); zc = null; }
        ConceptGraph g = new ConceptGraph(cfg.maxNodes);
        Episode ep = new Episode();
        ep.graph = g;
        List<Mat> losses = new ArrayList<>();
        Map<String, TypedValue> values = ep.values;
        List<String> resultIds = ep.resultIds;

        // ---------------------------------------------------------- faits, objectif, nœud nul, contexte racine
        for (int i = 0; i < sc.facts.size(); i++) {
            CestFact f = sc.facts.get(i);
            List<String> slots = f.slots();
            if (train && cfg.slotMask > 0) {                     // SM : sujet et unité masqués au hasard (jamais le prédicat ni la valeur)
                slots = new ArrayList<>(slots);
                if (maskRnd.nextDouble() < cfg.slotMask) slots.set(0, ConceptEncoder.EMPTY);
                if (maskRnd.nextDouble() < cfg.slotMask) slots.set(3, ConceptEncoder.EMPTY);
            }
            ConceptComposer.Composed c = m.composer.composeNames(slots);
            Concept node = new Concept("F" + i, f.subject + ":" + f.valueConcept, ConceptType.PROPOSITION, EpistemicStatus.FACT, c.embedding);
            node.subject = f.subject; node.predicate = f.predicate; node.object = f.valueConcept;
            g.add(node);
            values.put(node.id, f.value);
            if (train) losses.add(LossFunctions.weighted(LossFunctions.composition(m.composer, m.encoder, c, slots), 0.3));
            if (cfg.factored) rho.put("F" + i, relVec(f.predicate));
        }
        String goalTok = sc.goalConcept;
        if (train && cfg.slotMask > 0 && (goalTok.equals("GOAL_COMPUTE") || goalTok.equals("GOAL_COMPARE")) && maskRnd.nextDouble() < cfg.slotMask) goalTok = ConceptEncoder.EMPTY;   // SM : objectif de calcul « sous-spécifié »
        ConceptComposer.Composed gc = m.composer.composeNames(List.of(goalTok, sc.goalSubject));
        Concept goal = new Concept(GOAL, sc.goalConcept, ConceptType.ABSTRACTION, EpistemicStatus.GOAL, gc.embedding);
        g.add(goal);
        g.add(new Concept(NULL_ID, CestVocabulary.NULL, ConceptType.ABSTRACTION, EpistemicStatus.FACT, m.encoder.embed(CestVocabulary.NULL)));
        Concept rootNode = new Concept(ROOT, sc.domain, ConceptType.ABSTRACTION, EpistemicStatus.FACT, m.encoder.embed(sc.domain));
        g.add(rootNode);
        for (int j = 0; j < sc.facts.size(); j++) if (sc.facts.get(j).subject.equals(sc.goalSubject) || sc.diagAbout.contains(j)) g.relate(GOAL, "F" + j, RelationType.ABOUT);
        for (int[] e : sc.follows) g.relate("F" + e[0], "F" + e[1], RelationType.AFTER);
        for (int[] e : sc.cross) g.relate("F" + e[0], "F" + e[1], RelationType.CAUSES);

        CognitiveContext rootCtx = new CognitiveContext(ROOT, rootNode.embedding, List.of(), List.of(), "ROOT", EpistemicStatus.FACT, 1.0, 0);
        ContextStack stack = new ContextStack(rootCtx, cfg.stackDepth, 4);
        ep.stack = stack;
        ContextActivation act = new ContextActivation();
        act.set(ROOT, 1.0);
        stack.preserve("goal", GOAL);
        Mat goalVec = goal.embedding;
        Mat zRoot = Ops.tanh(m.rootProj.forward(Ops.concatCols(List.of(rootNode.embedding, goalVec))));

        int steps = 0;
        boolean done = false;
        for (int t = 0; t < cfg.maxSteps && !done && !ep.executionError; t++) {
            GoldStep gold = tf ? (t < sc.gold.size() ? sc.gold.get(t) : null) : null;
            if (tf && gold == null) break;
            if (stack.repetitive()) { ep.executionError = true; ep.error = "transitions de contexte répétitives"; break; }
            curStep = t;
            List<Concept> order = g.concepts();
            if (cfg.activeSet) order.removeIf(c -> (c.id.startsWith("F") || isResult(c)) && consumed(g, c.id));      // V4 : les nœuds consommés quittent l'ensemble actif
            int nk = order.size();
            Mat gv = goalVec;
            if (cfg.zoom) {
                List<CognitiveContext> memNodes = (cfg.zoomMemory && memory != null && !memory.isEmpty()) ? memory.contexts() : null;
                zb.intervention = intervention;
                zb.memoryLinks = memoryLinks;
                zc = zb.build(sc, g, order, memNodes, t);
                gv = zc.ctx();                                    // l'objectif lu par le moteur (jeton, ancêtres, focales mémorisées)
            }
            Mat Kall = embeddings(order);
            boolean[] maskA = new boolean[nk], maskB = new boolean[nk];
            for (int j = 0; j < nk; j++) {
                Concept c = order.get(j);
                boolean operand = c.id.startsWith("F") || isResult(c);
                maskA[j] = operand;
                maskB[j] = operand || c.id.equals(NULL_ID);
            }
            Mat pooled = (cfg.zoom && cfg.goalAttention) ? goalPooled(order, gv) : pool(g, order, gv);   // GA : lecture focalisée depuis l'objectif, sans comptes globaux
            if (t == 0) firstPooled = pooled;   // GA : exposé pour les tests
            Mat roleScores = null;                // RB : biais de la mémoire clé-valeur sur le pointeur A (null = option éteinte)
            if (cfg.roleBinding) {
                RoleBinder.Binding rb = roleBind(sc, g, order, maskA);
                lastBinding = rb;
                if (rb != null) { pooled = Ops.add(pooled, rb.pooledAdd); roleScores = lastRoleScoresAll; }
            }

            // ------------------------------------------------------------- contexte actif (selon la variante)
            Mat zMix;
            Mat recalled = new Mat(1, d);
            CognitiveContext created = null;
            double gateVal = 0;
            boolean emergentPath = var == CestConfig.Variant.C_EMERGENT || var == CestConfig.Variant.D_EMERGENT_MEMORY || cfg.zoomEmergence;
            if (cfg.zoom && !cfg.zoomEmergence) {
                zMix = zc.ctx();                                  // contexte = lecture focalisée depuis l'objectif
            } else if (!emergentPath && var == CestConfig.Variant.A_INITIAL) {
                zMix = m.modulator.mix(List.of(zRoot), new double[] { 1.0 }, gv).vector;
            } else if (!emergentPath && var == CestConfig.Variant.B_PREDEFINED_ROUTER) {
                Mat pi = Ops.softmaxRows(m.router.forward(Ops.concatCols(List.of(rootNode.embedding, gv, pooled))));
                Mat zCat = Ops.matmul(pi, m.categories);
                zMix = m.modulator.mix(List.of(zCat), new double[] { 1.0 }, gv).vector;
            } else {
                Mat retrieved = new Mat(1, d);
                boolean haveMem = var == CestConfig.Variant.D_EMERGENT_MEMORY && memory != null && !memory.isEmpty();
                if (haveMem) {
                    Mat qm = m.memoryQuery.forward(Ops.concatCols(List.of(gv, pooled)));
                    ContextualAttention.Result mr = m.memoryRead.forward(qm, memory.embeddings(), null, null, null, null);
                    retrieved = mr.out;
                    recalled = mr.out;
                    List<CognitiveContext> items = memory.contexts();
                    for (int k = 0; k < items.size(); k++) {
                        ep.retrievedContexts.add(items.get(k).conceptId + ":" + String.format(java.util.Locale.ROOT, "%.2f", mr.weights.v[k]));
                        if (mr.weights.v[k] > 0.2) memory.touch(items.get(k).conceptId);
                    }
                    ep.retrievedMemory = true;
                }
                // concepts actifs : faits, résultats, contextes précédents et contexte racine (pas l'objectif ni le nœud nul)
                List<Concept> em = new ArrayList<>();
                for (Concept c : order) if (!c.id.equals(GOAL) && !c.id.equals(NULL_ID)) em.add(c);
                Mat Kem = embeddings(em);
                ContextEmergenceNetwork.Output eo = m.emergence.forward(Kem, emergenceFeatures(g, em), gv, cfg.zoom ? gv : zRoot, retrieved);
                List<String> ids = new ArrayList<>();
                List<Mat> embs = new ArrayList<>();
                Integer[] idx = new Integer[em.size()];
                for (int k = 0; k < idx.length; k++) idx[k] = k;
                final Mat w = eo.weights;
                Arrays.sort(idx, (x, y) -> Double.compare(w.v[y], w.v[x]));
                for (int k = 0; k < Math.min(cfg.constituents, idx.length); k++) { ids.add(em.get(idx[k]).id); embs.add(em.get(idx[k]).embedding); }
                embs.add(eo.candidate);                                     // 4e emplacement : la proposition candidate
                ConceptComposer.Composed composed = m.composer.compose(ids, embs);
                Mat eNew = m.reifier.project(composed);
                Mat alpha = eo.gate;
                Mat one = new Mat(1, 1);
                one.v[0] = 1.0;
                Mat zNew = Ops.add(Ops.matmul(alpha, eNew), Ops.matmul(Ops.sub(one, alpha), zRoot));
                gateVal = alpha.v[0];
                List<Mat> ctxs = new ArrayList<>(List.of(zNew, rootNode.embedding));
                List<Double> lv = new ArrayList<>(List.of(1.0, 0.5));
                if (haveMem) { ctxs.add(retrieved); lv.add(1.0); }
                double[] levels = new double[lv.size()];
                for (int k = 0; k < levels.length; k++) levels[k] = lv.get(k);
                zMix = cfg.zoom ? zc.ctxWithFocal(eNew, ids, alpha) : m.modulator.mix(ctxs, levels, gv).vector;
                if (gateVal > cfg.gateThreshold) {
                    try {
                        Concept ctxNode = m.reifier.commit(g, composed, eNew, ConceptType.ABSTRACTION, "CTX_" + (t + 1), OP_CONTEXT, t + 1,
                                EpistemicStatus.HYPOTHESIS, gateVal);
                        List<String> parents = new ArrayList<>();
                        for (String id : ids) if (g.get(id).provenance != null && OP_CONTEXT.equals(g.get(id).provenance.operation())) parents.add(id);
                        created = new CognitiveContext(ctxNode.id, ctxNode.embedding, ids, parents, OP_CONTEXT, EpistemicStatus.HYPOTHESIS, gateVal, t + 1);
                        stack.push(created, t + 1, gateVal);
                        act.set(created.conceptId, gateVal);
                        ep.created.add(created);
                        ep.contextNodes++;
                        if (!parents.isEmpty()) ep.composedFromContext = true;
                    } catch (IllegalStateException ex) {                   // pile pleine, cycle ou graphe saturé : on poursuit sans nouveau nœud
                        created = null;
                    }
                }
            }
            if (ablateCtx) zMix = new Mat(1, d);

            // ---------------------------------------------------------------------------------- compétence
            Mat sl = cfg.jointStop ? null : skillLogits(g, zMix, gv, pooled);        // JS : en mode conjoint la compétence est déduite de B (plus bas) ; skillLogits = crochets de diagnostic inactifs par défaut
            int goldSkill = gold == null ? -1 : m.skills.indexOf(gold.skill);
            int predSkill = cfg.jointStop ? 0 : argmax(sl);                              // JS : valeur provisoire en mode conjoint
            if (train && !cfg.jointStop) losses.add(Ops.crossEntropy(sl, goldSkill));
            int useSkill = tf ? goldSkill : predSkill;
            Mat skillEmb = m.skills.embedding(useSkill).vector();

            StepTrace tr = new StepTrace();
            tr.step = t + 1;
            tr.skillPred = m.skills.skill(predSkill).id();
            tr.skillGold = gold == null ? null : gold.skill;
            tr.skillOk = gold != null && predSkill == goldSkill;
            tr.contextId = created == null ? null : created.conceptId;
            if (sl != null) {   // DIAGNOSTIC : P(CONTINUER) = 1 - P(LOOKUP) (sans objet en mode conjoint : la compétence y est déduite de B)
                double mx = Double.NEGATIVE_INFINITY, zsum = 0;
                for (int q = 0; q < sl.c; q++) mx = Math.max(mx, sl.v[q]);
                for (int q = 0; q < sl.c; q++) zsum += Math.exp(sl.v[q] - mx);
                int li = m.skills.indexOf("LOOKUP");
                tr.pContinue = 1.0 - Math.exp(sl.v[li] - mx) / zsum;
                double others = 0;
                for (int q = 0; q < sl.c; q++) if (q != li) others += Math.exp(sl.v[q] - mx);
                tr.contLogit = Math.log(others) - (sl.v[li] - mx);     // log( P(continuer) / P(terminer) ), sans saturation
            }
            tr.gate = gateVal;
            Mat noSkill = new Mat(1, d);                              // JS : vecteur de compétence nul dans les requêtes de A et de B (mode conjoint)

            // ---------------------------------------------------------------------------- opérande A
            Mat qa = m.qA.forward(Ops.concatCols(List.of(zMix, gv, cfg.jointStop ? noSkill : skillEmb, pooled)));
            ContextualAttention.Result ra = m.ptrA.forward(qa, Kall, pointerFeatures(g, order, null), zMix, gv, maskA, null, cfg.zoom ? withRole(zc.focusBias(GOAL, order, ZoomBinding.FOCUS), roleScores) : null);
            String goldA = gold == null ? null : refId(gold.a, resultIds);
            int predA = argmaxMasked(ra.weights, maskA);
            if (train) losses.add(Ops.nll(ra.weights, indexOf(order, goldA)));
            Concept aNode = tf ? g.get(goldA) : order.get(predA);
            tr.aId = order.get(predA).id;
            tr.aOk = goldA != null && order.get(predA).id.equals(goldA);
            tr.massGoldA = goldA == null ? 0 : ra.weights.v[indexOf(order, goldA)];
            ep.pointerAWeights.add(ra.weights.v.clone());
            ep.stepPtrA.add(ra.weights);
            ep.stepSkillLogits.add(sl);
            List<String> nodeIds = new ArrayList<>();
            for (Concept c : order) nodeIds.add(c.id);
            ep.pointerNodes.add(nodeIds);

            // ---------------------------------------------------------------------------- opérande B
            String tip = tipOf(aNode, g);
            Mat qb = m.qB.forward(Ops.concatCols(List.of(zMix, gv, cfg.jointStop ? noSkill : skillEmb, nodeVec(aNode))));
            ContextualAttention.Result rb = m.ptrB.forward(qb, Kall, pointerFeatures(g, order, tip), zMix, gv, maskB, null, cfg.zoom ? zc.focusBias(aNode.id, order, ZoomBinding.NEXT) : null);
            String goldB = gold == null ? null : (gold.b == GoldStep.NULL_REF ? NULL_ID : refId(gold.b, resultIds));
            int predB = argmaxMasked(rb.weights, maskB);
            if (train) losses.add(Ops.nll(rb.weights, indexOf(order, goldB)));
            Concept bNode = tf ? g.get(goldB) : order.get(predB);
            tr.bId = order.get(predB).id;
            tr.bOk = goldB != null && order.get(predB).id.equals(goldB);
            tr.massGoldB = goldB == null ? 0 : rb.weights.v[indexOf(order, goldB)];
            ep.pointerBWeights.add(rb.weights.v.clone());
            ep.stepPtrB.add(rb.weights);

            // JS : compétence DÉDUITE du choix joint de B et masquée par l'arité (dérivée du registre) : B = N0 (STOP) => un opérande ; sinon deux
            if (cfg.jointStop) {
                boolean stop = bNode.id.equals(NULL_ID);
                boolean[] two = m.skills.requiresSecondOperand();
                Mat mask = new Mat(1, two.length);
                for (int k = 0; k < two.length; k++) mask.v[k] = (two[k] == stop) ? -1e9 : 0.0;            // compétence incohérente avec B : exclue
                Mat vab = Ops.concatCols(List.of(nodeVec(aNode), nodeVec(bNode)));
                Mat raw = Ops.add(m.skillNet.logits(zMix, gv, pooled), Ops.matmul(m.jsSkill.forward(vab), Ops.transpose(m.skills.embeddings())));
                Mat jl = Ops.add(raw, mask);
                predSkill = argmax(jl);
                if (train && mask.v[goldSkill] == 0.0) losses.add(Ops.crossEntropy(jl, goldSkill));        // trace de référence incohérente (jamais attendu) : pas de perte
                useSkill = tf ? goldSkill : predSkill;
                skillEmb = m.skills.embedding(useSkill).vector();
                tr.skillPred = m.skills.skill(predSkill).id();
                tr.skillOk = gold != null && predSkill == goldSkill;
            }
            if (created != null) created.skillsActivated.add(m.skills.skill(useSkill).id());

            // ------------------------------------------------------------------------------- opération
            Mat ol = m.opSel.logits(z("opA", opVecOf(aNode)), z("opB", opVecOf(bNode)), z("opCtx", zMix), z("opSkill", skillEmb), z("opPool", pooled), ablateCtx ? new Mat(1, d) : recalled);
            if (train) {
                losses.add(LossFunctions.weighted(Ops.crossEntropy(ol, gold.op.ordinal()), 0.5));
                // supervision auxiliaire : le contexte actif doit permettre de retrouver l'opération qu'il favorise
                losses.add(LossFunctions.weighted(Ops.crossEntropy(m.ctxOpHead.forward(zMix), gold.op.ordinal()), 0.3));
            }
            Operation predOp = MathematicalOperationSelector.decode(ol);
            Operation op = tf ? gold.op : predOp;
            tr.opPred = predOp.name();
            tr.opGold = gold == null ? null : gold.op.name();
            tr.opOk = gold != null && predOp == gold.op;
            steps++;

            // ------------------------------------------------------------------- exécution et réification
            if (m.skills.skill(useSkill).supports(Operation.NONE) && op == Operation.NONE || useSkill == m.skills.indexOf("LOOKUP")) {
                ep.answerNode = aNode.id;
                ep.answer = values.get(aNode.id);
                ep.finished = true;
                done = true;
                tr.executed = true;
            } else {
                TypedValue va = values.get(aNode.id), vb = bNode.id.equals(NULL_ID) ? null : values.get(bNode.id);
                SkillResult sr = SkillExecutor.run(m.skills.skill(useSkill), op, va, vb);
                if (!sr.success()) {
                    ep.executionError = true;
                    ep.error = sr.error();
                    tr.error = sr.error();
                } else {
                    try {
                        List<String> slots = MathematicalConceptEncoder.resultSlots(sr.value());
                        List<String> compIds = bNode.id.equals(NULL_ID) ? List.of(aNode.id) : List.of(aNode.id, bNode.id);
                        List<Mat> slotEmbs = new ArrayList<>();
                        for (String s : slots) slotEmbs.add(m.encoder.embed(s));
                        ConceptComposer.Composed rc = m.composer.compose(compIds, slotEmbs);
                        Mat emb = m.reifier.project(rc);
                        Concept res = m.reifier.commit(g, rc, emb, ConceptType.PROPOSITION, "RESULTAT_" + (resultIds.size() + 1), OP_RESULT, t + 1,
                                EpistemicStatus.PREDICTION, 1.0);
                        values.put(res.id, sr.value());
                        if (cfg.factored) rho.put(res.id, relVec("RESULTAT"));
                        resultIds.add(res.id);
                        if (cfg.recursive && cfg.resultStructure) {      // V3a : le résultat reprend le rôle relationnel de l'accumulateur (focus) et les successeurs du modificateur consommé
                            if (g.hasRelation(GOAL, aNode.id, RelationType.ABOUT)) g.relate(GOAL, res.id, RelationType.ABOUT);
                            if (!bNode.id.equals(NULL_ID)) for (String x : g.sources(bNode.id, RelationType.AFTER)) if (!x.equals(res.id)) g.relate(x, res.id, RelationType.AFTER);
                        }
                        if (op == Operation.CONV) {                       // le résultat prend la place de l'opérande converti dans la chaîne
                            for (String x : g.targets(aNode.id, RelationType.AFTER)) g.relate(res.id, x, RelationType.AFTER);
                            for (String s : g.sources(aNode.id, RelationType.AFTER)) if (!s.equals(res.id)) g.relate(s, res.id, RelationType.AFTER);
                        }
                        if (diagOnResult != null) diagOnResult.accept(g, res.id);
                        tr.executed = true;
                    } catch (RuntimeException ex) {
                        ep.executionError = true;
                        ep.error = ex.getMessage();
                        tr.error = ex.getMessage();
                    }
                }
            }
            ep.steps.add(tr);
            if (created != null && stack.depth() > 1) stack.pop(t + 1);         // retour au contexte précédent : les pensées restent dans le graphe
            act.decay(0.5);
        }

        // ------------------------------------------------------------------------------------ bilan de l'épisode
        ep.resultNodes = resultIds.size();
        ep.returnedToRoot = stack.depth() == 1;
        for (String id : resultIds) if (!g.contains(id)) ep.resultsPreserved = false;
        if (ep.finished && !ep.executionError) {
            if (sc.answerFact >= 0) ep.correct = ep.answerNode.equals("F" + sc.answerFact);
            else ep.correct = ep.answer != null && ep.answer.equals(sc.answer);
        }
        if (memory != null && ep.finished && !ep.executionError) {
            // politique de consolidation EXPLICITE : on ne conserve que les contextes qui ont activé une compétence de CALCUL
            // (pas ceux du pas final de simple lecture), dans les épisodes menés à terme sans erreur d'exécution
            for (CognitiveContext c : ep.created) {
                boolean computed = false;
                for (String sk : c.skillsActivated) computed |= !sk.equals("LOOKUP");
                if (computed) { memory.add(c); c.consolidated = true; }
            }
        }
        if (train) ep.loss = Ops.scale(LossFunctions.sum(losses), 1.0 / Math.max(1, steps));
        return ep;
    }

    // ================================================================== utilitaires
    private static boolean isResult(Concept c) { return c.provenance != null && OP_RESULT.equals(c.provenance.operation()); }

    private static boolean isContext(Concept c) { return c.id.equals(ROOT) || (c.provenance != null && OP_CONTEXT.equals(c.provenance.operation())); }

    private static String refId(int ref, List<String> resultIds) {
        return GoldStep.isResult(ref) ? resultIds.get(GoldStep.resultIndex(ref)) : "F" + ref;
    }

    private Mat embeddings(List<Concept> nodes) {
        List<Mat> rows = new ArrayList<>();
        for (Concept c : nodes) rows.add(nodeVec(c));
        return Ops.concatRows(rows);
    }

    /** RB : dernière liaison calculée (diagnostic/tests ; jamais lue par le réseau) et identifiants des candidats correspondants. */
    public RoleBinder.Binding lastBinding;
    public List<String> lastBindingIds = new ArrayList<>();
    private Mat lastRoleScoresAll;

    private static Mat withRole(Mat bias, Mat role) { return role == null ? bias : Ops.add(bias, role); }

    /** Fait « descripteur » d'un candidat : le fait lui-même, ou (résultat réifié, canal structure) le fait de l'accumulateur remplacé ; null sinon. */
    private CestFact descriptorFact(CestScenario sc, ConceptGraph g, Concept c) {
        if (c.id.startsWith("F")) return sc.facts.get(Integer.parseInt(c.id.substring(1)));
        if (m.cfg.activeSet && m.cfg.resultStructure) {
            Concept src = c;
            while (src != null && isResult(src) && src.provenance != null && !src.provenance.sources().isEmpty()) src = g.get(src.provenance.sources().get(0));
            if (src != null && src.id.startsWith("F")) return sc.facts.get(Integer.parseInt(src.id.substring(1)));
        }
        return null;
    }

    /**
     * RB : liaison rôle / entité sur les candidats opérandes. La voie STRUCTURE reçoit le mot de relation (embedding brut, ou vecteur de zoom si roleRawTokens est faux)
     * et 4 indicateurs observables ; la voie CONTENU reçoit le sujet (vecteur de zoom). Aucune affectation de rôle n'est lue nulle part.
     * Remplit {@link #lastRoleScoresAll} ([1 x nk], zéros hors candidats) ; renvoie null s'il n'y a aucun candidat.
     */
    private RoleBinder.Binding roleBind(CestScenario sc, ConceptGraph g, List<Concept> order, boolean[] maskA) {
        List<Integer> pos = new ArrayList<>();
        for (int j = 0; j < order.size(); j++) if (maskA[j]) pos.add(j);
        lastBindingIds = new ArrayList<>();
        if (pos.isEmpty()) { lastRoleScoresAll = null; return null; }
        double[][][] pf = pointerFeatures(g, order, null);
        int k = pos.size();
        Mat flags = new Mat(k, RoleBinder.NFLAGS);
        List<Mat> preds = new ArrayList<>(), subjs = new ArrayList<>();
        boolean raw = m.cfg.roleRawTokens;
        for (int r = 0; r < k; r++) {
            int j = pos.get(r);
            Concept c = order.get(j);
            lastBindingIds.add(c.id);
            flags.v[r * 4] = pf[0][0][j]; flags.v[r * 4 + 1] = pf[1][0][j]; flags.v[r * 4 + 2] = pf[2][0][j]; flags.v[r * 4 + 3] = pf[5][0][j];
            CestFact f = descriptorFact(sc, g, c);
            if (f == null) { preds.add(m.encoder.embed("RESULTAT")); subjs.add(m.encoder.embed(CestVocabulary.NULL)); }
            else { preds.add(raw ? m.encoder.embed(f.predicate) : zc.tokenVec(f.predicate)); subjs.add(zc.tokenVec(f.subject)); }
        }
        Mat goalTok = raw ? m.encoder.embed(sc.goalConcept) : zc.tokenVec(sc.goalConcept);
        RoleBinder.Binding rb = m.roleBinder.bind(Ops.concatRows(preds), flags, Ops.concatRows(subjs), goalTok, zc.tokenVec(sc.goalSubject));
        Mat sel = new Mat(k, order.size());
        for (int r = 0; r < k; r++) sel.v[r * order.size() + pos.get(r)] = 1.0;
        lastRoleScoresAll = Ops.matmul(rb.scores, sel);
        return rb;
    }

    /** GA : dernier « pooled » du premier cycle de l'épisode courant (diagnostic/tests ; jamais lu par le réseau). */
    public Mat firstPooled;

    /** GA : lecture [1 x d] par attention depuis l'objectif sur les concepts candidats (faits et résultats actifs + nœud « rien »). Aucun compte global, aucune règle de graphe. */
    private Mat goalPooled(List<Concept> order, Mat gv) {
        List<Concept> cands = new ArrayList<>();
        for (Concept c : order) if (c.id.startsWith("F") || isResult(c) || c.id.equals(NULL_ID)) cands.add(c);
        return zc.goalRead(cands, embeddings(cands), gv);
    }

    /** Résumé des concepts actifs : attention guidée par les relations OBSERVABLES du graphe (consommé, dérivé, suit un nœud...). */
    /** Nombre de nœuds non consommés ayant une arête AFTER sortante dont la chaîne de séquence atteint un nœud non consommé lié à l'objectif (ABOUT). */
    private double reachablePending(ConceptGraph g, List<Concept> ops) {
        int n = 0;
        for (Concept c : ops) {
            if (consumed(g, c.id) || afterTargets(g, c).isEmpty()) continue;
            Deque<String> q = new ArrayDeque<>(afterTargets(g, c));
            Set<String> seen = new HashSet<>(q);
            seen.add(c.id);
            boolean reach = false;
            while (!q.isEmpty() && !reach) {
                String y = q.poll();
                if (!consumed(g, y) && g.hasRelation(GOAL, y, RelationType.ABOUT)) reach = true;
                else for (String z : g.targets(y, RelationType.AFTER)) if (seen.add(z)) q.add(z);
            }
            if (reach) n++;
        }
        return n;
    }

    private Mat pool(ConceptGraph g, List<Concept> order, Mat goalVec) {
        List<Concept> ops = new ArrayList<>();
        for (Concept c : order) if (c.id.startsWith("F") || isResult(c)) ops.add(c);
        Mat q = m.poolQuery.forward(goalVec);
        Mat content = m.pooler.forward(q, embeddings(ops), pointerFeatures(g, ops, null), null, null, null).out;
        // comptages STRUCTURELS observables : modificateurs en attente (suivent un nœud, non consommés), résultats non consommés, résultats produits
        double pending = 0, openResults = 0, results = 0;
        for (Concept c : ops) {
            boolean cons = consumed(g, c.id);
            if (!afterTargets(g, c).isEmpty() && !cons) pending++;
            if (isResult(c)) { results++; if (!cons) openResults++; }
        }
        if (m.cfg.reachCount) pending = reachablePending(g, ops);        // PLAFOND de diagnostic : modificateurs en attente ATTEIGNABLES depuis l'accumulateur par AFTER
        if (m.cfg.recursive) { openResults = 0; results = 0; }   // V3a : l'état de progression ne dépend pas de l'historique des résultats
        Mat summary = Mat.row(pending / 3.0, openResults / 3.0, results / 4.0);
        if (m.cfg.jointStop) { lastContent = content; return content; }   // JS : aucun résumé GLOBAL (comptes pending/openResults/results) en mode conjoint
        Mat proj = m.summaryProj.forward(summary);
        lastContent = content; lastSummary = proj;                        // crochets de diagnostic (inactifs par défaut)
        return Ops.add(content, proj);
    }

    private static int indexOf(List<Concept> order, String id) {
        for (int i = 0; i < order.size(); i++) if (order.get(i).id.equals(id)) return i;
        throw new IllegalStateException("nœud introuvable : " + id);
    }

    private static int argmax(Mat row) {
        int b = 0;
        for (int j = 1; j < row.c; j++) if (row.v[j] > row.v[b]) b = j;
        return b;
    }

    private static int argmaxMasked(Mat row, boolean[] mask) {
        int b = -1;
        for (int j = 0; j < row.c; j++) if (mask[j] && (b < 0 || row.v[j] > row.v[b])) b = j;
        return b;
    }

    private static boolean consumed(ConceptGraph g, String id) {
        for (String s : g.sources(id, RelationType.DERIVED_FROM)) {
            Concept c = g.get(s);
            if (isResult(c)) return true;
        }
        return false;
    }

    /** Dernier opérande « modificateur » consommé par la dérivation qui a produit ce nœud (le nœud lui-même s'il est un fait de base). */
    private String tipOf(Concept a, ConceptGraph g) {
        if (m.cfg.recursive) return a.id;                       // V3a : les successeurs sont rattachés à l'accumulateur lui-même
        if (isResult(a) && a.provenance.sources().size() >= 2) return a.provenance.sources().get(1);
        return a.id;
    }

    /** Caractéristiques OBSERVABLES du graphe pour les pointeurs : FOCUS, DERIVED, CONSUMED, NULL, NEXT(tip). */
    private double[][][] pointerFeatures(ConceptGraph g, List<Concept> order, String tip) {
        int nk = order.size();
        double[][][] rel = new double[CestModel.NREL_PTR][1][nk];
        for (int j = 0; j < nk; j++) {
            Concept c = order.get(j);
            rel[0][0][j] = (g.hasRelation(GOAL, c.id, RelationType.ABOUT) && !structHidden(c)) ? 1 : 0;
            rel[1][0][j] = (!m.cfg.activeSet && isResult(c)) ? 1 : 0;     // V4 : un résultat est un fait ordinaire pour les décisions
            rel[2][0][j] = consumed(g, c.id) ? 1 : 0;
            rel[3][0][j] = c.id.equals(NULL_ID) ? 1 : 0;
            if (tip != null) rel[4][0][j] = (g.hasRelation(c.id, tip, RelationType.AFTER) && !structHidden(g.get(tip))) ? 1 : 0;
            rel[5][0][j] = afterTargets(g, c).isEmpty() ? 0 : 1;
        }
        return rel;
    }

    private double[][][] emergenceFeatures(ConceptGraph g, List<Concept> nodes) {
        int n = nodes.size();
        double[][][] rel = new double[ContextEmergenceNetwork.NREL][1][n];
        for (int j = 0; j < n; j++) {
            Concept c = nodes.get(j);
            rel[0][0][j] = g.hasRelation(GOAL, c.id, RelationType.ABOUT) ? 1 : 0;
            rel[1][0][j] = isResult(c) ? 1 : 0;
            rel[2][0][j] = consumed(g, c.id) ? 1 : 0;
            rel[3][0][j] = isContext(c) ? 1 : 0;
        }
        return rel;
    }

    /** Perte d'ancrage seule (composition des faits et de l'objectif) : expose le modèle à des concepts sans supervision de raisonnement. */
    public Mat groundingLoss(CestScenario sc) {
        List<Mat> l = new ArrayList<>();
        for (CestFact f : sc.facts) l.add(LossFunctions.composition(m.composer, m.encoder, m.composer.composeNames(f.slots()), f.slots()));
        List<String> gs = List.of(sc.goalConcept, sc.goalSubject);
        l.add(LossFunctions.composition(m.composer, m.encoder, m.composer.composeNames(gs), gs));
        return LossFunctions.sum(l);
    }
}
