package fr.rcrn.neural;

import fr.rcrn.concept.Concept;
import fr.rcrn.context.CognitiveContext;
import fr.rcrn.focus.*;
import fr.rcrn.graph.*;
import fr.rcrn.neural.ad.*;
import fr.rcrn.world.cest.*;

import java.util.*;

/**
 * LIAISON entre le monde CEST et le moteur de zoom générique : construit, à chaque cycle, un FocusGraph à partir des faits, de l'objectif,
 * des résultats, des contextes et de l'ontologie, puis lit les vecteurs de décision (clés des pointeurs, vecteurs d'opération, contexte)
 * par attention focalisée. C'est cette classe, et elle seule, qui connaît la structure des faits CEST (emplacements sujet/prédicat/unité) ;
 * le moteur ({@code fr.rcrn.focus}) n'en connaît rien.
 *
 * Aucun nom de concept n'est lu par le moteur ; les faits ne portent pas de contenu propre (vecteur partagé) : leur sens vient de leurs
 * relations vers des jetons et, en remontant l'ontologie, vers des abstractions. Pendant l'entraînement, chaque jeton feuille est
 * « anonymisé » avec la probabilité nameDropout (par épisode) : son embedding est remplacé par un vecteur aléatoire, pour que la décision
 * s'appuie sur la STRUCTURE plutôt que sur l'identité du jeton.
 */
public final class ZoomBinding {
    public static final int KEY = 0, OP = 1, CTX = 2, FOCUS = 3, NEXT = 4;
    private final CestModel m;
    private final Random rnd;
    private CestOntology ontology;
    /** Jetons « peu familiers » : traités au TEST comme des jetons anonymisés (même traitement que la suppression d'identité à l'entraînement). */
    public Set<String> unfamiliar = Set.of();
    private boolean train;
    private final Map<String, Mat> dropVec = new HashMap<>();

    public ZoomBinding(CestModel m, CestOntology ontology, long seed) {
        this.m = m;
        this.ontology = ontology;
        this.rnd = new Random(seed * 104729L + 5);
    }

    public void setOntology(CestOntology o) { this.ontology = o; }

    /** Interventions sur la PENSÉE RÉIFIÉE (nœuds résultat) à partir de l'étape fromStep : vecteur, structure, ou les deux. */
    public enum Mode { NONE, VEC_ZERO, VEC_RANDOM, STRUCT_REMOVE, STRUCT_SWAP, BOTH }

    public static final class Intervention {
        public final Mode mode;
        public final int fromStep;
        public Intervention(Mode mode, int fromStep) { this.mode = mode; this.fromStep = fromStep; }
        public boolean vector() { return mode == Mode.VEC_ZERO || mode == Mode.VEC_RANDOM || mode == Mode.BOTH; }
        public boolean structure() { return mode == Mode.STRUCT_REMOVE || mode == Mode.STRUCT_SWAP || mode == Mode.BOTH; }
    }

    public Intervention intervention;
    /** Faux : les focales mémorisées sont présentes dans le graphe mais SANS relation avec le reste (condition « relations modifiées »). */
    public boolean memoryLinks = true;
    private int curStep;

    public void beginEpisode(boolean train) { this.train = train; dropVec.clear(); }

    /** Un nœud est un résultat s'il a été produit par une compétence (provenance), PAS d'après son identifiant. */
    static boolean isResultNode(Concept c) { return c.provenance != null && "SKILL_RESULT".equals(c.provenance.operation()); }

    private Mat control(int purpose) { return Ops.gatherRows(m.purposes, new int[] { purpose }); }

    private Mat random() {
        Mat r = new Mat(1, m.cfg.d);
        for (int i = 0; i < r.v.length; i++) r.v[i] = rnd.nextGaussian() * 0.3;
        return r;
    }

    /** Un cycle de raisonnement : graphe de focalisation et lectures. */
    public final class Cycle {
        public final FocusGraph fg;
        final Map<String, Integer> idx = new HashMap<>();          // identifiant du ConceptGraph -> nœud du FocusGraph
        final Map<String, Integer> tok = new HashMap<>();          // jeton -> nœud
        final Set<String> isaDone = new HashSet<>();
        final int goalIdx;
        final Map<String, Mat> keyVec = new HashMap<>(), opVec = new HashMap<>();
        Mat baseRho, baseCtx;
        ZoomEngine.Setting ctxSetting;
        final Set<Integer> resultNodes = new HashSet<>();

        Cycle(CestScenario sc, ConceptGraph g, List<Concept> order, List<CognitiveContext> memory) {
            fg = new FocusGraph(CestModel.focusSchema(), m.cfg.d);
            Mat factV = Ops.gatherRows(m.episodeNodes, new int[] { 0 }), goalV = Ops.gatherRows(m.episodeNodes, new int[] { 1 });
            Mat nullV = Ops.gatherRows(m.episodeNodes, new int[] { 2 }), resV = Ops.gatherRows(m.episodeNodes, new int[] { 3 });
            int domainTok = token(sc.domain);
            int gi = -1;
            for (Concept c : order) {
                String id = c.id;
                if (id.equals("R0")) { idx.put(id, domainTok); continue; }
                if (id.startsWith("F")) {
                    int i = Integer.parseInt(id.substring(1));
                    CestFact f = sc.facts.get(i);
                    int n = fg.addNode(factV, id);
                    idx.put(id, n);
                    fg.addEdge(n, token(f.subject), CestModel.R_SLOT_SUBJ, 1);
                    fg.addEdge(n, token(f.predicate), CestModel.R_SLOT_PRED, 1);
                    fg.addEdge(n, token(f.unitConcept), CestModel.R_SLOT_UNIT, 1);
                } else if (id.equals("G")) {
                    gi = fg.addNode(goalV, id);
                    idx.put(id, gi);
                    fg.addEdge(gi, token(sc.goalConcept), CestModel.R_SLOT_GOAL, 1);
                    fg.addEdge(gi, token(sc.goalSubject), CestModel.R_SLOT_SUBJ, 1);
                } else if (id.equals("N0")) idx.put(id, fg.addNode(nullV, id));
                else if (isResultNode(c)) {
                    boolean iv = intervention != null && intervention.mode != Mode.NONE && curStep >= intervention.fromStep;
                    Mat nodeV = m.cfg.activeSet ? factV : resV;                       // V4 : même vecteur que les faits
                    if (m.cfg.resultVector) {                                           // canal VECTEUR : l'embedding composé du résultat entre dans sa représentation de décision
                        Mat kappa = c.embedding;
                        if (iv && intervention.vector()) {
                            if (intervention.mode == Mode.VEC_ZERO) kappa = new Mat(1, m.cfg.d);
                            else { kappa = new Mat(1, m.cfg.d); Random rr = new Random(31L * id.hashCode() + 17); for (int q = 0; q < kappa.v.length; q++) kappa.v[q] = rr.nextGaussian(); }
                        }
                        nodeV = Ops.add(nodeV, Ops.mul(m.resultGate, m.resultProj.forward(kappa)));
                    }
                    int n = fg.addNode(nodeV, id);
                    idx.put(id, n);
                    resultNodes.add(n);
                    if (m.cfg.activeSet && m.cfg.resultStructure && !(iv && intervention.structure() && intervention.mode != Mode.STRUCT_SWAP && intervention.mode != Mode.BOTH)) {   // canal STRUCTURE : jetons de l'accumulateur remplacé
                        Concept src = c;
                        while (src != null && isResultNode(src) && src.provenance != null && !src.provenance.sources().isEmpty()) src = g.get(src.provenance.sources().get(0));
                        if (src != null && src.id.startsWith("F")) {
                            int fi = Integer.parseInt(src.id.substring(1));
                            if (iv && (intervention.mode == Mode.STRUCT_SWAP || intervention.mode == Mode.BOTH)) fi = (fi + 1) % sc.facts.size();   // jetons d'un AUTRE fait
                            CestFact f = sc.facts.get(fi);
                            fg.addEdge(n, token(f.subject), CestModel.R_SLOT_SUBJ, 1);
                            fg.addEdge(n, token(f.predicate), CestModel.R_SLOT_PRED, 1);
                            fg.addEdge(n, token(f.unitConcept), CestModel.R_SLOT_UNIT, 1);
                        }
                    }
                }
                else idx.put(id, fg.addNode(c.embedding, id));                       // contextes émergents : leur embedding réifié
            }
            goalIdx = gi;
            for (ConceptRelation r : g.relations()) {
                Integer a = idx.get(r.source()), b = idx.get(r.target());
                if (a == null || b == null || a.equals(b)) continue;
                boolean touchesResult = resultNodes.contains(a) || resultNodes.contains(b);
                boolean hide = touchesResult && intervention != null && intervention.structure() && curStep >= intervention.fromStep;
                switch (r.type()) {
                    case ABOUT -> { if (!hide) fg.addEdge(a, b, CestModel.R_ABOUT, 1); }
                    case AFTER -> { if (!hide) fg.addEdge(a, b, CestModel.R_AFTER, 1); }
                    case CAUSES -> fg.addEdge(a, b, CestModel.R_SIM, 1);         // relation transversale (bruit relationnel)
                    case DERIVED_FROM -> fg.addEdge(a, b, CestModel.R_DERIVED, 1);
                    default -> { }
                }
            }
            if (memory != null) for (CognitiveContext mc : memory) {                 // focales mémorisées : nœuds ordinaires associés à l'objectif courant
                int n = fg.addNode(mc.embedding, "mémoire");
                if (memoryLinks) fg.addEdge(n, goalIdx, CestModel.R_SIM, 1);
            }
            compute(order);
        }

        /** Nœud d'un jeton + sa chaîne d'abstractions (ontologie) ; anonymisation éventuelle (entraînement). */
        private int token(String name) {
            Integer have = tok.get(name);
            if (have != null) return have;
            Mat e;
            if (train && !name.startsWith("ABS_")) m.reasoningTokens.add(name);
            boolean unfamiliarNow = !train && !name.startsWith("ABS_") && (unfamiliar.contains(name) || (m.cfg.unfamiliarAnon && !m.reasoningTokens.contains(name)));
            if (name.startsWith("ABS_")) e = m.absEmb.lookup(CestOntology.abstractionNames().indexOf(name));
            else if (m.cfg.dropoutExemptGoalPred && train && (name.startsWith("GOAL_") || name.equals("HAS_ID") || name.equals("ARRIVES_AT"))) e = m.encoder.embed(name);   // DX : jamais anonymisés
            else if ((train && m.cfg.nameDropout > 0) || unfamiliarNow) {
                Mat dv = dropVec.get(name);
                if (dv == null) { dv = (!train || rnd.nextDouble() < m.cfg.nameDropout) ? random() : null; dropVec.put(name, dv == null ? new Mat(0, 0) : dv); }
                e = (dv != null && dv.r != 0) ? dv : m.encoder.embed(name);
            } else e = m.encoder.embed(name);
            int n = fg.addNode(e, name);
            tok.put(name, n);
            for (String p : ontology.parents().getOrDefault(name, List.of())) {
                int pn = token(p);
                if (isaDone.add(n + ">" + pn)) fg.addEdge(n, pn, CestModel.R_IS_A, 1);
            }
            return n;
        }

        private Mat oneHots(List<Integer> nodes) {
            Mat f = new Mat(nodes.size(), fg.size());
            for (int r = 0; r < nodes.size(); r++) f.v[r * fg.size() + nodes.get(r)] = 1.0;
            return f;
        }

        private void compute(List<Concept> order) {
            List<Concept> ops = new ArrayList<>();
            for (Concept c : order) if (c.id.startsWith("F") || isResultNode(c)) ops.add(c);
            Mat K = fg.embeddings();
            if (!ops.isEmpty()) {
                List<Integer> nodes = new ArrayList<>();
                for (Concept c : ops) nodes.add(idx.get(c.id));
                Mat F0 = oneHots(nodes);
                for (int purpose : new int[] { KEY, OP }) {
                    Mat ctl = control(purpose);
                    Mat rho = m.zoom.proximity(fg, F0, m.zoom.setting(ctl));
                    Mat out = (purpose == KEY ? m.keyAtt : m.opAtt).forward(Ops.repeatRows(ctl, ops.size()), K, rho, null).out;
                    for (int r = 0; r < ops.size(); r++) (purpose == KEY ? keyVec : opVec).put(ops.get(r).id, Ops.sliceRows(out, r, r + 1));
                }
            }
            Mat ctl = control(CTX);
            ctxSetting = m.zoom.setting(ctl);
            baseRho = m.zoom.proximity(fg, fg.oneHot(goalIdx), ctxSetting);
            baseCtx = m.ctxAtt.forward(ctl, K, baseRho, null).out;
        }

        /** Vecteur [1 x d] du jeton dans le graphe de zoom (anonymisé en entraînement selon nameDropout). Le jeton doit avoir été rencontré dans l'épisode. */
        public Mat tokenVec(String name) {
            Integer n = tok.get(name);
            if (n == null) throw new IllegalStateException("jeton absent du graphe de zoom : " + name);
            return Ops.sliceRows(fg.embeddings(), n, n + 1);
        }

        public Mat keyVec(String id) { return keyVec.get(id); }
        public Mat opVec(String id) { return opVec.get(id); }
        /** Contexte actif = lecture focalisée depuis l'objectif (inclut les focales mémorisées présentes dans le graphe). */
        public Mat ctx() { return baseCtx; }

        /** Contexte avec une focale émergente (hypothèse pondérée par la porte alpha) : ajoute le nœud réifié, relié à ses constituants. */
        public Mat ctxWithFocal(Mat embedding, List<String> constituentIds, Mat alpha) {
            List<Integer> cs = new ArrayList<>();
            for (String id : constituentIds) if (idx.containsKey(id)) cs.add(idx.get(id));
            int n = fg.addAbstraction(embedding, cs.stream().mapToInt(Integer::intValue).toArray(), CestModel.R_IS_A, "focale");
            Mat rhoNew = m.zoom.proximity(fg, fg.oneHot(n), ctxSetting);
            Mat rho0 = m.zoom.proximity(fg, fg.oneHot(goalIdx), ctxSetting);                  // le graphe a un nœud de plus : recalculer
            Mat one = new Mat(1, 1);
            one.v[0] = 1.0;
            Mat rho = Ops.add(ZoomEngine.scaleBy(alpha, rhoNew), ZoomEngine.scaleBy(Ops.sub(one, alpha), rho0));
            return m.ctxAtt.forward(control(CTX), fg.embeddings(), rho, null).out;
        }

        /**
         * GA : lecture par attention focalisée DEPUIS L'OBJECTIF. Focale initiale = nœud objectif ; réglage du zoom appris à partir du vecteur de tâche ;
         * requête = tâche + contexte de l'objectif ; clés = vecteurs de décision des candidats (+ nœud « rien ») ; a priori log(rho + eps) restreint aux candidats.
         * @param cands candidats (faits/résultats actifs et nœud « rien ») ; @param keys leurs vecteurs de décision [k x d] ; @param goalCtx contexte de l'objectif [1 x d]
         * @return [1 x d]
         */
        public Mat goalRead(List<Concept> cands, Mat keys, Mat goalCtx) {
            Mat rho = m.zoom.proximity(fg, fg.oneHot(goalIdx), m.zoom.setting(m.relTask));
            Mat sel = new Mat(fg.size(), cands.size());
            for (int j = 0; j < cands.size(); j++) sel.v[idx.get(cands.get(j).id) * cands.size() + j] = 1.0;
            return m.relAtt.forward(Ops.add(m.relTask, goalCtx), keys, Ops.matmul(rho, sel), null).out;
        }

        /** Biais de focale [1 x nk] sur les nœuds de {@code order} : log(proximité depuis la focale + eps). */
        public Mat focusBias(String focalId, List<Concept> order, int purpose) {
            Mat rho = m.zoom.proximity(fg, fg.oneHot(idx.get(focalId)), m.zoom.setting(control(purpose)));
            Mat sel = new Mat(fg.size(), order.size());
            for (int j = 0; j < order.size(); j++) sel.v[idx.get(order.get(j).id) * order.size() + j] = 1.0;
            return Ops.logEps(Ops.matmul(rho, sel), 1e-3);
        }
    }

    public Cycle build(CestScenario sc, ConceptGraph g, List<Concept> order, List<CognitiveContext> memory) { return build(sc, g, order, memory, 0); }

    public Cycle build(CestScenario sc, ConceptGraph g, List<Concept> order, List<CognitiveContext> memory, int step) {
        this.curStep = step;
        return new Cycle(sc, g, order, memory);
    }
}
