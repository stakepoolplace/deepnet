package fr.rcrn.cogloop.state;

import fr.rcrn.concept.*;
import fr.rcrn.graph.*;
import fr.rcrn.neural.ad.Mat;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.*;

/**
 * État cognitif : mémoire de travail STRUCTURÉE, distincte du texte. Il compose un {@link ConceptGraph} RCRN
 * (non modifié) et y ajoute des invariants :
 * <ul>
 *   <li>un FACT n'existe que s'il a une source de nature OBSERVATION (une verbalisation ne produit que des HYPOTHESIS) ;</li>
 *   <li>chaque proposition garde sa provenance (arêtes DERIVED_FROM vers ses composants et ses sources) ;</li>
 *   <li>l'objectif actif est le sommet d'une pile (interruption = empilement, reprise = dépilement) ;</li>
 *   <li>des limites de ressources explicites (nœuds, faits, hypothèses, pensées) lèvent {@link IllegalStateException}.</li>
 * </ul>
 * Aucune stratégie n'est codée ici : la classe enregistre, vérifie l'intégrité et répond ; elle ne décide pas quoi dire.
 */
public final class CognitiveState {
    public record Limits(int maxNodes, int maxFacts, int maxHypotheses, int maxThoughts) {
        public static Limits defaults() { return new Limits(20_000, 4_096, 1_024, 20_000); }
    }

    public enum LookupKind { ABSENT, VALUE, CONFLICT }

    public record Candidate(String object, String conceptId, List<String> sources) { }

    public record Lookup(LookupKind kind, List<Candidate> candidates) { }

    public record ObserveResult(String conceptId, boolean created, List<Contradiction> newContradictions) { }

    private static final String SRC = "src:";

    private final ConceptGraph graph;
    private final Set<String> functional;
    private final Limits limits;
    private final VectorLayer vectors;
    private int step = 0, nFacts = 0, nHyp = 0, thoughtCounter = 0;
    private final Map<String, SourceKind> sourceKinds = new LinkedHashMap<>();
    private final Map<String, List<String>> factsByKey = new LinkedHashMap<>();
    private final Map<String, String> hypByProposition = new LinkedHashMap<>();
    private final Map<String, VerificationState> hypVerification = new HashMap<>();
    private final List<Thought> thoughts = new ArrayList<>();
    private final List<String> goalStack = new ArrayList<>();      // sommet = dernier
    private final Map<String, GoalSpec> goals = new HashMap<>();
    private final Map<String, String> activeConstraints = new LinkedHashMap<>();  // id de contrainte -> concept
    private final Map<String, ConstraintSpec> constraintSpecs = new HashMap<>();
    private int ignoredTextOnly = 0;

    public CognitiveState(Set<String> functionalPredicates, Limits limits, VectorLayer vectors) {
        this.functional = Set.copyOf(functionalPredicates);
        this.limits = limits;
        this.graph = new ConceptGraph(limits.maxNodes());
        this.vectors = vectors;
    }

    public CognitiveState(Set<String> functionalPredicates) { this(functionalPredicates, Limits.defaults(), null); }

    // ------------------------------------------------------------------ noeuds communs
    private String ensureEntity(String name) {
        if (!graph.contains(name)) {
            Concept e = new Concept(name, name, ConceptType.ENTITY, EpistemicStatus.FACT, vectors == null ? null : vectors.entity(name));
            graph.add(e);
        }
        return name;
    }

    private String ensureSource(SourceRef s) {
        SourceKind prev = sourceKinds.get(s.id());
        if (prev != null && prev != s.kind()) throw new IllegalArgumentException("source " + s.id() + " déjà déclarée comme " + prev);
        String id = SRC + s.id();
        if (prev == null) {
            Concept c = new Concept(id, s.id(), ConceptType.ENTITY, EpistemicStatus.FACT, null);
            graph.add(c);
            sourceKinds.put(s.id(), s.kind());
        }
        return id;
    }

    private Concept newProposition(Proposition p, ConceptType type, EpistemicStatus status, double conf, String op, List<String> srcNodes) {
        String es = ensureEntity(p.subject()), ep = ensureEntity(p.predicate()), eo = ensureEntity(p.object());
        Concept c = new Concept(graph.freshId(), p.name(), type, status, vectors == null ? null : vectors.proposition(p));
        c.subject = p.subject();
        c.predicate = p.predicate();
        c.object = p.object();
        c.confidence = conf;
        c.components.addAll(List.of(es, ep, eo));
        c.provenance = new Provenance(op, new ArrayList<>(srcNodes), step);
        c.depth = 1;
        graph.add(c);
        for (String comp : c.components) graph.relate(c.id, comp, RelationType.DERIVED_FROM);
        for (String s : srcNodes) graph.relate(c.id, s, RelationType.DERIVED_FROM);
        return c;
    }

    private Thought log(ThoughtKind kind, Proposition p, List<String> sourceIds, String result, VerificationState v, String conceptId) {
        if (thoughts.size() >= limits.maxThoughts()) throw new IllegalStateException("limite de pensées atteinte (" + limits.maxThoughts() + ")");
        Thought t = new Thought("T" + (thoughtCounter++), kind, p, sourceIds, result, v, step, conceptId);
        thoughts.add(t);
        return t;
    }

    // ------------------------------------------------------------------ observations (faits)
    /** Intègre une observation. Un fait sans fait structuré (texte seul) est compté et ignoré. */
    public ObserveResult observe(Observation o) {
        step++;
        if (o.fact() == null) { ignoredTextOnly++; return new ObserveResult(null, false, List.of()); }
        Proposition p = o.fact();
        String src = ensureSource(new SourceRef(o.sourceId(), SourceKind.OBSERVATION));
        List<String> ids = factsByKey.computeIfAbsent(p.key(), k -> new ArrayList<>());
        for (String id : ids) {
            Concept c = graph.get(id);
            if (c.isActive() && c.status == EpistemicStatus.FACT && Objects.equals(c.object, p.object())) {
                if (!c.provenance.sources().contains(src)) {          // corroboration par une autre source
                    graph.relate(id, src, RelationType.DERIVED_FROM);
                    List<String> s = new ArrayList<>(c.provenance.sources());
                    s.add(src);
                    c.provenance = new Provenance(c.provenance.operation(), s, c.provenance.step());
                }
                return new ObserveResult(id, false, List.of());
            }
        }
        if (nFacts >= limits.maxFacts()) throw new IllegalStateException("limite de faits atteinte (" + limits.maxFacts() + ")");
        Concept c = newProposition(p, ConceptType.PROPOSITION, EpistemicStatus.FACT, 1.0, "observation", List.of(src));
        nFacts++;
        List<Contradiction> contr = new ArrayList<>();
        if (functional.contains(p.predicate()))
            for (String other : ids) {
                Concept oc = graph.get(other);
                if (oc.isActive() && oc.status == EpistemicStatus.FACT)
                    contr.add(new Contradiction(other, c.id, p.subject() + " " + p.predicate() + " : " + oc.object + " ≠ " + p.object()));
            }
        ids.add(c.id);
        log(ThoughtKind.OBSERVATION, p, List.of(o.sourceId()), null, VerificationState.GROUNDED, c.id);
        return new ObserveResult(c.id, true, contr);
    }

    /** Valeur(s) observée(s) pour (sujet, prédicat). CONFLICT = plusieurs valeurs actives pour un prédicat fonctionnel. */
    public Lookup lookup(String subject, String predicate) {
        List<Candidate> out = new ArrayList<>();
        for (String id : factsByKey.getOrDefault(subject + "|" + predicate, List.of())) {
            Concept c = graph.get(id);
            if (!c.isActive() || c.status != EpistemicStatus.FACT) continue;
            List<String> srcs = new ArrayList<>();
            for (String s : c.provenance.sources()) srcs.add(s.substring(SRC.length()));
            out.add(new Candidate(c.object, id, srcs));
        }
        if (out.isEmpty()) return new Lookup(LookupKind.ABSENT, out);
        if (out.size() > 1 && functional.contains(predicate)) return new Lookup(LookupKind.CONFLICT, out);
        return new Lookup(LookupKind.VALUE, out);
    }

    /** vrai ssi la proposition est portée par un FACT actif (donc fondé sur une observation). */
    public boolean isEstablishedFact(Proposition p) {
        for (Candidate c : lookup(p.subject(), p.predicate()).candidates()) if (c.object().equals(p.object())) return true;
        return false;
    }

    public boolean isFunctional(String predicate) { return functional.contains(predicate); }

    /** Contradictions actuelles (même sujet+prédicat fonctionnel, objets différents) — calculées par le ConceptGraph. */
    public List<Contradiction> contradictions() { return graph.detectContradictions(functional); }

    /** Résout un conflit : conserve `keepConceptId`, invalide les autres valeurs de la clé et leurs dépendants. */
    public List<String> resolve(String keepConceptId) {
        Concept keep = graph.get(keepConceptId);
        if (keep.status != EpistemicStatus.FACT) throw new IllegalArgumentException("seul un fait peut être conservé");
        List<String> invalid = new ArrayList<>();
        for (String id : factsByKey.getOrDefault(keep.subject + "|" + keep.predicate, List.of()))
            if (!id.equals(keepConceptId) && graph.get(id).isActive()) invalid.addAll(graph.revise(id));
        return invalid;
    }

    // ------------------------------------------------------------------ hypothèses, verbalisation
    /**
     * Enregistre une proposition NON observée comme HYPOTHÈSE. Une source de nature OBSERVATION est refusée
     * (utiliser {@link #observe}) : c'est l'invariant de non-promotion.
     */
    public Thought propose(Proposition p, SourceRef source, double confidence) {
        if (source.kind() == SourceKind.OBSERVATION) throw new IllegalArgumentException("une observation passe par observe(), pas par propose()");
        step++;
        String src = ensureSource(source);
        String existing = hypByProposition.get(p.name());
        Concept c;
        if (existing != null && graph.get(existing).isActive()) {
            c = graph.get(existing);
            if (!c.provenance.sources().contains(src)) {
                graph.relate(c.id, src, RelationType.DERIVED_FROM);
                List<String> s = new ArrayList<>(c.provenance.sources());
                s.add(src);
                c.provenance = new Provenance(c.provenance.operation(), s, c.provenance.step());
            }
        } else {
            if (nHyp >= limits.maxHypotheses()) throw new IllegalStateException("limite d'hypothèses atteinte (" + limits.maxHypotheses() + ")");
            c = newProposition(p, ConceptType.PROPOSITION, EpistemicStatus.HYPOTHESIS, confidence, source.kind().name().toLowerCase(), List.of(src));
            nHyp++;
            hypByProposition.put(p.name(), c.id);
            hypVerification.put(c.id, VerificationState.UNVERIFIED);
        }
        return log(ThoughtKind.HYPOTHESIS, p, List.of(source.id()), null, VerificationState.UNVERIFIED, c.id);
    }

    /**
     * Réintroduit une phrase produite par un verbalisateur : CHAQUE affirmation devient une HYPOTHÈSE de source
     * « verb:&lt;utteranceId&gt; » (nature VERBALIZATION), jamais un fait, même si elle restitue un fait connu.
     */
    public List<Thought> ingestVerbalization(Utterance u, String utteranceId, double confidence) {
        List<Thought> out = new ArrayList<>();
        SourceRef ref = new SourceRef("verb:" + utteranceId, SourceKind.VERBALIZATION);
        for (Proposition p : u.claims()) out.add(propose(p, ref, confidence));
        return out;
    }

    /** Vérifie une pensée-hypothèse. VERIFIED : arête CONFIRMS vers le fait (statut inchangé) ; REFUTED : INVALIDATED + REFUTES. */
    public Verification verify(String thoughtId, Verifier verifier) {
        int idx = -1;
        for (int i = 0; i < thoughts.size(); i++) if (thoughts.get(i).id().equals(thoughtId)) { idx = i; break; }
        if (idx < 0) throw new IllegalArgumentException("pensée inconnue : " + thoughtId);
        Thought t = thoughts.get(idx);
        if (t.kind() != ThoughtKind.HYPOTHESIS) throw new IllegalArgumentException("seule une hypothèse se vérifie");
        Verification v = verifier.verify(t.proposition(), this);
        Concept h = graph.get(t.conceptId());
        if (h.isActive()) {
            for (String f : v.supportingFactIds()) {
                if (v.state() == VerificationState.VERIFIED) graph.relate(h.id, f, RelationType.CONFIRMS);
                else if (v.state() == VerificationState.REFUTED) graph.relate(h.id, f, RelationType.REFUTES);
            }
            if (v.state() == VerificationState.REFUTED) h.status = EpistemicStatus.INVALIDATED;
            hypVerification.put(h.id, v.state());
        }
        thoughts.set(idx, t.withVerification(v.state(), v.note()));
        return v;
    }

    /** Vérifie toutes les pensées-hypothèses encore UNVERIFIED. */
    public List<Verification> verifyPending(Verifier verifier) {
        List<Verification> out = new ArrayList<>();
        List<String> ids = new ArrayList<>();
        for (Thought t : thoughts) if (t.kind() == ThoughtKind.HYPOTHESIS && t.verification() == VerificationState.UNVERIFIED) ids.add(t.id());
        for (String id : ids) out.add(verify(id, verifier));
        return out;
    }

    /**
     * Résultat intermédiaire dérivé de faits actifs (jamais FACT : statut HYPOTHESIS, source de nature DERIVATION).
     * Si un fait source est invalidé, le résultat l'est par propagation (ConceptGraph.revise).
     */
    public Thought recordResult(String key, String value, List<String> factConceptIds) {
        if (factConceptIds.isEmpty()) throw new IllegalArgumentException("un résultat dérive d'au moins un fait");
        for (String id : factConceptIds) {
            Concept f = graph.get(id);
            if (f.status != EpistemicStatus.FACT || !f.isActive() || f.subject == null) throw new IllegalArgumentException("source de résultat non factuelle : " + id);
        }
        step++;
        if (nHyp >= limits.maxHypotheses()) throw new IllegalStateException("limite d'hypothèses atteinte (" + limits.maxHypotheses() + ")");
        Proposition p = new Proposition(key, "result", value);
        String src = ensureSource(new SourceRef("derive:" + key, SourceKind.DERIVATION));
        Concept c = newProposition(p, ConceptType.STATE, EpistemicStatus.HYPOTHESIS, 0.9, "derivation", List.of(src));
        nHyp++;
        for (String f : factConceptIds) graph.relate(c.id, f, RelationType.DERIVED_FROM);
        c.depth = 1 + factConceptIds.stream().mapToInt(i -> graph.get(i).depth).max().orElse(0);
        return log(ThoughtKind.RESULT, p, factConceptIds, value, VerificationState.UNVERIFIED, c.id);
    }

    // ------------------------------------------------------------------ objectif, contraintes
    private String newGoalConcept(GoalSpec g) {
        step++;
        Concept c = new Concept(graph.freshId(), g.verb() + " " + g.target(), ConceptType.PROCEDURE, EpistemicStatus.GOAL, null);
        c.provenance = new Provenance("goal", List.of(), step);
        c.depth = 1;
        graph.add(c);
        goals.put(c.id, g);
        return c.id;
    }

    /** Changement de but : remplace le but actif (l'ancien est invalidé). Pile vide : empile. */
    public void setGoal(GoalSpec g) {
        String id = newGoalConcept(g);
        if (!goalStack.isEmpty()) graph.get(goalStack.remove(goalStack.size() - 1)).status = EpistemicStatus.INVALIDATED;
        goalStack.add(id);
    }

    /** Interruption : le but courant est suspendu (reste GOAL) et le nouveau devient actif. */
    public void interrupt(GoalSpec g) { goalStack.add(newGoalConcept(g)); }

    /** Fin d'interruption : le but actif est clos (INVALIDATED), le but suspendu redevient actif. Faux si rien à reprendre. */
    public boolean resume() {
        if (goalStack.size() <= 1) return false;
        graph.get(goalStack.remove(goalStack.size() - 1)).status = EpistemicStatus.INVALIDATED;
        return true;
    }

    public GoalSpec activeGoal() { return goalStack.isEmpty() ? null : goals.get(goalStack.get(goalStack.size() - 1)); }

    public List<GoalSpec> goalStack() {
        List<GoalSpec> out = new ArrayList<>();
        for (String id : goalStack) out.add(goals.get(id));
        return out;
    }

    public void addConstraint(ConstraintSpec c) {
        step++;
        if (activeConstraints.containsKey(c.id())) return;
        Concept n = new Concept(graph.freshId(), c.id(), ConceptType.CONDITION, EpistemicStatus.FACT, null);
        n.provenance = new Provenance("constraint", List.of(), step);
        n.depth = 1;
        graph.add(n);
        activeConstraints.put(c.id(), n.id);
        constraintSpecs.put(c.id(), c);
    }

    /** Retire une contrainte (ex. ressource retirée) ; faux si elle n'était pas active. */
    public boolean removeConstraint(ConstraintSpec c) {
        step++;
        String id = activeConstraints.remove(c.id());
        if (id == null) return false;
        graph.get(id).status = EpistemicStatus.INVALIDATED;
        return true;
    }

    /** Identifiants des contraintes actives, triés. */
    public SortedSet<String> constraints() { return new TreeSet<>(activeConstraints.keySet()); }

    public List<ConstraintSpec> constraintSpecs() {
        List<ConstraintSpec> out = new ArrayList<>();
        for (String id : new TreeSet<>(activeConstraints.keySet())) out.add(constraintSpecs.get(id));
        return out;
    }

    // ------------------------------------------------------------------ lecture, sélection
    public List<FactItem> facts() {
        List<FactItem> out = new ArrayList<>();
        for (Map.Entry<String, List<String>> e : factsByKey.entrySet()) {
            List<String> active = new ArrayList<>();
            for (String id : e.getValue()) if (graph.get(id).isActive() && graph.get(id).status == EpistemicStatus.FACT) active.add(id);
            for (String id : active) {
                Concept c = graph.get(id);
                List<String> srcs = new ArrayList<>();
                for (String s : c.provenance.sources()) srcs.add(s.substring(SRC.length()));
                out.add(new FactItem(new Proposition(c.subject, c.predicate, c.object), id, srcs,
                        active.size() > 1 && functional.contains(c.predicate), c.provenance.step()));
            }
        }
        return out;
    }

    public List<HypothesisItem> hypotheses() {
        List<HypothesisItem> out = new ArrayList<>();
        for (Concept c : graph.concepts()) {
            if (c.subject == null || c.status == EpistemicStatus.FACT || c.type != ConceptType.PROPOSITION) continue;
            if (c.status != EpistemicStatus.HYPOTHESIS && c.status != EpistemicStatus.INVALIDATED) continue;
            List<String> srcs = new ArrayList<>();
            for (String s : c.provenance.sources()) srcs.add(s.substring(SRC.length()));
            out.add(new HypothesisItem(new Proposition(c.subject, c.predicate, c.object), c.id,
                    hypVerification.getOrDefault(c.id, VerificationState.UNVERIFIED), c.confidence, srcs));
        }
        return out;
    }

    public StateSelection select(Selector selector) { return selector.select(this); }

    public List<Thought> thoughts() { return Collections.unmodifiableList(thoughts); }

    /** Vecteur associé à un concept (détaché), ou null. */
    public Mat vectorOf(String conceptId) { return graph.get(conceptId).embedding; }

    public ConceptGraph graph() { return graph; }
    public int step() { return step; }
    public int ignoredTextOnly() { return ignoredTextOnly; }
    public int factCount() { return nFacts; }
    public SourceKind sourceKind(String sourceId) { return sourceKinds.get(sourceId); }

    // ------------------------------------------------------------------ intégrité
    /** Liste des violations d'invariants (vide = intègre). */
    public List<String> checkIntegrity() {
        List<String> v = new ArrayList<>();
        if (graph.hasCycle()) v.add("cycle de dérivation");
        if (graph.nodeCount() > limits.maxNodes()) v.add("limite de nœuds dépassée");
        for (Concept c : graph.concepts()) {
            if (c.subject == null) continue;
            if (c.provenance == null || c.provenance.sources().isEmpty()) { v.add("proposition sans source : " + c.id); continue; }
            boolean observed = false, verbalized = false;
            for (String s : c.provenance.sources()) {
                if (!graph.contains(s)) { v.add("source absente du graphe : " + s); continue; }
                if (!graph.hasRelation(c.id, s, RelationType.DERIVED_FROM)) v.add("arête de provenance manquante : " + c.id + "->" + s);
                SourceKind k = sourceKinds.get(s.substring(SRC.length()));
                if (k == SourceKind.OBSERVATION) observed = true;
                if (k == SourceKind.VERBALIZATION) verbalized = true;
            }
            if (c.status == EpistemicStatus.FACT && !observed) v.add("FACT sans source d'observation : " + c.id);
            if (c.status == EpistemicStatus.FACT && verbalized) v.add("FACT touché par une verbalisation : " + c.id);
            if (c.components.size() != 3) v.add("composants invalides : " + c.id);
            for (String comp : c.components) if (!graph.contains(comp) || !graph.hasRelation(c.id, comp, RelationType.DERIVED_FROM)) v.add("composant non relié : " + c.id + "->" + comp);
        }
        for (String g : goalStack) if (graph.get(g).status != EpistemicStatus.GOAL) v.add("but empilé non GOAL : " + g);
        for (Map.Entry<String, String> e : activeConstraints.entrySet()) if (!graph.get(e.getValue()).isActive()) v.add("contrainte active invalidée : " + e.getKey());
        for (Thought t : thoughts) if (t.conceptId() != null && !graph.contains(t.conceptId())) v.add("pensée orpheline : " + t.id());
        return v;
    }

    /** Empreinte SHA-256 de l'état sérialisé (graphe + pile + contraintes) : test de déterminisme. */
    public String digest() {
        try {
            String s = graph.toJson() + goalStack + new TreeSet<>(activeConstraints.keySet()) + thoughts;
            byte[] h = MessageDigest.getInstance("SHA-256").digest(s.getBytes(StandardCharsets.UTF_8));
            StringBuilder sb = new StringBuilder();
            for (byte b : h) sb.append(String.format("%02x", b));
            return sb.toString();
        } catch (Exception e) {
            throw new IllegalStateException(e);
        }
    }
}
