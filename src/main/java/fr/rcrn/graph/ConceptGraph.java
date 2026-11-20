package fr.rcrn.graph;

import fr.rcrn.concept.*;
import fr.rcrn.neural.ad.Mat;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;

import java.util.*;

/**
 * Graphe conceptuel dynamique : nœuds = concepts (élémentaires, propositions, pensées réifiées), arêtes typées.
 * Conserve la provenance (arêtes DERIVED_FROM), détecte les contradictions et révise les pensées dépendantes.
 * Cette classe est un VALIDATEUR / une mémoire structurée : elle ne produit aucun raisonnement neuronal.
 */
public final class ConceptGraph {
    private final LinkedHashMap<String, Concept> nodes = new LinkedHashMap<>();
    private final List<ConceptRelation> relations = new ArrayList<>();
    private final Map<String, Set<ConceptRelation>> bySource = new HashMap<>(), byTarget = new HashMap<>();
    private int counter = 100;
    private final int maxNodes;

    public ConceptGraph() { this(10_000); }

    public ConceptGraph(int maxNodes) { this.maxNodes = maxNodes; }

    // ----------------------------------------------------------------- nœuds
    public Concept add(Concept c) {
        if (nodes.containsKey(c.id)) throw new IllegalArgumentException("identifiant déjà utilisé : " + c.id);
        if (nodes.size() >= maxNodes) throw new IllegalStateException("limite mémoire du graphe atteinte (" + maxNodes + " nœuds)");
        nodes.put(c.id, c);
        return c;
    }

    public Concept get(String id) {
        Concept c = nodes.get(id);
        if (c == null) throw new IllegalArgumentException("nœud manquant : " + id);
        return c;
    }

    public boolean contains(String id) { return nodes.containsKey(id); }
    public List<Concept> concepts() { return new ArrayList<>(nodes.values()); }
    public int nodeCount() { return nodes.size(); }
    public String freshId() { return "C" + (counter++); }

    // ---------------------------------------------------------------- arêtes
    public void relate(String source, String target, RelationType type) {
        get(source);
        get(target);
        if (hasRelation(source, target, type)) return;
        if (type == RelationType.DERIVED_FROM && reachesByDerivation(target, source))
            throw new IllegalStateException("cycle de dérivation refusé : " + source + " -> " + target);
        ConceptRelation r = new ConceptRelation(source, target, type);
        relations.add(r);
        bySource.computeIfAbsent(source, k -> new LinkedHashSet<>()).add(r);
        byTarget.computeIfAbsent(target, k -> new LinkedHashSet<>()).add(r);
    }

    public boolean hasRelation(String source, String target, RelationType type) {
        for (ConceptRelation r : bySource.getOrDefault(source, Set.of())) if (r.target().equals(target) && r.type() == type) return true;
        return false;
    }

    public List<ConceptRelation> relations() { return Collections.unmodifiableList(relations); }

    public List<String> targets(String source, RelationType type) {
        List<String> out = new ArrayList<>();
        for (ConceptRelation r : bySource.getOrDefault(source, Set.of())) if (r.type() == type) out.add(r.target());
        return out;
    }

    public List<String> sources(String target, RelationType type) {
        List<String> out = new ArrayList<>();
        for (ConceptRelation r : byTarget.getOrDefault(target, Set.of())) if (r.type() == type) out.add(r.source());
        return out;
    }

    /** vrai si `from` atteint `to` en suivant des arêtes DERIVED_FROM (from dérive de ... de to). */
    private boolean reachesByDerivation(String from, String to) {
        Deque<String> stack = new ArrayDeque<>(List.of(from));
        Set<String> seen = new HashSet<>();
        while (!stack.isEmpty()) {
            String x = stack.pop();
            if (x.equals(to)) return true;
            if (!seen.add(x)) continue;
            stack.addAll(targets(x, RelationType.DERIVED_FROM));
        }
        return false;
    }

    public boolean hasCycle() {
        Map<String, Integer> color = new HashMap<>();
        for (String id : nodes.keySet()) if (dfsCycle(id, color)) return true;
        return false;
    }

    private boolean dfsCycle(String id, Map<String, Integer> color) {
        Integer c = color.get(id);
        if (c != null) return c == 1;
        color.put(id, 1);
        for (String t : targets(id, RelationType.DERIVED_FROM)) if (dfsCycle(t, color)) return true;
        color.put(id, 2);
        return false;
    }

    // ------------------------------------------------------------ provenance
    /** Concepts qui dérivent (directement ou non) de `id`. */
    public List<String> dependents(String id) {
        List<String> out = new ArrayList<>();
        Deque<String> q = new ArrayDeque<>(sources(id, RelationType.DERIVED_FROM));
        Set<String> seen = new LinkedHashSet<>();
        while (!q.isEmpty()) {
            String x = q.poll();
            if (!seen.add(x)) continue;
            q.addAll(sources(x, RelationType.DERIVED_FROM));
        }
        out.addAll(seen);
        return out;
    }

    /** Longueur du plus long chemin de dérivation sous `id` (0 pour un concept élémentaire). */
    public int derivationDepth(String id) {
        int best = 0;
        for (String t : targets(id, RelationType.DERIVED_FROM)) best = Math.max(best, 1 + derivationDepth(t));
        return best;
    }

    // -------------------------------------------------- contradictions, révision
    /**
     * Contradictions entre concepts actifs de statut FACT : même (sujet, prédicat) fonctionnel avec objets
     * différents, ou arête NEGATES entre deux faits actifs.
     */
    public List<Contradiction> detectContradictions(Set<String> functionalPredicates) {
        List<Contradiction> out = new ArrayList<>();
        List<Concept> facts = new ArrayList<>();
        for (Concept c : nodes.values()) if (c.isActive() && c.status == EpistemicStatus.FACT && c.subject != null && c.predicate != null) facts.add(c);
        for (int i = 0; i < facts.size(); i++)
            for (int j = i + 1; j < facts.size(); j++) {
                Concept a = facts.get(i), b = facts.get(j);
                if (functionalPredicates.contains(a.predicate) && a.predicate.equals(b.predicate) && a.subject.equals(b.subject)
                        && !Objects.equals(a.object, b.object))
                    out.add(new Contradiction(a.id, b.id, a.subject + " " + a.predicate + " : " + a.object + " ≠ " + b.object));
            }
        for (ConceptRelation r : relations) {
            if (r.type() != RelationType.NEGATES) continue;
            Concept a = nodes.get(r.source()), b = nodes.get(r.target());
            if (a != null && b != null && a.isActive() && b.isActive() && a.status == EpistemicStatus.FACT && b.status == EpistemicStatus.FACT)
                out.add(new Contradiction(a.id, b.id, "NEGATES"));
        }
        return out;
    }

    /** Invalide un concept et tout ce qui en dérive. Retourne les identifiants invalidés (concept inclus). */
    public List<String> revise(String conflictedId) {
        List<String> invalid = new ArrayList<>();
        Concept c = get(conflictedId);
        c.status = EpistemicStatus.INVALIDATED;
        invalid.add(conflictedId);
        for (String d : dependents(conflictedId)) {
            Concept x = get(d);
            if (x.status != EpistemicStatus.INVALIDATED) { x.status = EpistemicStatus.INVALIDATED; invalid.add(d); }
        }
        return invalid;
    }

    // --------------------------------------------------------- sérialisation
    public static final class NodeDto {
        public String id, name, type, status, subject, predicate, object;
        public double confidence;
        public double[] embedding;
        public List<String> components = new ArrayList<>();
        public String provOperation;
        public List<String> provSources;
        public int provStep, depth;
        public Integer decodedValue;
    }

    public static final class GraphDto {
        public int counter;
        public List<NodeDto> nodes = new ArrayList<>();
        public List<String[]> relations = new ArrayList<>();
    }

    public String toJson() {
        try {
            GraphDto g = new GraphDto();
            g.counter = counter;
            for (Concept c : nodes.values()) {
                NodeDto n = new NodeDto();
                n.id = c.id; n.name = c.name; n.type = c.type.name(); n.status = c.status.name();
                n.subject = c.subject; n.predicate = c.predicate; n.object = c.object;
                n.confidence = c.confidence; n.depth = c.depth; n.decodedValue = c.decodedValue;
                n.embedding = c.embedding == null ? null : c.embedding.v.clone();
                n.components = new ArrayList<>(c.components);
                if (c.provenance != null) { n.provOperation = c.provenance.operation(); n.provSources = new ArrayList<>(c.provenance.sources()); n.provStep = c.provenance.step(); }
                g.nodes.add(n);
            }
            for (ConceptRelation r : relations) g.relations.add(new String[] { r.source(), r.target(), r.type().name() });
            return new ObjectMapper().writerWithDefaultPrettyPrinter().writeValueAsString(g);
        } catch (Exception e) {
            throw new IllegalStateException("sérialisation du graphe impossible", e);
        }
    }

    public static ConceptGraph fromJson(String json) {
        try {
            GraphDto g = new ObjectMapper().readValue(json, GraphDto.class);
            ConceptGraph out = new ConceptGraph();
            out.counter = g.counter;
            for (NodeDto n : g.nodes) {
                Mat emb = null;
                if (n.embedding != null) { emb = new Mat(1, n.embedding.length); System.arraycopy(n.embedding, 0, emb.v, 0, n.embedding.length); }
                Concept c = new Concept(n.id, n.name, ConceptType.valueOf(n.type), EpistemicStatus.valueOf(n.status), emb);
                c.confidence = n.confidence; c.depth = n.depth; c.decodedValue = n.decodedValue;
                c.subject = n.subject; c.predicate = n.predicate; c.object = n.object;
                c.components.addAll(n.components);
                if (n.provOperation != null) c.provenance = new Provenance(n.provOperation, n.provSources, n.provStep);
                out.add(c);
            }
            for (String[] r : g.relations) out.relate(r[0], r[1], RelationType.valueOf(r[2]));
            return out;
        } catch (Exception e) {
            throw new IllegalStateException("graphe illisible", e);
        }
    }
}
