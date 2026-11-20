package fr.rcrn.world;

import java.util.Collections;
import java.util.LinkedHashSet;
import java.util.Set;

/** État du monde = ensemble de faits vrais (monde clos : ce qui n'y figure pas est faux). */
public final class WorldState {
    private final Set<Fact> facts;

    public WorldState(Set<Fact> facts) { this.facts = new LinkedHashSet<>(facts); }

    public boolean holds(Fact f) { return facts.contains(f); }
    public Set<Fact> facts() { return Collections.unmodifiableSet(facts); }

    public WorldState with(Set<Fact> add, Set<Fact> del) {
        Set<Fact> n = new LinkedHashSet<>(facts);
        n.removeAll(del);
        n.addAll(add);
        return new WorldState(n);
    }

    @Override public boolean equals(Object o) { return o instanceof WorldState w && w.facts.equals(facts); }
    @Override public int hashCode() { return facts.hashCode(); }
}
