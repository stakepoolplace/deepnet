package fr.rcrn.world;

import java.util.List;

/** Action instanciée : schéma + arguments. */
public record GroundAction(String schema, List<String> args) {
    public static GroundAction of(String schema, String... args) { return new GroundAction(schema, List.of(args)); }

    @Override
    public String toString() { return schema + "(" + String.join(",", args) + ")"; }
}
