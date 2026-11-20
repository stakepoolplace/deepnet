package fr.rcrn.world;

import java.util.List;

/** Fait de monde ground : prédicat + arguments. */
public record Fact(String pred, List<String> args) {
    public static Fact of(String pred, String... args) { return new Fact(pred, List.of(args)); }

    @Override
    public String toString() { return pred + "(" + String.join(",", args) + ")"; }
}
