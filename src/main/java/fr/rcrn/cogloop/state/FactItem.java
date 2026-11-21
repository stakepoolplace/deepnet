package fr.rcrn.cogloop.state;

import java.util.List;

public record FactItem(Proposition proposition, String conceptId, List<String> sources, boolean contested, int step) { }
