package fr.rcrn.cogloop.state;

import java.util.List;

public record HypothesisItem(Proposition proposition, String conceptId, VerificationState verification, double confidence, List<String> sources) { }
