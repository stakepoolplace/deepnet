package fr.rcrn.cogloop.state;

import java.util.List;

public record Verification(VerificationState state, List<String> supportingFactIds, String note) {
    public Verification { supportingFactIds = List.copyOf(supportingFactIds); }
}
