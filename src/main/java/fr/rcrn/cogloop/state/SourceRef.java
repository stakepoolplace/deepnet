package fr.rcrn.cogloop.state;

public record SourceRef(String id, SourceKind kind) {
    public SourceRef {
        if (id == null || id.isBlank()) throw new IllegalArgumentException("source sans identifiant");
        if (kind == null) throw new IllegalArgumentException("source sans nature");
    }
}
