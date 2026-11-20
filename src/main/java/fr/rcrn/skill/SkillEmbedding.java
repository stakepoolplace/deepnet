package fr.rcrn.skill;

import fr.rcrn.neural.ad.Mat;

/** Embedding (entraînable) d'une compétence : ligne d'une table partagée, accessible comme vecteur [1 × d]. */
public record SkillEmbedding(String skillId, int index, Mat vector) { }
