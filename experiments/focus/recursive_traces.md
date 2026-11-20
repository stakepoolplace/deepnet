# Traces réelles de raisonnement (graine 1, jeux de test réservés)

Aucune trace n'est écrite à la main : elles sont produites par `TraceDump` à partir des modèles entraînés. R_k = k-ième résultat réifié (identifiant C…).

## 1. Chaîne de 5 étapes jamais vue (entraînement : 1 étape) — Z0RW, TEMP_NATIVE

```
  faits : F0=[TRAJET_AEROPORT AFTER_BY NUM_2 UNIT_HEURES] F1=[CONTROLE_SECURITE AFTER_BY NUM_2 UNIT_HEURES] F2=[EMBARQUEMENT AFTER_BY NUM_1 UNIT_HEURES] F3=[ENREGISTREMENT AFTER_BY NUM_1 UNIT_HEURES] F4=[TRAJET_AEROPORT AFTER_BY NUM_2 UNIT_HEURES] F5=[DEPART_TRAIN AT_TIME NUM_10 UNIT_HEURE_ABS] 
  séquence (suivant ← précédent) : [F3←F5, F2←F3, F0←F2, F1←F0, F4←F1]
  trace de référence : [ARITHMETIC/ADD(F5,F3), ARITHMETIC/ADD(R0,F2), ARITHMETIC/ADD(R1,F0), ARITHMETIC/ADD(R2,F1), ARITHMETIC/ADD(R3,F4), LOOKUP/NONE(R4,∅)]
  pas 1 : ARITHMETIC ; A=F5 ; B=F3 ; ADD → C100 = ABSOLUTE_TIME:11 HEURE_ABS
  pas 2 : ARITHMETIC ; A=C100 ; B=F2 ; ADD → C101 = ABSOLUTE_TIME:12 HEURE_ABS
  pas 3 : ARITHMETIC ; A=C101 ; B=F0 ; ADD → C102 = ABSOLUTE_TIME:14 HEURE_ABS
  pas 4 : ARITHMETIC ; A=C102 ; B=F1 ; ADD → C103 = ABSOLUTE_TIME:16 HEURE_ABS
  pas 5 : ARITHMETIC ; A=C103 ; B=F4 ; ADD → C104 = ABSOLUTE_TIME:18 HEURE_ABS
  pas 6 : LOOKUP ; A=C104 ; B=N0 ; NONE
  réponse du modèle : ABSOLUTE_TIME:18 HEURE_ABS ; attendue : ABSOLUTE_TIME:18 HEURE_ABS → CORRECT
```

## 2. Même type de chaîne, sans réécriture de graphe — Z0 (arrêt après la 1re étape)

```
  faits : F0=[FERMETURE_EMBARQUEMENT AT_TIME NUM_14 UNIT_HEURE_ABS] F1=[ATTENTE_TAXI AFTER_BY NUM_2 UNIT_HEURES] F2=[ATTENTE_TAXI AFTER_BY NUM_2 UNIT_HEURES] F3=[ENREGISTREMENT AFTER_BY NUM_1 UNIT_HEURES] 
  séquence (suivant ← précédent) : [F3←F0, F1←F3, F2←F1]
  trace de référence : [ARITHMETIC/ADD(F0,F3), ARITHMETIC/ADD(R0,F1), ARITHMETIC/ADD(R1,F2), LOOKUP/NONE(R2,∅)]
  pas 1 : ARITHMETIC ; A=F0 ; B=F3 ; ADD → C100 = ABSOLUTE_TIME:15 HEURE_ABS
  pas 2 : LOOKUP ; A=C100 ; B=N0 ; NONE
  réponse du modèle : ABSOLUTE_TIME:15 HEURE_ABS ; attendue : ABSOLUTE_TIME:19 HEURE_ABS → INCORRECT
```

## 3. Chaîne + 1 modificateur distracteur — Z0RW (corpus sans distracteurs) : continue à tort

```
  faits : F0=[STOCK_POMMES HAS_VALUE NUM_28 UNIT_OBJETS] F1=[AJUSTEMENT REL_PLUS NUM_4 UNIT_OBJETS] F2=[AJUSTEMENT REL_PLUS NUM_1 UNIT_OBJETS] F3=[AJUSTEMENT ADDED_TO NUM_5 UNIT_OBJETS] 
  séquence (suivant ← précédent) : [F2←F0, F3←F2]
  trace de référence : [ARITHMETIC/ADD(F0,F2), ARITHMETIC/ADD(R0,F3), LOOKUP/NONE(R1,∅)]
  pas 1 : ARITHMETIC ; A=F0 ; B=F2 ; ADD → C100 = QUANTITY:29 OBJETS
  pas 2 : ARITHMETIC ; A=C100 ; B=F3 ; ADD → C101 = QUANTITY:34 OBJETS
  pas 3 : ARITHMETIC ; A=C101 ; B=F1 ; ADD → C102 = QUANTITY:38 OBJETS
  pas 4 : LOOKUP ; A=C102 ; B=N0 ; NONE
  réponse du modèle : QUANTITY:38 OBJETS ; attendue : QUANTITY:34 OBJETS → INCORRECT
```

## 4. Même épisode — Z0RW-D (corpus avec distracteurs) : s'arrête correctement

```
  faits : F0=[STOCK_POMMES HAS_VALUE NUM_28 UNIT_OBJETS] F1=[AJUSTEMENT REL_PLUS NUM_4 UNIT_OBJETS] F2=[AJUSTEMENT REL_PLUS NUM_1 UNIT_OBJETS] F3=[AJUSTEMENT ADDED_TO NUM_5 UNIT_OBJETS] 
  séquence (suivant ← précédent) : [F2←F0, F3←F2]
  trace de référence : [ARITHMETIC/ADD(F0,F2), ARITHMETIC/ADD(R0,F3), LOOKUP/NONE(R1,∅)]
  pas 1 : ARITHMETIC ; A=F0 ; B=F2 ; ADD → C100 = QUANTITY:29 OBJETS
  pas 2 : ARITHMETIC ; A=C100 ; B=F3 ; ADD → C101 = QUANTITY:34 OBJETS
  pas 3 : LOOKUP ; A=C101 ; B=N0 ; NONE
  réponse du modèle : QUANTITY:34 OBJETS ; attendue : QUANTITY:34 OBJETS → CORRECT
```

## 5. Deux chaînes concurrentes — Z0RW-D : bons arguments mais CONTINUE dans la chaîne concurrente

```
  faits : F0=[AJUSTEMENT REL_PLUS NUM_1 UNIT_KG] F1=[PANIER HAS_VALUE NUM_24 UNIT_KG] F2=[STOCK_LIVRES HAS_VALUE NUM_16 UNIT_OBJETS] F3=[AJUSTEMENT TAKEN_AWAY NUM_5 UNIT_OBJETS] F4=[AJUSTEMENT TAKEN_AWAY NUM_5 UNIT_OBJETS] F5=[AJUSTEMENT TAKEN_AWAY NUM_2 UNIT_KG] 
  séquence (suivant ← précédent) : [F5←F1, F0←F5, F4←F2, F3←F4]
  trace de référence : [ARITHMETIC/SUB(F1,F5), ARITHMETIC/ADD(R0,F0), LOOKUP/NONE(R1,∅)]
  pas 1 : ARITHMETIC ; A=F1 ; B=F5 ; SUB → C100 = QUANTITY:22 KG
  pas 2 : ARITHMETIC ; A=C100 ; B=F0 ; ADD → C101 = QUANTITY:23 KG
  pas 3 : ARITHMETIC ; A=C101 ; B=F4 ; SUB ; ERREUR SUB QUANTITY:23 KG , QUANTITY:5 OBJETS : types ou unités incompatibles
  réponse du modèle : null ; attendue : QUANTITY:23 KG → INCORRECT
```

## 6. Intervention de STRUCTURE sur la pensée réifiée (structure d'un autre fait) — Z0RW, forçage

```
  faits : F0=[MARGE BEFORE_BY NUM_2 UNIT_HEURES] F1=[FERMETURE_EMBARQUEMENT AT_TIME NUM_9 UNIT_HEURE_ABS] F2=[EMBARQUEMENT BEFORE_BY NUM_2 UNIT_HEURES] 
  séquence (suivant ← précédent) : [F0←F1, F2←F0]
  trace de référence : [ARITHMETIC/SUB(F1,F0), ARITHMETIC/SUB(R0,F2), LOOKUP/NONE(R1,∅)]
  pas 1 : ARITHMETIC ; A=F1 ; B=F0 ; SUB → C100 = ABSOLUTE_TIME:7 HEURE_ABS
  pas 2 : ARITHMETIC ; A=C100 ; B=C100 ; SUB → C101 = ABSOLUTE_TIME:5 HEURE_ABS
  pas 3 : ARITHMETIC ; A=C101 ; B=N0 ; NONE
  réponse du modèle : ABSOLUTE_TIME:5 HEURE_ABS ; attendue : ABSOLUTE_TIME:5 HEURE_ABS → CORRECT
```

## 6b. Même épisode, sans intervention (contrôle) — Z0RW, forçage

```
  faits : F0=[MARGE BEFORE_BY NUM_2 UNIT_HEURES] F1=[FERMETURE_EMBARQUEMENT AT_TIME NUM_9 UNIT_HEURE_ABS] F2=[EMBARQUEMENT BEFORE_BY NUM_2 UNIT_HEURES] 
  séquence (suivant ← précédent) : [F0←F1, F2←F0]
  trace de référence : [ARITHMETIC/SUB(F1,F0), ARITHMETIC/SUB(R0,F2), LOOKUP/NONE(R1,∅)]
  pas 1 : ARITHMETIC ; A=F1 ; B=F0 ; SUB → C100 = ABSOLUTE_TIME:7 HEURE_ABS
  pas 2 : ARITHMETIC ; A=C100 ; B=F2 ; SUB → C101 = ABSOLUTE_TIME:5 HEURE_ABS
  pas 3 : LOOKUP ; A=C101 ; B=N0 ; NONE
  réponse du modèle : ABSOLUTE_TIME:5 HEURE_ABS ; attendue : ABSOLUTE_TIME:5 HEURE_ABS → CORRECT
```

## 7. Intervention de VECTEUR (embedding incompatible) — Z0RW-SV, forçage

```
  faits : F0=[MARGE BEFORE_BY NUM_2 UNIT_HEURES] F1=[FERMETURE_EMBARQUEMENT AT_TIME NUM_9 UNIT_HEURE_ABS] F2=[EMBARQUEMENT BEFORE_BY NUM_2 UNIT_HEURES] 
  séquence (suivant ← précédent) : [F0←F1, F2←F0]
  trace de référence : [ARITHMETIC/SUB(F1,F0), ARITHMETIC/SUB(R0,F2), LOOKUP/NONE(R1,∅)]
  pas 1 : ARITHMETIC ; A=F1 ; B=F0 ; SUB → C100 = ABSOLUTE_TIME:7 HEURE_ABS
  pas 2 : ARITHMETIC ; A=C100 ; B=F2 ; SUB → C101 = ABSOLUTE_TIME:5 HEURE_ABS
  pas 3 : COMPARISON ; A=C101 ; B=N0 ; NONE
  réponse du modèle : ABSOLUTE_TIME:5 HEURE_ABS ; attendue : ABSOLUTE_TIME:5 HEURE_ABS → CORRECT
```

## 7b. Même épisode, sans intervention (contrôle) — Z0RW-SV, forçage

```
  faits : F0=[MARGE BEFORE_BY NUM_2 UNIT_HEURES] F1=[FERMETURE_EMBARQUEMENT AT_TIME NUM_9 UNIT_HEURE_ABS] F2=[EMBARQUEMENT BEFORE_BY NUM_2 UNIT_HEURES] 
  séquence (suivant ← précédent) : [F0←F1, F2←F0]
  trace de référence : [ARITHMETIC/SUB(F1,F0), ARITHMETIC/SUB(R0,F2), LOOKUP/NONE(R1,∅)]
  pas 1 : ARITHMETIC ; A=F1 ; B=F0 ; SUB → C100 = ABSOLUTE_TIME:7 HEURE_ABS
  pas 2 : LOOKUP ; A=C100 ; B=N0 ; NONE
  pas 3 : LOOKUP ; A=C101 ; B=N0 ; NONE
  réponse du modèle : ABSOLUTE_TIME:5 HEURE_ABS ; attendue : ABSOLUTE_TIME:5 HEURE_ABS → CORRECT
```

