# HNA E2 · Combinaisons de facteurs retenues

Pilote local sur les deux mondes et graines E1, sans réutiliser leurs poids. On retient 000 et 101 au monde 34101/graine 17, et 000 et 011 au monde 34102/graine 18. Chaque valeur binaire dans chaque position reste observable. Les arguments et les cibles accessibles sont définis avant l'entraînement.

- FULL réencodage doux et aucun état retenu dans sa formation.
- INPUT_ONLY réencodage doux. L'argument initial et l'argument intermédiaire vrai sont toujours des états autorisés. Un état retenu est permis comme cible terminale.
- STRICT réencodage doux. Les états initial, intermédiaire et terminal vrais sont tous autorisés.
- STRICT_LATENT mêmes épisodes que STRICT et passages latents bruts.
- HARD_FACTORS intervention sur chacun des checkpoints. Elle réencode les classes binaires prédites au lieu du mélange ou du vecteur brut. Aucun état oracle n'est injecté.

Les filtres portent sur les états vrais du simulateur, qui ne sont jamais réinjectés pendant l'apprentissage ou l'évaluation. Le réseau reçoit trois bits initiaux, les identifiants d'actions et les cibles binaires d'entraînement. Le test vérifie la couverture de chaque valeur et l'identifiabilité de chaque sortie signée par énumération sur le support d'entraînement. Le support et les transitions accessibles diffèrent entre FULL, INPUT_ONLY et STRICT. Les contrastes entre ces bras portent sur les régimes d'exposition entiers.

Échantillonnage uniforme des triplets admissibles avec remise, 1 200 mises à jour, lot de huit, Adam 0,001, clipping 1, même préchauffage et paramètres que E1. Panneau exhaustif à un pas réparti selon argument et conséquence vus ou retenus. Panneaux de 64 trajectoires chacune à 2, 8, 20 et 50 pas, séparés selon le type d'état initial. Actions IID uniformes sans filtrage à l'évaluation. Mesurer l'exactitude de la première cible retenue lorsqu'elle apparaît, des états, des bits, des trajectoires entières et des paires non commutatives observées par échange d'une paire adjacente. Le dénominateur des paires inclut seulement les réponses terminales différentes.

Porte pour la nouvelle combinaison dans STRICT natif fixée à 95 % des transitions sur argument retenu, 95 % des transitions vers cible retenue et au moins 61/64 trajectoires entièrement correctes à 20 pas dans les deux strates et les deux mondes. FULL doit satisfaire les mêmes critères pour que le contraste soit interprétable. INPUT_ONLY distingue l'exposition aux cibles retenues. Répétitions de développement, sans sélection de graine ou de pas. E3 reste distinct.

## Amendement avant tout entraînement

Le premier choix de paires complémentaires échoue au contrôle algébrique d'identifiabilité stricte. Avant toute mise à jour ou mesure du réseau, on retient dans chaque monde la première paire lexicographique à distance de Hamming deux qui préserve l'identifiabilité de chaque sortie signée. Le premier plan et ses empreintes sont conservés dans `reference/invalid-plan/`. La sélection n'utilise que la table de transitions du simulateur. Elle limite la portée du résultat à des retenues algébriquement identifiables.
