# Selection du type de scorer (VALIDATION, graines 101-103, jeu valB hors fitness ES)

| type | fitness init (valA) | fitness final (valA) | ACC TR valB | ACC ID valB | UNIFORM TR | UNIFORM ID |
|---|---|---|---|---|---|---|
| LINEAR | 0.729 | 0.909 | 0.734 | 0.675 | 0.537 | 0.532 |
| MLP4 | 0.716 | 0.921 | 0.877 | 0.927 | 0.537 | 0.532 |

**Type retenu : MLP4** (moyenne ACC TR+ID sur valB ; egalite -> LINEAR).
