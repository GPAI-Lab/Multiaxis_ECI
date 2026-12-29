# [PÉRIMÉ, remplacé par RAPPORT_20261222.md] Calibration du modèle : première version, 22 décembre 2026 au matin

Rapport de travail, non commité. Les variantes du modèle testées ici sont des expériences : rien n'a changé dans le flagship.

## En bref

1. **Dans la distribution**, le flagship est presque bien calibré. Son LOO-PIT sur tous les scores a une variance de 0,0745 pour 1/12 ≈ 0,083 attendu, soit une légère prudence.
2. **Hors échantillon**, sur un vrai test (coupure au 1er octobre, releases d'octobre et novembre placées à paramètres figés), il est un peu **trop confiant** : variance 0,091 et couverture de l'intervalle à 90 % de 85 %.
3. **La cause principale est la même des deux côtés.** Le modèle ne sait pas que les variantes d'effort d'une même release (`_low`, `_high`, `_max`…) partagent une affinité propre avec chaque benchmark. Il traite leurs scores comme des bruits indépendants.
   - Dans la distribution, les variantes sœurs restent dans l'ajustement quand on retire un score : elles révèlent l'affinité, et le LOO paraît prudent.
   - Hors échantillon, le benchmark est retiré pour toutes les variantes à la fois : l'affinité est inconnue, l'erreur se répète sur chaque variante, et le modèle paraît trop confiant.
4. **Ajouter cet effet** (un effet aléatoire release × benchmark sur l'échelle logit) améliore le score LOO de **+422 ± 32** en K=1. C'est de loin le plus gros gain trouvé.
5. **Deux causes secondaires :**
   - le plancher binomial du modèle Beta-binomial, qui rend le K=4 trop prudent sur environ 30 % des scores ;
   - un niveau de bruit qui varie d'un modèle à l'autre (+93 ± 17 en K=1, +26 à +63 en K=4 sur les cellules fiables, sans effet sur la calibration globale).
6. **Deux pistes sont écartées :** les plafonds et une composante d'aberrants.

## 1. Les mesures de départ

Pour toutes les mesures, la cible est la loi uniforme : variance 1/12 ≈ 0,083, 90 % des PIT dans [0,05 ; 0,95] et 50 % des |z| sous 0,674.

| Mesure | Scores | Variance | Couverture à 90 % | Lecture |
|---|---|---|---|---|
| LOO-PIT du flagship (2 décembre, mode D, tous les scores) | 5 968 | 0,0745 | 91 % | légèrement prudent |
| LOO-PIT de l'ajustement coupé au 1er octobre | 5 443 | 0,0743 | — | idem : la coupure ne change rien |
| PIT hors échantillon après placement (octobre-novembre, moitié des benchmarks de chaque release retirée) | 267 | **0,091** [0,077 ; 0,100] | **85 %** | légèrement trop confiant |
| Sur les mêmes cellules, LOO du flagship qui les a vues | 237 | 0,076 | — | référence dans la distribution |

L'intervalle entre crochets est un bootstrap par release. Les quatre jeux de chaînes de l'ajustement coupé (toutes, A, B, C) donnent tous 0,091 : le choix du mode ne joue pas. La moyenne des PIT hors échantillon est de 0,52, donc il n'y a pas de biais d'ensemble.

## 2. Cause principale : l'affinité d'une release avec un benchmark

### Ce qu'on observe hors échantillon

Les erreurs des variantes d'une même release sur un même benchmark vont dans le même sens. La corrélation intra-groupe (ICC) des z hors échantillon :

- par groupe release × benchmark : **0,63** ;
- après avoir retiré la moyenne propre à chaque release : **0,56** ;
- par release seule : 0,14.

Exemples :
- les 5 efforts de GPT-6.2 Astra sont tous surestimés sur LMCA (environ 0,61 observé, 0,70 prédit, PIT de 0,005 à 0,016) ;
- les 3 efforts de Haiku 5.5 testés sur HellaSwag sont tous surestimés (environ 0,88 observé, 0,95 prédit, PIT ≤ 0,006) ;
- DeepSeek V4.1-flash en effort `none` s'effondre à la fois sur ARC-AGI et sur CritPt.

Une seule erreur compte ainsi 3 à 5 fois. Avec une seule cellule tirée au hasard par groupe, la variance tombe de 0,091 à 0,088.

Il y a un second effet : le placement voit les scores sœurs de la moitié observée comme autant de preuves indépendantes sur θ. Il place donc la release trop précisément.

### Ce qu'on observe dans la distribution

Dans le LOO du flagship, plus un score a de variantes sœurs sur le même benchmark, plus son PIT est resserré, c'est-à-dire plus le LOO est flatteur :

| Variantes sœurs sur le même benchmark | Scores | Variance du LOO-PIT | Couverture à 90 % |
|---|---|---|---|
| 0 | 3 645 | 0,0766 | 90,7 % |
| 1 | 752 | 0,0708 | 92,3 % |
| 2 – 3 | 788 | 0,0762 | 91,4 % |
| 4 et plus | 783 | 0,0669 | 94,0 % |

### Le test : un effet aléatoire release × benchmark (K=1, données du 15 décembre)

L'effet s'ajoute sur l'échelle logit : η += τ_rb · z[groupe], avec z ~ N(0, 1) et τ_rb ~ HalfNormal(0,5). Un groupe regroupe les scores d'un même nœud de lignée sur un même benchmark, et seulement s'il en compte au moins deux : 683 groupes, 1 996 scores. Le reste du modèle ne change pas (flag expérimental `MX_RELBENCH=1`, branche `calib-noise`).

| | K=1 de base | K=1 + bruit par modèle | K=1 + release × benchmark |
|---|---|---|---|
| Score LOO (elpd) | −20 377,6 | −20 284,5 | **−19 955,8** |
| Écart avec la base | — | +93 ± 17 | **+422 ± 32** |
| Variance du LOO-PIT | 0,0788 | 0,0806 | 0,0764 |

- **τ_rb = 0,365**, avec un intervalle à 90 % de [0,33 ; 0,40]. R-hat de 1,00, aucune divergence. Sur l'échelle logit, c'est plus que le bruit propre d'un score (σ_b médian ≈ 0,05 sur l'échelle des scores, soit environ 0,2 en logit autour de 0,5).
- **Le bruit des benchmarks diminue** une fois l'effet ajouté : φ médian de 73 à 98. Une part de ce qui passait pour du bruit était cette affinité.
- **Le gain se concentre sur les scores groupés :** +398 ± 26, contre +24 ± 17 pour les autres. Il tient sur les seules cellules dont le Pareto k reste sous 0,7 dans les deux ajustements : +370 ± 24.
- **Les deux scores LOO sont comparables :** même vraisemblance, mêmes cellules.

**Ce qui n'est pas encore vérifié :** l'effet sur la calibration **hors échantillon**. Le script de placement ne connaît pas encore cet effet. Pour une nouvelle release, la prédictive devrait ajouter un tirage N(0, τ_rb²) partagé par toutes ses variantes sur un même benchmark, et la partie observée devrait elle aussi partager cet effet entre variantes. Dans la distribution, le LOO-PIT des scores groupés devient plus prudent (0,063), ce qui est attendu, puisque les sœurs révèlent l'effet. Celui des scores isolés devient exact (0,083).

## 3. Causes secondaires

### 3.1 Le plancher binomial en K=4

Sur les benchmarks notés par items, le modèle Beta-binomial ajoute un bruit binomial μ(1 − μ)/N. En K=4, le bruit Beta propre devient très petit (φ médian de 354, contre 72 en K=1). Le bruit binomial domine alors pour 1 720 des 5 968 scores, et ces scores sont trop prudents (variance 0,069, couverture 94 %).

Le bruit binomial est sans doute surestimé ici, puisque tous les modèles passent les mêmes items.

Test d'une Beta simple partout en K=4 (données du 2 décembre) :
- pas d'effondrement du bruit ;
- les scores dominés par le binomial sont corrigés (0,069 → 0,078) ;
- mais les autres deviennent un peu plus prudents ;
- au total, le gain est petit (0,0745 → 0,0754 à 0,0763 selon le mode).

Le plancher binomial a une raison d'être : il empêche σ_b de s'effondrer (Chess Puzzles a figé 6 chaînes sur 8 le 1er octobre). Toute correction doit en garder un.

### 3.2 Un niveau de bruit propre à chaque modèle

La dispersion des résidus varie d'un modèle à l'autre 1,4 fois plus que le hasard ne le voudrait, en K=1 comme en K=4. Les modèles des grands laboratoires sont plus réguliers. Les petits modèles et les efforts `none`, `minimal` ou `low` sont plus bruités.

En K=1, un facteur σ_b · exp(τ·u_m) :
- donne τ = 0,26 ;
- améliore le score LOO de +93 ± 17 ;
- ramène l'hétérogénéité de 1,39 à 0,96.

Le gain est réel, mais quatre fois plus petit que celui de l'effet release × benchmark.

En K=4 (données du 2 décembre, 10 chaînes, 3 modes), comparé au mode D du flagship sur les mêmes 5 968 scores :

| Mode (chaînes) | τ | Écart de score LOO avec le flagship D | Idem, cellules à k < 0,7 dans les deux | Variance du LOO-PIT | Hétérogénéité entre modèles |
|---|---|---|---|---|---|
| A (1 chaîne, meilleure log-vraisemblance) | 0,28 | +153 ± 20 | +57 ± 11 | 0,0736 | 1,09 |
| B (2) | 0,28 | +66 ± 20 | +63 ± 13 | 0,0751 | 1,12 |
| C (7) | 0,26 | +55 ± 12 | +26 ± 7 | 0,0748 | 1,12 |
| Flagship D | — | — | — | 0,0745 | 1,23 |

Le gain se confirme en K=4, mais il reste modeste, entre +26 et +63 sur les cellules fiables. La calibration globale ne bouge pas, et l'écart lié aux variantes sœurs reste entier : 0,065 à 0,067 avec 4 sœurs ou plus, contre 0,075 à 0,077 sans sœur. Le bruit par modèle ne corrige donc pas la cause principale. L'hétérogénéité mesurée sur le LOO-PIT en K=4 (1,23) est plus faible que celle de la première estimation (1,4), qui était calculée sur le PIT filtré.

### 3.3 Un décalage propre à chaque release (hors échantillon)

Certaines releases font mieux que prévu sur l'ensemble de leurs benchmarks retirés, d'autres moins bien :
- mieux : sol 6.2 (résidu moyen +0,12) et neon 4 (+0,08) ;
- moins bien : large-4 (−0,11).

Ce décalage est plus faible que l'effet release × benchmark (ICC 0,14). Il pourrait venir de ce que la moitié observée renseigne mal θ, par exemple des benchmarks saturés.

### Pistes écartées

- **Les plafonds :** tronquer la prédictive au plafond ne change rien.
- **Une composante d'aberrants** (mélange avec une loi uniforme, ε ≈ 0,7 %) : score LOO de −14 ± 18 en K=1, queues inchangées.

## 4. Pourquoi il faut redistribuer l'incertitude, pas la réduire

Dans la distribution, le modèle est un peu prudent. Hors échantillon, il est un peu trop confiant. Une correction qui resserrerait tous les intervalles aggraverait donc le hors échantillon. L'effet release × benchmark fait ce qu'il faut :
- il resserre les prédictions quand des variantes sœurs sont connues ;
- il élargit celles d'une release nouvelle sur un benchmark où aucune de ses variantes n'a été vue.

## 5. Options (à décider)

| Option | Ce qu'elle corrige | Gain mesuré | Coût et risques |
|---|---|---|---|
| **A. Effet release × benchmark** | la cause principale, dans la distribution et hors échantillon | +422 en K=1 | environ 700 paramètres de plus ; il faut l'ajouter au placement et aux prédictions de scores manquants ; pas encore testé en K=4 ni hors échantillon |
| B. Bruit par modèle | l'hétérogénéité du bruit | +93 en K=1 ; +26 à +63 en K=4 (cellules fiables), calibration inchangée | un paramètre par modèle ; pour un modèle nouveau, u_m est tiré de son prior ou appris sur ses scores |
| C. Plancher binomial atténué (N effectif = λ·N) ou Beta avec un σ_b minimal | la prudence des scores dominés par le binomial en K=4 | petit (Beta simple : +0,001 à +0,002 de variance) | doit garder une protection contre l'effondrement |

A et B se combinent. C est indépendant des deux.

## 6. Prochaines étapes proposées

1. **Ajuster A en K=4** sur les données du 2 décembre et le comparer au flagship : score LOO, LOO-PIT et stabilité des modes. Environ une nuit de calcul.
2. **Ajouter l'effet au script de placement**, puis refaire le test hors échantillon avec A : refaire l'ajustement coupé avec A, puis placer octobre et novembre. C'est le test qui tranche. Environ une nuit de plus.
3. Si A tient, **ajouter B par-dessus** et vérifier ce qu'il apporte encore.

## Fichiers

- Branche `calib-noise` du worktree `../Multiaxis_ECI-calib`, non commitée. Elle contient les flags expérimentaux `MX_RELBENCH`, `MX_MODEL_NOISE` et `MX_OUTLIER_MIX` dans `models/mirt.py`, et leurs suffixes dans `analysis/fitspec.py`. Ses ajustements K=1 sont dans `5_outputs/data20261215/`.
- Branche `holdout-pit` du worktree `../Multiaxis_ECI-holdout`, non poussée. Elle contient l'ajustement coupé et le placement dans `5_outputs/data20261215/mirt_lineageprior_lineagebm_cutoff20261001/` (`placement_pit.json` et `placement_pit_cells.csv`).
- Worktree `../Multiaxis_ECI-cmp1202` : les ajustements K=4 Beta simple et bruit par modèle, sur les données du 2 décembre.
- Les tables cellule par cellule et les scripts d'analyse sont dans le dossier temporaire de la session, `/private/tmp/claude-502/s/636559343959/scratchpad/calib/`, qu'un redémarrage peut effacer.
- Remarque : le découpage du test holdout range tous les modèles « (independent) » dans une seule release. L'effet est mineur : 11 scores, qui partagent leur tirage de benchmarks retirés et leur grappe de bootstrap.
