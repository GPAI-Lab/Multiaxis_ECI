# Audit de nuit des données et du modèle (28 au 29 décembre 2026)

Données 20261215, flagship K=4 (50 chaînes) et index canonique K=1. Cinq vérificateurs en lecture seule, puis relecture des constats importants à la source ou dans le code. **Rien n'a été modifié** : ni données, ni modèle, ni figures, ni textes publiés. Aucun ajustement lancé.

**Bilan.** Aucune erreur ne renverse les capacités ou la calibration publiées. Trois choses méritent d'être corrigées avant le prochain ajustement : un défaut de normalisation dans la vraisemblance du bruit partagé, une trentaine de scores anciens faux ou mal rangés, et plusieurs références humaines mesurées dans d'autres conditions que les modèles. S'y ajoutent des textes et figures à rectifier.

## 0. Suites données le 29 décembre

Commité sur trois branches : `calibration-noise-20261228` (ce dépôt, vraisemblance et textes), `score-audit-20261227` (ce dépôt et le pipeline, données). L'index canonique K=1 a été réajusté l'après-midi sur les données corrigées. Le flagship K=4 repose encore sur les anciennes.

| Point | État |
|---|---|
| Vraisemblance du bruit partagé près de 0 et 1 (§3) | **Corrigé** dans la copie principale. Chaque variante après la première est lue comme la probabilité de la case du score, dont la somme vaut toujours 1. Même coût par gradient. Les ajustements existants gardent l'ancienne lecture (`noise_cells` absent de leur trace) ; l'écart vaut −2,3 points de log-vraisemblance sur −17 215 pour le flagship. |
| HELM Lite (§2) | **Annulé** dans les deux copies corrigées. |
| 27 scores et PostTrainBench 1.2 (§4) | **Corrigés** dans les deux copies corrigées. Cinq modèles entrent. Trois modèles affichent une autre valeur publiée à la place de celle qui part : Mistral-7B-v0.1 sur GSM8K (0,500), Llama 3 8B Instruct sur MMLU (0,665), Phi-3-medium-128k sur MMLU (0,779, rapport Phi-4, qui écrit « phi-3 14b » sans dire laquelle des deux versions : non tranché). |
| Texte du README sur la convergence (§7) | **Corrigé**. |
| The Agent Company, expert (0,75) | **Gardé** (Jérémy). |
| DeepSWE | **Gardé** (critère de Jérémy : des réponses justes refusées relèvent du plafond estimé). Les 23 tâches fautives sur 113 refusent toutes des réponses justes. Si aucune n'était réussie, le plafond serait 0,796 ; le modèle l'estime à 0,88 [0,79 ; 0,98] en K=4 et 0,84 [0,76 ; 0,98] en K=1, et le meilleur score est 0,741. Deux réserves : Epoch n'a pas cherché les réponses fausses acceptées, et 18 des 23 erreurs dépendent en partie du comportement du modèle (modifier ou non les fichiers de test), ce qu'un plafond commun ne décrit pas. |
| Références humaines | **LitQA2 retirée** (Jérémy), dans les deux copies corrigées ; le benchmark et ses scores de modèles restent. Les autres sont gardées : TriviaQA, MATH Level 5, GPQA Diamond Biology et Chemistry, et les trois autres LAB-Bench. |
| Cinq journaux d'Epoch lus par Jérémy | **DeepSeek-R1-0528-Qwen3-8B sur OTIS (0,439) retiré** : ses réponses fausses sont presque toutes vides et le texte contient des symboles bruts du tokenizer. Claude Opus 5 sans effort indiqué (0,929) et effort faible (0,879) gardés. Claude Opus 5 max (0,939) reste écarté, en partie coupé par la limite de tokens. Claude Fable 5 effort élevé (0,833) : ses réponses vides sont des refus, donc le score reviendrait calculé sur les seules réponses données, entre 0,864 et 0,932 selon leur nombre, à relever dans le journal. |
| Branches Multiaxis | **Réunies** dans `refit-20261229`. Le code réuni relit le flagship et l'index publiés à l'identique (écart sous 1e-5) sur les données de leur ajustement. |
| Réajustement K=1 | **Fait** (R-hat 1,01, aucune divergence, variance du PIT 0,082, 90 % des intervalles couvrent 89,5 %). Corrélation de 0,998 avec l'index du 27 décembre. Détail dans `5_outputs/calibration_study/RAPPORT_20261222.md`. |
| Points de données encore ouverts | **Instruits à la source puis appliqués le 29 décembre au soir** (Jérémy : « applique-les »), voir §9. Claude Fable 5 effort élevé revient aussi sur GPQA Diamond : 20 réponses vides comptées par Jérémy, donc 165 justes sur 178 données, 0,927 au lieu de 0,833. |

## 1. Décisions à prendre

| N° | Question | Mon avis |
|---|---|---|
| 1 | Annuler la séparation de HELM Lite (n° 6 du premier audit) ? | Oui, la séparation repose sur une erreur (§2) |
| 2 | Corriger la vraisemblance du bruit partagé près de 0 et de 1 ? | Oui, avant tout nouvel ajustement (§3) |
| 3 | Corriger les 27 scores faux, en double ou mal rangés ? | Oui (§4) |
| 4 | Cinq scores HellaSwag et cinq OpenBookQA du rapport phi-1.5, notés selon une autre règle ? | HellaSwag : prendre la valeur normalisée publiée. OpenBookQA : retirer (§4) |
| 5 | Retirer les références humaines TriviaQA, MATH Level 5 (deux) et GPQA Diamond Biology et Chemistry (Domain Expert) ? | Oui (§5) |
| 6 | LAB-Bench : retirer LitQA2 et SeqQA (experts outillés, modèles sans outils) ? | Oui pour LitQA2, plutôt oui pour SeqQA (§5) |
| 7 | Garder The Agent Company (0,75, estimé) comme expert de l'axe 2 ? | À vous : tout l'axe 2 en dépend, 5 à 6 mois d'écart (§5) |
| 8 | Ajouter la référence humaine de Chess Puzzles ? | Oui, le niveau humain est à choisir (§5) |
| 9 | DeepSWE, jugé défectueux par Epoch : exclure ou garder ? | Exclure, comme CritPt v1, OSWorld et CL-bench (§6) |
| 10 | DrugDiscoveryBench compte les refus comme des échecs : corriger ou l'écrire comme exception ? | L'écrire : c'est le choix explicite des auteurs (§6) |
| 11 | Corriger les dates de sortie et les deux modèles devenus ouverts ? | Oui (§6) |
| 12 | Corriger README, tableau de bord et figures ? | Oui (§7) |

Ensuite seulement : un réajustement K=1 sur les données corrigées. Le K=4 peut attendre la prochaine mise à jour des données.

## 2. HELM Lite : une de mes corrections était fausse

Epoch renvoie à HELM Lite pour 80 scores MMLU, mais 77 de ces valeurs sont celles du tableau **complet** de Stanford (57 matières). Aucun des 46 scores que j'ai séparés n'est un score HELM Lite. La première vérification avait lu la description du lien, pas les nombres. Le flagship en place n'est pas touché : il n'a qu'une série MMLU. Les autres corrections du premier audit tiennent (Mistral Large 2407 reste seulement probable).

## 3. Modèle et code

**3.1. Les probabilités du bruit partagé ne somment pas toujours à 1 (`models/mirt.py`, `scaled_items_logp` ; `integrated_loo.py`, `cell_loglik`).** Mon erreur du 23 décembre. Quand un score suit une autre variante du même modèle, sa probabilité est lue au milieu d'une case et multipliée par la largeur de la case. Près de 0 ou de 1, c'est faux.

- Vérifié par un calcul indépendant : à N = 45, κ = 0,983 et score attendu 0,99, la somme va de 0,1 à 12 selon la taille du bruit. À score attendu 0,5 ou 0,9, elle vaut 1 à 2 % près. Le test existant ne couvrait pas les bords.
- Poids sur les vrais tirages : +4 points de log-vraisemblance en K=4 (surtout ARC-AGI-2 et OTIS), +18 en K=1 (dont 15 sur OTIS).
- Conséquences estimées sans réajuster : ECI-H des douze premiers déplacé de 0,7 point au plus ; κ trop élevé en K=1 (0,98, contre environ 0,85 à 0,90 une fois normalisé). **Ne pas interpréter κ d'ici là.**
- Correction : intégrer la Beta sur chaque case, et étendre le test à κ = 0,98 et aux scores attendus 0,01 et 0,99.

**3.2. BlueprintBench 2 (n° 7, « 0 ou moins »).** La censure au plancher ne s'applique qu'aux benchmarks à questions comptées. BlueprintBench 2 est continu : tel quel, le code ignorerait la décision sans le dire. Il faut une branche Beta aux trois endroits concernés, et une erreur si un score marqué n'est pas censuré.

**3.3. L'empreinte des données n'est pas comparée à la lecture d'une trace.** Une correction qui ne change que des valeurs passerait inaperçue. À vérifier au chargement. Refaire les sorties du flagship **avant** de joindre les branches.

**3.4. Dépassement numérique possible dans `floor_censored_logp`.** La formule prend pour référence la probabilité au plancher, qui peut être presque nulle. Pas atteint dans nos ajustements. Correction simple : prendre le maximum pour référence. Lu dans le code, exemple du vérificateur non rejoué.

**3.5. Benchmarks emboîtés comptés comme indépendants.** Les 112 questions de GPQA Diamond Biology et Chemistry sont aussi dans GPQA Main et dans GPQA Diamond. En chimie, 60 modèles ont les deux scores, corrélés à 0,985. OEIS Open avait été exclu pour ce motif. À tester en K=1 : retirer les sous-ensembles Diamond de RAND.

**3.6. Trois modèles ont des variantes sans niveau commun** (`nemotron-3-ultra`, `beam-1.0`, `hy4-preview`), car ils ne sont dans aucune lignée. Leurs variantes peuvent donc s'écarter sans raison.

**Contrôlé et juste** : le filtre du bruit (trois écritures d'accord à 1e-6 près, hors 3.4) ; la lecture des anciens ajustements avec leur propre constante, chaîne 24 comprise ; la calibration (variance du PIT 0,0804 en K=4 et 0,0828 en K=1) ; la règle à trois points pour τ.

## 4. Scores comparés à leurs sources

Environ 2 700 lignes comparées, presque toutes justes. Détail : [`tables/scores.csv`](tables/scores.csv).

**27 scores à corriger.** Relus à la source, sauf les deux de `text-davinci-002` (Lyptus).

| Modèle chez nous | Benchmark | Valeur | Correction |
|---|---|---|---|
| Nemotron-4 15B | MMLU | 0,587 | 0,642 (0,587 est son score BBH) |
| Baichuan-2-7B-Base | HellaSwag | 0,680 | 0,670 |
| Meta-Llama-3-8B-Instruct | MMLU | 0,688 | 0,668, modèle de base |
| Meta-Llama-3-70B-Instruct | MMLU | 0,793 | modèle de base |
| Baichuan-7B | PIQA | 0,762 | Baichuan-2-7B-Base |
| Command R et R+ 08-2024 | MMLU | 0,652 et 0,694 | versions de mars et avril 2024 |
| Mistral-7B-v0.1 | GSM8K | 0,544 | Mistral-7B-Instruct-v0.3 |
| Mistral-Nemo-Base | GSM8K, PIQA | 0,842 et 0,835 | version Instruct |
| gemma-2-9b | GSM8K, PIQA | 0,849 et 0,837 | gemma-2-9b-it |
| Phi-3-medium-128k | six benchmarks | | version 4k |
| Llama 3 8B et 70B | WinoGrande | 0,757 et 0,835 | Llama 3.1, base |
| Llama-3.1-405B-Instruct | WinoGrande | 0,822 | version de base, qui a déjà 0,852 |
| gpt-3.5-turbo-0613 | WinoGrande | 0,816 | retirer (copie de text-davinci-002) |
| text-davinci-002 | InterCode-CTF, NL2Bash | 0,219 et 0,605 | gpt-3.5-turbo (version 0125 déduite) |
| gpt-4o-2024-11-20 | The Agent Company | 0,167 | gpt-4o-2024-08-06 |
| gpt-4o-2024-11-20 | Lech Mazur Writing | 0,818 | version de mars 2025 |
| DeepSeek-V3.2-Exp (raisonnement) | CL-bench Life | 0,095 | DeepSeek V3.2 |

Effet probablement faible : ce sont surtout des modèles anciens, et leurs écarts au modèle sont plus petits que la moyenne (0,03 contre 0,05). Seul un réajustement le mesurerait.

**Probables** : `text-davinci-003` sur GSM8K (0,782) serait gpt-3.5-turbo-0613. `starcoder2-15b` sur MMLU (0,641) : l'article imprime la même valeur pour son HellaSwag, alors que ses deux autres notes MMLU sont vers 0,49. À retirer.

**PostTrainBench** : nos 25 scores sont ceux de la version **1.2**, pas 1.1. Valeurs justes ; nom, description et plancher (0,080 au lieu de 0,075) à corriger.

**Rapport phi-1.5** : cinq scores HellaSwag sont des exactitudes brutes, alors que les autres lignes contrôlées sont normalisées (phi-1.5 : 0,48 brut, 0,64 normalisé ; relu pour phi-1.5 et GPT-2 XL). Les cinq scores OpenBookQA du même rapport ont probablement le même défaut : LLaMA-7B y fait 28 contre 57 dans son propre article.

**Kimi K3.1 Pro sur CritPt v2** : 0,706 chez nous, 0,626 à l'effort maximal sur le tableau actuel. À rafraîchir.

## 5. Références humaines

Les 55 nombres sont justes, sauf deux estimations du projet recalculées en partie seulement. Le problème est ce qu'ils mesurent. Détail : [`tables/references_humaines.csv`](tables/references_humaines.csv).

- **TriviaQA, humain moyen (0,797)** : un annotateur, avec les documents sous les yeux, à qui l'on demandait de s'abstenir si la réponse n'y était pas. Les modèles répondent de mémoire.
- **MATH Level 5 (0,90 et 0,40)** : une personne chacun, 20 problèmes tirés de tous les niveaux.
- **LAB-Bench, expert (quatre scores)** : les humains avaient des outils, les modèles non. Les auteurs écrivent eux-mêmes que la comparaison n'est pas tout à fait équitable.
- **GPQA Diamond Biology et Chemistry, expert (0,831 pour les deux)** : valeur identique, sans origine indiquée par RAND.
- **GPQA Diamond, généraliste (0,219)** : une seule mesure entrée trois fois. En garder une.
- **FrontierMath, comité (0,35)** : c'est l'union de huit équipes ; l'équipe moyenne fait 19 %.
- **Manque : Chess Puzzles.** Cinq joueurs classés (1700 à 2400) : 75, 75, 50, 47 et 40 %, sur un échantillon un peu plus dur que l'ensemble.
- **« Commonsense & Factual Knowledge », généraliste** : repose seulement sur GSM8K et BlueprintBench 2, que vous aviez jugé pertinent le 6 novembre alors que GeoBench et VISTA ne l'étaient pas.

**Effet sur les dates de croisement** (placement refait à part, sans toucher aux fichiers) :

| Retrait | Niveau | Date actuelle | Sans ce score |
|---|---|---|---|
| TriviaQA | Axe 4, humain moyen | 2025-09 | 2026-02 |
| TriviaQA | Axe 4, généraliste | 2026-11 | 2027-11 |
| TriviaQA | Axe 4, comité de généralistes | 2027-06 | 2028-07 |
| TriviaQA | Axe 4, expert | 2029-03 | 2029-10 |
| MATH Level 5 | Axe 1, généraliste | 2023-10 | 2023-12 |
| LitQA2 et SeqQA, ou GPQA Diamond | Axe 1, expert et comité d'experts | 2025-06 et 2025-09 | un mois plus tôt |
| The Agent Company | Axe 2, tous les niveaux | 2025-08 à 2026-01 | 5 à 6 mois plus tard |

Dates recalculées sur un tirage sur dix : sur l'axe 4 elles s'écartent d'environ deux mois des dates publiées, donc un écart de cette taille n'y signifie rien.

**Axe 2, humain moyen.** Publié dépassé en août 2025. Or, sur EBR-bench, son seul score propre ici (0,527), le modèle lui prédit 0,06, et le premier modèle à l'atteindre date de septembre 2026. L'ordre imposé le place sous l'expert, calé surtout sur The Agent Company (15 modèles, aucun après septembre 2025, meilleur 0,524).

## 6. Benchmarks, dates, refus

- **DeepSWE v1.1** : [Epoch le juge « Flawed »](https://epoch.ai/benchmarks/deepswe/review), au moins 23 tâches sur 113 refusant des réponses justes. 69 scores, 70 % de son poids sur l'axe 1. Lech Mazur Writing a la même étiquette, mais pour des notes postérieures aux nôtres : il peut rester.
- **Modèles devenus ouverts** : Step-5-Preview (poids publics depuis le 20 septembre) et GLM-5.4 (23 décembre, dernier jour du délai de 30 jours).
- **Dates de sortie.** Détail : [`tables/dates.csv`](tables/dates.csv).

| Modèle | Chez nous | Source | Certitude |
|---|---|---|---|
| GLM-5.3-Flash | 2026-08-20 | 2026-08-26 | lu à la source |
| Beam 1.0 | 2026-10-05 | 2026-10-16 | lu (article de presse) |
| Qwen3-Coder-480B | 2025-07-31 | 2025-07-22 | lu à la source |
| Qwen1.5-32B | 2024-02-04 | 2024-04-02 | lu à la source |
| Qwen-7B | 2023-09-28 | 2023-08-03 | création du dépôt |
| Qwen3.5-9B et 4B | 2026-02-24 | 2026-03-02 | dépôt créé le 27 février, jour exact non lu |
| Inkling-Small | 2026-07-15 | 2026-07-30 | non relu |
| Qwen3.5-397B, Baichuan-7B | | +3 et environ +14 jours | probable |

- **Claude Haiku 4.5 `_xhigh` sur SWE-Bench Pro V2** : le modèle n'a pas de réglage d'effort. L'étiquette vient de Scale. À traiter comme les précédentes.
- **DrugDiscoveryBench** : les refus comptent 0, choix assumé des auteurs. Claude Opus 4.8 refuse 4 à 6 tâches sur 82 : 0,468 deviendrait environ 0,50.
- **Refus sur GPQA Diamond** : cinq traitements différents selon les scores. Le 0,817 de Claude Fable 5 à effort faible tient (0,815 par la méthode de repli d'Epoch). Quatre journaux restent à lire, seulement pour voir le motif d'arrêt (`stop_reason`) des réponses vides :
  - [Claude Fable 5, effort élevé](https://logs.epoch.ai/inspect-viewer/36231d6d/viewer.html?log_file=https%3A%2F%2Flogs.epoch.ai%2Finspect_ai_logs%2Fd23hYvSNGFo7rniLFyBWiu.eval) (0,833, écarté aujourd'hui)
  - [Claude Opus 5, effort maximal](https://logs.epoch.ai/inspect-viewer/36231d6d/viewer.html?log_file=https%3A%2F%2Flogs.epoch.ai%2Finspect_ai_logs%2FD3mtasTumfvjR4fjmnHWRy.eval) (0,939, écarté)
  - [Claude Opus 5, sans effort indiqué](https://logs.epoch.ai/inspect-viewer/36231d6d/viewer.html?log_file=https%3A%2F%2Flogs.epoch.ai%2Finspect_ai_logs%2FmLmUnBuX6DYKtb6x46GteM.eval) (0,929, gardé)
  - [Claude Opus 5, effort faible](https://logs.epoch.ai/inspect-viewer/36231d6d/viewer.html?log_file=https%3A%2F%2Flogs.epoch.ai%2Finspect_ai_logs%2FWfaJS4L7Xdz5ZBXgJMbRGb.eval) (0,879, gardé)
- **DeepSeek-R1-0528-Qwen3-8B sur OTIS** (0,439) : [journal](https://logs.epoch.ai/inspect-viewer/36231d6d/viewer.html?log_file=https%3A%2F%2Flogs.epoch.ai%2Finspect_ai_logs%2FLWbCXNGMXtjQYxyM2uoFMV.eval) à lire aussi, pour le même défaut de lecture que sur GPQA.

Aucun nombre de questions n'est contredit, et aucun score ne dépasse un plafond connu.

## 7. Textes et figures

1. **README, convergence.** Il décrit une famille continue de solutions et dit que leur petit nombre ne vient pas des départs. Notre rapport du 27 décembre dit l'inverse : trois états séparés, 3 500 à 5 300 pas pour passer de l'un à l'autre contre 2 000 gardés, et le poids du troisième état (environ 20 %) hérité des départs. Le retirer déplace les dates de 2,9 mois au plus. À écrire dans les limites.
2. **README, niveaux humains.** Il dit qu'un niveau n'est tracé que si ses propres scores le placent. 7 des 25 niveaux tracés n'en ont aucun : ils sont encadrés par deux autres. Le cas d'EBR-bench manque dans la liste des désaccords.
3. **Tableau de bord, figures par mode.** Les titres d'axes ne sont pas alignés sur ceux du flagship : dans le mode D, les axes 3 et 4 sont inversés et sans nom ; dans le mode B, l'axe 4 porte un nom qui ne lui convient qu'à moitié.
4. **« (n=0) »** après chaque niveau humain dans les figures : 53 fois dans le tableau de bord.
5. **Dates de l'axe 4** : pour deux niveaux, la barre à 50 % commence avant celle à 80 %. Prendre des quantiles.
6. **Axe 3, modèles sans raisonnement** : la courbe s'arrête en septembre 2023 (Falcon-180B) et repose sur HellaSwag, WinoGrande, PIQA et TriviaQA. Elle ne dit rien du visuel ni du cyber. À masquer ou à annoter.
7. **Chiffres périmés** : README ligne 5 (run du 2 décembre au lieu du 15), 16 benchmarks cyber au lieu de 17, `axis_names.json` (49 chaînes), `docs/cli.md` (15 chaînes, 1 Go), `docs/plots.md` (1 Go, chaînes {2, 4, 5}), `docs/model_math.md` §2.4 (ρ, κ, τ du K=1), commentaires de `excluded_benchmarks.txt`.

## 8. Ce qui n'a pas été vérifié

- Les journaux d'Epoch : le site refuse les outils automatiques.
- APEX-Agents (accès refusé), VPCT (site injoignable), FrontierCode 1.1, Fiction.LiveBench, GBAEval, 38 anciennes lignes d'EnigmaEval, GDPval, CyScenarioBench, les courbes de l'AISI, les fiches de Claude 2 et 3, les rapports Gemini 1.5 et Inflection-1.
- L'effet des corrections sur les capacités : il faudrait réajuster.

## 9. Points ouverts, instruits le 29 décembre au soir

**Tout est appliqué** aux données corrigées : 15 scores retirés, 2 ré-étiquetés, 8 valeurs changées, 10 dates, 2 modèles passés en ouverts, une référence humaine ajoutée. Contrôlé ligne à ligne, rien d'autre n'a bougé. DrugDiscoveryBench reste tel quel, avec l'exception écrite dans `docs/decisions.md` du pipeline. Périmètre de l'index K=1 : 4 833 scores, 865 modèles, 88 benchmarks. Les ajustements installés datent d'avant ces corrections.

Reste à juger par Jérémy : la référence humaine de Chess Puzzles mesure-t-elle bien l'axe 1 (Fluid Intelligence & Scientific Reasoning) ? Elle y est gardée en attendant.

Critère retenu : ce que dit la source, ou l'écart entre deux sources **sur les mêmes modèles**. Jamais l'écart entre un score et ce que le modèle en attend.

| Point | Ce que dit la source | Décision |
|---|---|---|
| OpenBookQA, rapport phi-1.5 (5 scores) | Autre règle de notation : 0,20 à 0,29 de moins que Llama 2 sur les quatre modèles communs (LLaMA-7B : 0,284 contre 0,572). Trois des cinq sont sous le hasard. | Retirer |
| OpenBookQA, rapport XGen (9 scores) | **Nouveau.** Même défaut, moins fort : 0,08 à 0,13 de moins sur les trois modèles communs (LLaMA-7B : 0,442 contre 0,572). | Retirer |
| HellaSwag, rapport phi-1.5 (5 scores) | Exactitude brute, 0,20 de moins que les autres sources sur les quatre modèles communs. L'ancien classement de Hugging Face publie la valeur normalisée des cinq modèles, avec 10 exemples au lieu de zéro (0,01 à 0,03 de plus sur les modèles contrôlés). | Remplacer par la valeur normalisée |
| `starcoder2-15b`, MMLU (0,641) | Coquille du rapport Qwen2.5-Coder : 64,1 est aussi son HellaSwag (tableau 14), et les deux autres variantes de MMLU du même tableau donnent 48,8 et 24,3. | Retirer |
| `text-davinci-003`, GSM8K (0,782) | La colonne « GPT-3.5 » du rapport Qwen est un modèle de dialogue (gpt-3.5-turbo-0613 d'après la seule note qui le nomme). Trois autres lignes donnent 0,506 à 0,571 pour text-davinci-003. | Attribuer à gpt-3.5-turbo-0613 ; text-davinci-003 reprend 0,571 |
| `Phi-3-medium-128k`, MMLU (0,779) | Le rapport Phi-4 décrit la version 4k (fenêtre glissante de 2 000 tokens, absente de la 128k). HELM évalue aussi la 4k. La fiche de la 128k donne 0,766. | Mettre 0,766 |
| Kimi K3.1 Pro, CritPt v2 (0,706) | Le tableau actuel donne 0,626 à l'effort maximal. C'est le seul écart parmi les modèles contrôlés sur ce tableau. | Mettre 0,626, effort maximal |
| Claude Haiku 4.5 `_xhigh`, SWE-Bench Pro V2 | La documentation d'Anthropic ne donne pas de réglage d'effort à Haiku 4.5. | Étiqueter « raisonnement, effort inconnu » |
| DrugDiscoveryBench, refus comptés 0 | Le rapport ne chiffre les refus que pour Claude Opus 4.8 : 4 à 6 tâches sur 82, soit 0,49 à 0,51 au lieu de 0,468. Rien pour les autres Claude. | Garder, écrire l'exception |
| Dix dates de sortie (§6) | Confirmées, y compris les trois qui ne l'étaient pas : Qwen3.5-397B le 16 février 2026, Qwen3.5-9B et 4B le 2 mars, Inkling-Small le 30 juillet. Baichuan-7B : dépôt créé le 13 juin 2023, annonce non lue. Aucune ne change l'ordre d'une lignée. | Corriger |
| Step-5-Preview et GLM-5.4 | Poids en ligne 2 jours et 30 jours après la sortie (18 septembre et 23 novembre). La règle des 30 jours les rend ouverts. | Passer en ouverts |
| Chess Puzzles, référence humaine | Cinq joueurs, 20 problèmes chacun. Les trois classés au-dessus de 2000 par la fédération américaine en réussissent 40 sur 60 (0,667), sur un échantillon un peu plus dur que l'ensemble (5,4 points de moins pour les modèles). En K=1, 0,667 correspond à 170 sur l'échelle ECI-H, contre 148 pour Domain Expert, qui repose sur 17 scores : l'ajout le relèverait d'environ un point (ordre de grandeur, non ajusté). | Ajouter en Domain Expert |

**Limite qui reste.** Les trois benchmarks de sens commun mélangent deux façons d'interroger : le rapport Phi-3 fait choisir une lettre, les rapports de 2020 à 2024 comparent la probabilité des réponses. Sur les mêmes modèles, l'écart va jusqu'à +0,25 sur ARC AI2 (Mistral 7B : 0,786 contre 0,549) et −0,20 sur WinoGrande (0,542 contre 0,742). Il touche des modèles de 2022 à 2024 et l'axe 4. Je ne propose pas de correction : la plupart des modèles récents sont interrogés de la première façon, et aucune conversion n'est publiée.

**Non tranché.** Le rapport XGen écrit « StableLM-alpha-7B » sans dire s'il s'agit du modèle de base ou de la version ajustée, sous laquelle Epoch range ses cinq scores. Les valeurs publiées ailleurs ne permettent pas de les distinguer. Gardé tel quel.

**Avant un réajustement K=4**, il reste aussi à coder la décision « 0 ou moins » de BlueprintBench 2 (§3.2), la comparaison des données à la lecture d'une trace (§3.3) et la protection numérique du plancher (§3.4). Le retrait des sous-ensembles de GPQA (§3.5) se teste en K=1.
