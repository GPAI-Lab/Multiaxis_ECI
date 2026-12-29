# Contrôle des scores du flagship (données du 15 décembre), 27 décembre 2026

Trois agents ont exploré les 6 197 scores de l'ajustement : un depuis les moins probables, un par groupes de scores, un sur les résultats eux-mêmes. **Validé par Jérémy le 27 décembre au soir et corrigé pour la prochaine version des données : nᵒˢ 1 à 6** (les dix erreurs confirmées, les nombres de questions, HELM Lite). L'ajustement actuel n'est pas touché. **Tranchés le 28 décembre : nᵒˢ 7 à 11** (section D).

Les corrections sont sur deux branches `score-audit-20261227`, commitées le 28 décembre, pas encore réunies avec le nouveau bruit : `../benchmark-data-pipeline-audit1227` (scores) et `../Multiaxis_ECI-audit1227` (nombres de questions, `MMLU (HELM Lite)` à part ; MBF garde une seule série MMLU).

- `scores_checked.csv` : 112 scores contrôlés un par un (verdict, preuve, source, action). Verdicts : 11 erreurs confirmées, 13 probables, 16 incertains, 15 déjà traités, 57 authentiques.
- `patterns_checked.csv` : 12 motifs contrôlés par groupes.
- `scripts/scores_with_probability.py` : la probabilité de chaque score, le score lui-même mis de côté.
- `findings/` : scripts et tables des constats sur les capacités.

« Recoupé » : revérifié une seconde fois, à la source ou sur les tables.

## A. Corrections sûres, à valider

| # | Scores | Preuve | Action |
|---|---|---|---|
| 1 | Qwen-1.8B et Qwen-7B sur MMLU (0,282 et 0,450) | Tableau 2 de https://arxiv.org/html/2309.16609 : ce sont les scores BBH. Recoupé. | 0,446 et 0,582 |
| 2 | GPT-5.2 sur GDPval (0,709), étiqueté « sans raisonnement » | https://openai.com/index/introducing-gpt-5-2/ : 70,9 % pour GPT-5.2 Thinking, effort « heavy », le maximum de ChatGPT Pro. Recoupé. | Étiquette `_xhigh` |
| 3 | Nombre de questions de MMLU Biology (536) et MMLU Chemistry (230), 77 scores RAND | 34 des 37 scores de biologie tombent sur des multiples de 1/310, les 40 de chimie sur des multiples de 1/100. Recoupé. Sous-ensemble déduit : biologie + virologie de niveau universitaire (144 + 166) et chimie universitaire (100). | 310 et 100 |
| 4 | GPT-4 (0613), Llama 4 Scout et Llama 3 70B sur GPQA Main Biology et MMLU Biology, 6 scores RAND | Impossibles avec 78 ou 310 questions, possibles avec 183 ou 100, les nombres de la chimie. Recoupé. L'interversion est une déduction ; la bonne valeur est inconnue. | Retirer |

## B. À trancher

| # | Scores | Ce qu'on sait | Recommandation |
|---|---|---|---|
| 5 | DeepSeek-R1-0528-Qwen3-8B sur GPQA Diamond | 0,093 brut, le hasard étant à 0,25 ; le développeur annonce 61,1 %. Ces scores très sous le hasard avaient été laissés le 17 novembre. | Retirer |
| 6 | MMLU, 39 scores HELM Lite sur 181 | HELM Lite ne pose que 5 matières sur 57, soit 514 questions et non 14 042. Vérifié dans les données du classement. | Benchmark à part |
| 7 | BlueprintBench 2, 4 scores à zéro | Epoch coupe à 0 après une remise à l'échelle ; le modèle y lit un vrai zéro. | Les lire « à 0 ou en dessous » |
| 8 | Humains « High School Top Performer » à 0,898 sur MMLU Biology et Chemistry | Si ces questions sont de niveau universitaire (n° 3), ce niveau humain ne leur correspond plus. Ces deux lignes servent au placement sur l'axe 1. | Mesurer l'effet, puis décider |
| 9 | Qwen3-235B-A22B-Instruct-2507 sur MMLU-Pro (0,661, Kaggle) | Le développeur annonce 83,0 ; deux autres scores Kaggle d'un modèle Qwen ont déjà été retirés pour la même raison. | Retirer |
| 10 | GBAEval : MiniMax M2.7, GLM-5.1, Gemini 3.1 Pro | Exécutions qui semblaient ratées ou vides (0 jeton pour Gemini). Vous aviez gardé GBAEval le 2 octobre, sans ce détail. | ~~Retirer ces trois~~ Garder (vérifié le 28 décembre, section D) |
| 11 | RAND : Mistral Large 2407 (MMLU Pro Chemistry), Mistral-7B v0.1 (5 scores), Claude 3 Sonnet (GPQA chimie, 2 scores) ; PaLM 540B sur ARC AI2 | Indices sans preuve à la source. | Laisser tant que ce n'est pas vérifié |

## C. Journaux d'Epoch

**Lu par Jérémy le 27 décembre au soir**

- [claude-fable-5, effort faible, GPQA Diamond (0,788)](https://logs.epoch.ai/inspect-viewer/36231d6d/viewer.html?log_file=https%3A%2F%2Flogs.epoch.ai%2Finspect_ai_logs%2FU5PsUdX2ak4kJ2hgnQkWnX.eval) : **7 réponses vides** sur 198 questions, comptées fausses. Leur motif d'arrêt est `content_filter` (relevé par Jérémy le 28 décembre) : ce sont bien des refus. Sans elles, 156 sur 191, soit 0,817. Même valeur par un autre chemin : à l'effort maximal, 21 questions refusées par le filtre, dont 16 réussies par le modèle de repli (0,859 devient 0,939) ; à ce taux, 7 questions en rapportent 5,3, soit 0,815. L'écart au score attendu (0,93) se réduit d'un cinquième environ.

**Impossibles à ouvrir : les quatre journaux FrontierMath de Qwen.** Les fichiers d'Epoch les rangent dans un stockage privé (`epoch-benchmarks-staging-private`), comme les 91 exécutions de FrontierMath Tiers 1-3 v2 ; ceux de GPQA Diamond et d'OTIS sont dans un stockage public. Restent les scores publiés, sur 285 questions :

| Modèle | Avec raisonnement | Sans | Écart en erreurs types |
|---|---|---|---|
| qwen3.5-flash | 0,095 | 0,182 | −3,0 |
| qwen3.6-flash | 0,172 | 0,225 | −1,6 |
| qwen3.6-35b-a3b | 0,175 | 0,204 | −0,9 |
| qwen3.5-397b-a17b | 0,295 | 0,312 | −0,5 |

Seul le premier dépasse le bruit. La règle `qwen-thinking` du pipeline (réponses coupées à 30 000 jetons, vérifié sur OTIS pour deux modèles) ne couvre pas FrontierMath.

**Tranché par Jérémy le 27 décembre au soir**

- claude-fable-5 à effort faible : corrigé à 0,817 pour la prochaine version des données (branches `score-audit-20261227`). Le journal montre `content_filter`, donc des refus : la correction tient.
- Les quatre exécutions de Qwen restent. Pas de retrait sans une règle générale qui ne s'appuie pas sur l'écart constaté, et aucune n'est possible aujourd'hui : la limite de 30 000 jetons n'est vérifiée que sur OTIS, les journaux FrontierMath sont privés et les fichiers d'Epoch ne donnent pas le nombre de jetons de ces exécutions.

**Lus par Jérémy le 28 décembre** (journaux publics)

- [deepseek-r1-0528-qwen3-8b, GPQA Diamond](https://logs.epoch.ai/inspect-viewer/36231d6d/viewer.html?log_file=https%3A%2F%2Flogs.epoch.ai%2Finspect_ai_logs%2FdszRh7ELyCEukWnwYnUxMp.eval) : le texte sort avec les symboles bruts du découpage en jetons (`ANSWER:ĠA`). La réponse est bonne, mais probablement mal lue. Le score reste retiré, et la cause est trouvée.
- [gemini-2.5-pro-preview-05-06, GPQA Diamond (0,667 contre 0,84 pour ses voisins)](https://logs.epoch.ai/inspect-viewer/36231d6d/viewer.html?log_file=https%3A%2F%2Flogs.epoch.ai%2Finspect_ai_logs%2FTT66gGiVoeYLGQMCESPrEG.eval) : les réponses fausses le sont vraiment. Le score reste.

**Encore à lire**

- [deepseek-r1-0528-qwen3-8b, OTIS Mock AIME (0,439)](https://logs.epoch.ai/inspect-viewer/36231d6d/viewer.html?log_file=https%3A%2F%2Flogs.epoch.ai%2Finspect_ai_logs%2FLWbCXNGMXtjQYxyM2uoFMV.eval) : lancé 15 secondes après l'exécution fautive de GPQA, donc peut-être le même défaut. Score gardé en attendant.

## D. Tranché par Jérémy le 28 décembre

- **N° 7, BlueprintBench 2 : lire les zéros « à 0 ou en dessous ».** Epoch publie (brut − 0,539) / 0,461, coupé à 0 ; 0,539 est le score du hasard. Les quatre zéros de l'ajustement valent en brut 0,170 (Grok 4.20), 0,367 (Claude Haiku 4.5), 0,477 (Grok 4.3) et 0,534 (Gemini 3 Flash). À appliquer à la prochaine version des données : remettre le benchmark sur son échelle brute, avec 0,539 comme niveau du hasard, et laisser la censure au plancher faire le reste. Pas encore codé.
- **N° 8, niveau « lycéen » sur MMLU Biology et Chemistry : inchangé.** Les questions mêlaient lycée et licence, et 0,898 convenait à un très bon lycéen (Jérémy).
- **N° 9, Qwen3-235B-A22B-Instruct-2507 sur MMLU-Pro (Kaggle) : retiré, au titre d'une règle.** Un score relancé par Kaggle est retiré quand il est plus de 10 points sous le score publié du même modèle sur le même benchmark. La règle ne regarde pas notre modèle. Appliquée aux 36 modèles du tableau Kaggle qui ont un score publié (fiche du développeur ou classement TIGER-Lab), elle ne retire que les deux Qwen3 de juillet 2025 : −26,1 points pour Thinking (déjà retiré le 2 octobre) et −16,9 pour Instruct (0,661 contre 0,830). Le suivant est o1-mini, à −8,3 ; la médiane des autres est −0,8. Le score MMLU d'Instruct (0,889) reste.
- **N° 10, GBAEval : les trois scores restent.** Vérifié sur les données publiques :
  - *Gemini 3.1 Pro* : l'exécution est réelle. Son dépôt (https://github.com/mechanize-work/gba-eval-attempt-gemini-pro) compte 76 commits, des sauvegardes jusqu'à 19 h 50, un émulateur en Rust et une transcription qui finit sur « 24 hours reached ». Les 0 heure et 0 jeton du fichier sont des champs non remplis (Grok 4.5 a aussi 0 jeton, avec 0,654).
  - *MiniMax M2.7 et GLM-5.1* : 24 h chacun, aucune version qui compile (« Build failed », 0 sauvegarde notée). C'est un échec à la tâche, que le benchmark compte 0. GLM-5.1 n'a que 5,7 millions de jetons, contre 60 millions à 2,4 milliards pour les autres exécutions du même outil (goose) : une panne est possible, mais ni dépôt ni transcription ne sont publiés pour ces deux modèles. Sans preuve, pas de retrait.

- **N° 11, scores RAND et PaLM** (chaque indice revérifié à la source avant d'appliquer) :
  - *Claude 3 Sonnet, GPQA Main et Diamond Chemistry* : **retirés**. Les 93 questions Diamond font partie des 183 de Main ; 41 et 45 bonnes réponses en laissent 4 sur les 90 autres, où le hasard en donne 22. L'un des deux scores est faux, sans qu'on sache lequel.
  - *Mistral Large 2407, MMLU Pro Chemistry* : **retiré**. 83,4 en chimie et 83,3 en biologie, contre 63,1 et 82,7 chez TIGER-Lab ; c'est le seul modèle de RAND aussi bon en chimie qu'en biologie. Probable, pas prouvé : la chimie de RAND dépasse aussi celle de TIGER-Lab pour d'autres modèles, jusqu'à 16,8 points.
  - *Mistral 7B v0.1, 5 scores* : gardés. Ils sont sous le hasard ou tout près, et le modèle lit les premiers « au hasard ou en dessous ».
  - *PaLM 540B, ARC AI2 (0,852)* : **gardé, l'audit se trompait**. L'article d'origine (https://arxiv.org/abs/2203.11171, tableau 3) donne 85,2 pour une seule réponse avec raisonnement et 88,7 avec vote. Le 0,601 est un score à un exemple, sans raisonnement ; le pipeline garde le meilleur réglage de chaque modèle.

## Écart déjà présent entre l'ajustement et les données à jour

Le pipeline a été corrigé les 22 et 23 décembre, après la synchronisation utilisée par le flagship. Entre les deux tables (6 294 et 6 212 scores), 100 scores ont disparu ou changé de nom, 18 sont nouveaux et 88 ont changé de valeur, surtout SimpleQA Verified (score Kaggle retiré), CL-bench (exclu), METR et FrontierCode. Les 25 scores confirmés ou probables ci-dessus sont encore dans la version à jour.
