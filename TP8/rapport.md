# Compte Rendu — TP8 : Recommandation de films
**Cours :** CSC 8607 — Introduction au Deep Learning  
**Auteur :** Youssef DHOUIB

---

## Exercice 0 : Mise en place

> **Note :** Dans `tp8_env.sh`, j'ai remplacé l'activation par `mamba activate deeplearning`.

### Output du job (`logs/tp8-ex0-63173.out`)

![Exercice 0](ex0.png)

### Question 0.1

- **Les versions de torch, faiss et numpy, le GPU utilisé, et le résultat du test de FAISS (sortie de ex0.sh).**

    ```text
    python       3.10.21
    torch        2.14.0+cu130 | CUDA 13.0
    numpy        2.2.6
    faiss        1.14.3 | GPU : False
    tensorboard  2.20.0
    GPU          NVIDIA L4 | 23.7 Go
    CPU du job   4 | OMP_NUM_THREADS = 4
    ratings.dat  OK (/mnt/hdd/homes/jromero/tp8/ml-1m/ratings.dat)
    movies.dat   OK (/mnt/hdd/homes/jromero/tp8/ml-1m/movies.dat)
    users.dat    OK (/mnt/hdd/homes/jromero/tp8/ml-1m/users.dat)
    FAISS : top-10 identique à torch.topk pour 1.000 des requêtes (12.0 ms pour 1 000 requêtes)
    ```

    On utilise torch **2.14.0** (CUDA 13.0), faiss **1.14.3** (version CPU) et numpy **2.2.6**. Le job a été placé sur un **NVIDIA L4** avec **23.7 Go** de mémoire, et dispose de **4 CPU** (`OMP_NUM_THREADS = 4`). Les trois fichiers bruts de MovieLens-1M sont bien trouvés.

    Le test de FAISS donne des top-10 identiques à `torch.topk` pour **1.000** des requêtes, soit 100 %, en **12.0 ms** pour 1 000 requêtes : FAISS et PyTorch cohabitent dans le même processus sans conflit OpenMP, et l'index exact `IndexFlatIP` retrouve exactement les mêmes voisins que le produit scalaire calculé par PyTorch.

---

## Exercice 1 : Préparer MovieLens-1M

### Output du job (`logs/tp8-ex1-63190.out`)

![Exercice 1](ex1.png)

### Question 1.1

- **Statistiques du jeu (journal de ex1.sh) : utilisateurs, films, interactions, densité, interactions par utilisateur (minimum, médiane, maximum), part des interactions captée par les 20 % de films les plus vus. Qu’en déduisez-vous sur la difficulté de battre la popularité ?**

    | Statistique | Valeur |
    | :--- | :--- |
    | Utilisateurs | 6 040 |
    | Films | 3 706 |
    | Interactions | 1 000 209 |
    | Densité | 0.0447 |
    | Interactions par utilisateur (min / médiane / max) | 20 / 96 / 2 314 |
    | Part captée par les 20 % de films les plus vus | 0.652 |

    La matrice utilisateurs × films est **très creuse** : seules **4.47 %** des cases sont remplies ($\text{densité} = \frac{n}{U \times I}$). L'activité est aussi très inégale entre utilisateurs : de 20 à 2 314 interactions, pour une médiane de 96.

    Surtout, **les 20 % de films les plus vus captent 65.2 % des interactions** : c'est la longue traîne. Le film de test d'un utilisateur a donc de fortes chances d'être un film populaire, et recommander à tout le monde les films les plus vus donne déjà bien plus de bonnes réponses que le hasard, sans aucune personnalisation.

    -> La popularité est une baseline difficile à battre : un modèle appris doit trouver, en plus de la popularité, ce qui est propre à chaque utilisateur, avec très peu de données pour les films de la traîne.

### Question 1.2

- **Quelle part des interactions consécutives d’un même utilisateur ont exactement la même date ? Pour quelle part des utilisateurs les deux derniers films sont-ils ex aequo ? Que signifie alors « le dernier film vu » ? Pourquoi faut-il un départage déterministe, et quel effet ces ex aequo auront-ils sur un modèle séquentiel (exercice 5) ?**

    **53.2 % des interactions consécutives** d'un même utilisateur ont exactement la même seconde, et les deux derniers films sont ex aequo pour **42.1 % des utilisateurs**.

    **Que signifie « le dernier film vu » ?** : la date de MovieLens est celle de la **note** sur le site, pas celle du visionnage. Un utilisateur note souvent plusieurs films à la suite, dans une même session. Le « dernier film vu » est donc en réalité le dernier film noté, et en cas d'ex aequo, c'est celui qui a le plus grand identifiant, car on départage par film.

    **Pourquoi un départage déterministe ?** : sans lui, l'ordre des films ex aequo dépendrait de l'ordre du fichier ou de l'algorithme de tri. La cible de validation et de test pourrait changer d'une exécution à l'autre, et les modèles ne seraient plus évalués sur le même découpage. Avec le tri `(utilisateur, date, film)`, l'ordre est unique, car un utilisateur ne note qu'une fois un film : le découpage est reproductible et identique pour tous les modèles.

    **Effet sur un modèle séquentiel** : à l'intérieur d'un groupe ex aequo, l'ordre est celui des identifiants, pas un vrai ordre de visionnage. Avec plus de la moitié des transitions à la même seconde, SASRec apprend une grande partie de ses transitions « film précédent → film suivant » sur un ordre artificiel. Et pour 42.1 % des utilisateurs, savoir lequel des deux derniers films est la cible n'a pas de sens temporel. Cela limite le gain qu'on peut attendre de l'ordre des séquences.

    NB : les identifiants de MovieLens suivent à peu près l'ordre d'ajout des films au catalogue, donc cet ordre artificiel n'est pas complètement aléatoire, et un modèle séquentiel pourrait en tirer un signal qui n'existe pas en production.

### Question 1.3

- **On garde toutes les notes, même 1 étoile. Comparez avec les statistiques de data_r4 (seuil ≥ 4). Que change un seuil sur la définition d’un « positif » ? Sur ce que mesure l’évaluation ? Argumentez votre choix.**

    | Statistique | Toutes les notes | Notes ≥ 4 (`data_r4`) |
    | :--- | :--- | :--- |
    | Utilisateurs | 6 040 | 6 038 |
    | Films | 3 706 | 3 533 |
    | Interactions | 1 000 209 | 575 281 |
    | Densité | 0.0447 | 0.0270 |
    | Interactions par utilisateur (min / médiane / max) | 20 / 96 / 2 314 | 1 / 58 / 1 435 |
    | Part captée par les 20 % de films les plus vus | 0.652 | 0.728 |
    | Même seconde / deux derniers ex aequo | 0.532 / 0.421 | 0.430 / 0.315 |
    | Utilisateurs de validation / de test | 6 040 / 6 040 | 6 035 / 6 035 |

    Avec le seuil, on ne garde que **57.5 % des interactions** : la densité passe de 0.0447 à **0.0270** et la médiane de 96 à 58 interactions par utilisateur. 173 films et 2 utilisateurs disparaissent, et le minimum tombe à 1 : 3 utilisateurs ont moins de 3 films et n'ont plus de cible de validation ni de test. La concentration augmente aussi (**0.728** contre 0.652) : les films populaires sont aussi les mieux notés, donc le seuil renforce le poids de la popularité.

    **Définition d'un « positif »** : sans seuil, un positif signifie « a vu (et noté) ce film » ; avec le seuil ≥ 4, il signifie « a aimé ce film ». Le seuil transforme une mesure de **consommation** en une mesure de **satisfaction**, mais les films notés 1 à 3 ne deviennent pas des négatifs : ils disparaissent, comme les films jamais vus.

    **Ce que mesure l'évaluation** : sans seuil, on mesure la capacité à prédire **le prochain film que l'utilisateur va regarder**, même s'il ne l'aime pas. Avec le seuil, on mesure la capacité à prédire **le prochain film qu'il va aimer**, et la cible de test change, puisque le « dernier film » est alors le dernier film bien noté.

    **Notre choix** : on garde toutes les notes. C'est le cadre des retours implicites, celui d'une plateforme réelle, qui observe des visionnages et des clics, pas des notes. Un film noté a bien été choisi et regardé, ce qui dit déjà beaucoup des goûts de l'utilisateur. On garde aussi 74 % de données en plus, tous les utilisateurs dans l'évaluation, et des séquences complètes pour SASRec, sans trous dans l'ordre des visionnages.

    -> Un seuil change la question posée au modèle : on prédit ici ce que l'utilisateur va regarder, et pas seulement ce qu'il va aimer.

---

## Exercice 2 : Évaluer correctement, et la baseline popularité

> **Note :** Dans `common.py`, les trous du modèle `TwoTower` sont complétés à l'exercice 3.

### Output du job (`logs/tp8-ex2-63341.out`) et de `results_baselines.csv`

![Exercice 2_1](ex2_1.png)

![Exercice 2_2](ex2_2.png)

### Question 2.1

- **Recall@10, NDCG@10, Recall@20 et NDCG@20 de la popularité, sur tout le catalogue.**

    | Modèle | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 |
    | :--- | :--- | :--- | :--- | :--- |
    | Popularité | 0.0353 | 0.0173 | 0.0636 | 0.0244 |

    En recommandant à tout le monde les films les plus vus à l'entraînement, sans aucune personnalisation, le film de test est dans le top-10 pour **3.53 % des utilisateurs**, et dans le top-20 pour 6.36 %. Avec un seul film pertinent, $\text{NDCG@}k = \frac{1}{\log_2(r+1)}$ si $r \le k$ : il récompense aussi la position du film dans la liste, d'où des valeurs plus faibles que le Recall.

### Question 2.2

- **HR@10 de la popularité avec 100 négatifs échantillonnés (HR@10_s100). Comparez avec le Recall@10 sur tout le catalogue et expliquez l’écart à l’aide de la courbe du cours (« Le piège des 100 négatifs échantillonnés »).**

    On obtient **HR@10_s100 = 0.4363**, contre **Recall@10 = 0.0353** sur tout le catalogue, soit environ 12 fois plus.

    Avec 100 négatifs, le film de test n'est plus classé contre les quelque 3 600 films non vus, mais contre 100 films tirés uniformément. Pour un film de rang réel $r$ sur $N$ candidats, le nombre moyen de négatifs tirés au-dessus de lui est $100 \cdot \frac{r-1}{N-1}$ : environ 5 pour $r = 200$, ce qui reste sous la barre des 10. C'est la courbe du cours : un film classé 200ᵉ compte comme un succès au Hit@10 avec une probabilité de 0.96, alors qu'il n'en est jamais un sur tout le catalogue.

    La popularité en profite beaucoup : le film de test est souvent assez populaire pour être classé dans les premières centaines, et les négatifs tirés au hasard sont surtout des films de la traîne, que la popularité place tout en bas.

    -> Les métriques sur 100 négatifs gonflent les scores et peuvent inverser le classement de deux modèles (Krichene et Rendle, 2020) : on classe toujours tout le catalogue.

### Question 2.3

- **Popularité sans retirer les films déjà vus (--no-filter) : que se passe-t-il, et pourquoi ?**

    Le Recall@10 passe de **0.0353** à **0.0164**, et le NDCG@10 de 0.0173 à 0.0085 : la précision est divisée par plus de deux.

    La popularité donne la même liste à tout le monde, et les films en tête sont justement ceux que beaucoup d'utilisateurs ont déjà notés. Sans filtre, ces films déjà vus restent en haut du classement et repoussent le film de test vers le bas. Or, le film de test ne peut pas être un film déjà vu, puisqu'un utilisateur ne note qu'une fois un film : ces places sont perdues.

    -> Il faut toujours retirer les déjà vus : sinon, l'évaluation pénalise le modèle pour des recommandations qui n'ont aucun intérêt pour l'utilisateur.

### Question 2.4

- **Modèle constant avec les ex aequo comptés contre le modèle, puis ignorés (--ties optimistic). Expliquez les deux valeurs. Quel modèle réel peut produire beaucoup d’ex aequo ?**

    | Ex aequo | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 |
    | :--- | :--- | :--- | :--- | :--- |
    | Comptés contre le modèle (`pessimistic`) | 0.0 | 0.0 | 0.0 | 0.0 |
    | Ignorés (`optimistic`) | 1.0 | 1.0 | 1.0 | 1.0 |

    Le modèle constant donne le même score à tous les films, donc la cible est ex aequo avec tous les films non vus.

    *   **Pessimiste : 0.0.** Chaque ex aequo compte comme un film mieux classé (`scores >= t`) : la cible est classée dernière, derrière tous les films non vus, et n'est jamais dans le top-$k$.
    *   **Optimiste : 1.0.** On ne compte que les films strictement mieux classés (`scores > t`) : aucun, donc la cible est classée première pour tous les utilisateurs. Un modèle qui n'a rien appris obtient un score parfait.

    Un modèle réel peut produire beaucoup d'ex aequo quand il **s'effondre** (tous les vecteurs dans la même direction, donc le même score pour tous les films), quand sa sortie **sature** (une sigmoïde à 1.0 en précision réduite), ou quand ses scores sont **creux**, comme un modèle de voisinage ou EASE, qui donnent un score nul à tous les films sans co-occurrence avec l'historique de l'utilisateur.

    -> On compte les ex aequo contre le modèle : c'est la seule convention qui ne récompense pas un modèle dégénéré.

### Question 2.5

- **Popularité moyenne, couverture et ΔGAP de la popularité : vous les comparerez à ceux des modèles appris.**

    | Modèle | `avg_pop` | `coverage` | `pct_popular` | ΔGAP niche | ΔGAP divers | ΔGAP blockbuster | `R@20_tail` |
    | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
    | Popularité | 0.4163 | 0.0534 | 1.0 | 2.8355 | 1.6637 | 1.0338 | 0.0 |

    **Popularité moyenne** : les films recommandés ont été vus en moyenne par **41.6 % des utilisateurs** ($\pi(i)$ = interactions de $i$ / nombre d'utilisateurs).

    **Couverture** : seuls **5.34 % du catalogue**, soit environ 198 films sur 3 706, apparaissent dans au moins une liste. La liste est la même pour tout le monde : seuls les films déjà vus, retirés, font glisser d'autres films populaires dans le top-10 des utilisateurs qui ont déjà vu les premiers. Tous les films recommandés font partie des 20 % les plus vus (`pct_popular` = **1.0**), donc un film de test hors de ces 20 % n'est jamais retrouvé (`R@20_tail` = **0.0**).

    **ΔGAP** : $\Delta\text{GAP} = \frac{\text{GAP}_{\text{reco}} - \text{GAP}_{\text{profil}}}{\text{GAP}_{\text{profil}}}$ mesure de combien les recommandations sont plus populaires que le profil de l'utilisateur. Il vaut **2.8355** pour les utilisateurs de niche, 1.6637 pour les divers et 1.0338 pour les blockbusters : les recommandations sont presque 4 fois plus populaires que le profil des utilisateurs de niche, et 2 fois plus pour les blockbusters. Les utilisateurs de niche, dont le profil est le moins populaire, sont les plus mal servis.

    -> La popularité est le cas extrême du biais de popularité : ces valeurs servent de référence pour les modèles appris.

---

## Exercice 3 : Two-Tower, négatifs in-batch et FAISS

> **Note :** Comme `train.py` est complété en deux temps (exercices 3 et 4), j'ai nommé cette version `train_ex3.py`, et `ex3.sh` l'appelle. Dans `losses.py`, seule `softmax_in_batch` est complétée à cet exercice.

### Output du test de la perte

![Exercice 3_1](ex3_1.png)

### Question 3.1

- **Résultats du test de la perte (étape 1). Expliquez les cinq valeurs. Pourquoi « vecteurs indépendants » est-elle au-dessus de $\log B$ ?**

    Avec $B = 512$, $\tau = 0.1$ et $D = 64$, le logit du positif vaut au plus $1/\tau = 10$. Deux vecteurs aléatoires en dimension 64 ont un cosinus d'écart-type $1/\sqrt{D}$, donc un logit d'écart-type $\sigma = \frac{1}{\tau\sqrt{D}} = 1.25$.

    *   **Utilisateur = film : 0.0492.** Le positif a un cosinus de 1, soit un logit de 10, et les 511 négatifs ont des logits autour de 0. Le positif domine le softmax et la perte est presque nulle : $\log\left(1 + 511 \cdot e^{\sigma^2/2} \cdot e^{-10}\right) \approx 0.05$.
    *   **Vecteurs indépendants : 6.9315.** Le positif n'est pas plus proche que les négatifs : on est au niveau du hasard, mais au-dessus de $\log B = 6.2383$.
    *   **Tous égaux : 6.2383.** Tous les logits sont égaux, donc le softmax est uniforme sur les 512 colonnes : la perte vaut exactement $\log B$. C'est l'effondrement (*collapse*) : tous les utilisateurs et tous les films au même point.
    *   **Un film deux fois : 0.0.** Les deux lignes ont le même film 7 : le masque `same & ~eye` retire de chaque ligne l'autre exemplaire, qui serait un faux négatif. Il ne reste que le positif, d'où une perte nulle. Sans le masque, les deux logits seraient égaux et la perte vaudrait $\log 2$.
    *   **logQ uniforme : 0.0492.** On retire la même constante $\log(1/I)$ à toutes les colonnes, ce qui ne change pas le softmax : on retrouve la valeur « utilisateur = film ». La correction logQ n'agit que par les écarts de fréquence entre films.

    **Pourquoi au-dessus de $\log B$ ?** : $\log B$ n'est atteint que si tous les logits sont égaux. Ici, ils sont dispersés : la perte vaut $-s_{\text{pos}} + \log \sum_j e^{s_j}$, et le log-sum-exp est tiré vers le haut par les plus grands négatifs, alors que le positif a un logit typique, autour de 0. En moyenne, $\log \sum_j e^{s_j} \approx \log B + \sigma^2/2 = 6.24 + 0.78$, proche de la valeur mesurée.

    -> Des scores aléatoires font pire que des scores constants : la perte ne descend sous $\log B$ que si le positif est mieux noté que les négatifs.

### Output du job (`logs/tp8-ex3-63345.out`) et de `results_tt.csv`

![Exercice 3_2](ex3_2.png)

![Exercice 3_3](ex3_3.png)

![Exercice 3_4](ex3_4.png)

### Question 3.2

- **Tableau des quatre runs de ex3.sh : Recall@10, NDCG@10, HR@10_s100, popularité moyenne, couverture, ΔGAP par groupe, meilleure époque, durée. Ajoutez la popularité de l’exercice 2. Insérez les courbes TensorBoard du NDCG@10 de validation.**

    | Run | Recall@10 | NDCG@10 | HR@10_s100 | `avg_pop` | `coverage` | ΔGAP N | ΔGAP D | ΔGAP B | Époque | Durée (min) |
    | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
    | Popularité | 0.0353 | 0.0173 | 0.4363 | 0.4163 | 0.0534 | 2.8355 | 1.6637 | 1.0338 | — | — |
    | `sm` | 0.0434 | 0.0204 | 0.5205 | 0.0493 | 0.9957 | -0.8794 | -0.7393 | -0.4652 | 5 | 0.43 |
    | `sm-logq` | 0.0790 | 0.0394 | 0.7008 | 0.1948 | 0.5626 | 0.1339 | 0.2549 | 0.2732 | 16 | 0.47 |
    | `sm-logq-feat` | **0.0823** | **0.0409** | 0.6944 | 0.1927 | 0.5820 | 0.1411 | 0.2396 | 0.2523 | 20 | 0.76 |
    | `sm-logq-t05` | 0.0775 | 0.0375 | 0.6656 | 0.1814 | 0.6603 | 0.0470 | 0.1658 | 0.1964 | 18 | 0.47 |

    ![Exercice 3_5](ex3_5.png)

    ![Exercice 3_6](ex3_6.png)

    ![Exercice 3_7](ex3_7.png)

    Courbes de `train/loss`, `val/NDCG@10` et `val/R@10` : `sm` en orange, `sm-logq` en bleu foncé, `sm-logq-feat` en rouge et `sm-logq-t05` en bleu clair. Le lissage TensorBoard est à 0.6.

    Tous les Two-Tower battent la popularité, et le meilleur run est **`sm-logq-feat`** : **Recall@10 = 0.0823** et **NDCG@10 = 0.0409**, contre 0.0353 et 0.0173 pour la popularité. Sans logQ, `sm` plafonne dès l'époque 5 vers 0.025 de NDCG@10 de validation, alors que les trois runs avec logQ montent jusqu'à 0.042 à 0.046 et restent près de leur maximum jusqu'à l'époque 20 (meilleures époques 16, 18 et 20).

    Avec $\tau = 0.05$, le départ est plus lent (0.0215 de NDCG@10 à la première époque, contre 0.0285 pour $\tau = 0.1$), et le run finit un peu en dessous : NDCG@10 de 0.0375 contre 0.0394. Un $\tau$ plus petit rend le softmax plus « dur » et concentre le gradient sur les négatifs les plus proches.

    NB : la perte d'entraînement ne permet pas de comparer les runs : `sm` finit à 6.0891, plus bas que `sm-logq` (6.1026), alors que son NDCG@10 est deux fois plus faible. La correction logQ change les logits, donc la perte ne mesure pas la même chose.

### Question 3.3

- **Effet de la correction logQ (sm contre sm-logq) sur la précision et sur la popularité des recommandations. Expliquez le sens de l’effet à l’aide du cours (« Les négatifs in-batch sont des articles populaires »).**

    Avec la correction, le Recall@10 passe de **0.0434** à **0.0790** et le NDCG@10 de 0.0204 à 0.0394 : la précision est presque **multipliée par 2**. La popularité moyenne des films recommandés passe de 0.0493 à **0.1948** (4 fois plus), et la couverture de 0.9957 à 0.5626. Le ΔGAP passe de valeurs négatives (-0.8794 pour les utilisateurs de niche) à des valeurs légèrement positives (0.13 à 0.27).

    Un film entre dans le batch avec la fréquence de ses interactions : les films populaires sont presque toujours parmi les négatifs, ceux de la traîne presque jamais. Sans correction, le modèle repousse surtout les films populaires, et il apprend en fait un score proche de $\log P(i \mid u) - \log Q(i)$ : il **sous-recommande les films populaires**. C'est ce qu'on observe avec `sm` : ses recommandations sont bien moins populaires que les profils (ΔGAP négatif pour tous les groupes), et il recommande presque tout le catalogue. Comme le film de test est souvent populaire, la précision baisse.

    La correction $s^c(u, j) = s(u, j) - \log Q(j)$ compense cette sur-représentation à l'entraînement. Au service, on garde $s(u, i)$ : le score est alors proche de $\log P(i \mid u)$, et les recommandations redeviennent plus populaires, tout en restant très loin de la popularité (ΔGAP de 2.8355 pour les utilisateurs de niche).

    NB : `sm` retrouve mieux les films de la traîne (`R@20_tail` = 0.105 contre 0.0533), puisqu'il les favorise.

    -> logQ ne réduit pas le biais de popularité : il corrige un biais de l'échantillonnage, et rend au modèle la popularité réelle des films.

### Question 3.4

- **Effet des features (sm-logq-feat) : comparez le Recall@20 restreint aux utilisateurs dont le film de test est hors des 20 % les plus vus (R@20_tail). Quel lien avec le cold-start ? Les features aident-elles en moyenne ?**

    Le `R@20_tail` passe de **0.0533** sans features à **0.0570** avec les features, soit environ 7 % de plus.

    Un film de la traîne a peu d'interactions : son embedding d'identifiant est peu entraîné, voire jamais s'il n'apparaît qu'en test. Les features (genres, année) lui donnent une représentation partagée avec les films qui lui ressemblent. C'est le même mécanisme que pour le **cold-start** : un nouveau film n'a aucune interaction, mais ses features de contenu lui donnent un vecteur dès le premier jour.

    En moyenne, les features semblent aider **un peu** : le Recall@10 passe de 0.0790 à 0.0823 et le NDCG@10 de 0.0394 à 0.0409, mais le Recall@20 ne bouge pas (0.1387 contre 0.1386). Le gain est faible, car les features de MovieLens sont pauvres (18 genres et l'année) et l'embedding d'identifiant de la plupart des films est déjà bien entraîné. L'entraînement est aussi plus long (0.76 min contre 0.47), à cause des deux MLP.

    NB : l'écart est mesuré sur une seule graine. Avec les graines de l'exercice 4, le Recall@10 de `sm-logq` varie de 0.0790 à 0.0823 : le gain des features est du même ordre que l'écart entre graines, donc il n'est pas significatif.

### Output du job (`logs/tp8-ex3b-63346.out`)

![Exercice 3_8](ex3_8.png)

### Question 3.5

- **FAISS : les listes sont-elles identiques à celles de PyTorch ? Latence en lot et par requête. Pourquoi la recherche en lot demande-t-elle autant de voisins (k = … dans le journal), et que coûte ce filtrage par sur-sélection ? Pourquoi un index exact suffit-il ici, et pas pour un catalogue de dix millions d’articles ?**

    Les listes sont **identiques à celles de `torch.topk` pour 100 % des utilisateurs** (1.0000), et le Recall@10 de FAISS vaut **0.0790**, comme celui de `sm-logq` dans `results_tt.csv`.

    La recherche en lot prend **640.5 ms** pour les 6 040 requêtes, soit **106.0 µs par requête**, contre **0.420 ms** pour une requête seule : le lot est 4 fois plus efficace, car il transforme les produits matrice-vecteur en un produit matrice-matrice, réparti sur les 4 fils.

    **Pourquoi autant de voisins (k = 2 323) ?** : l'index ne sait pas quels films chaque utilisateur a déjà vus. On demande donc $k + \max_u n_{\text{vus}}(u) = 10 + 2\,313$ voisins, pour qu'il en reste au moins 10 après filtrage, même pour l'utilisateur qui a vu le plus de films. Ce filtrage par sur-sélection coûte cher : on renvoie et on trie 2 323 voisins pour tous les utilisateurs, soit près des deux tiers du catalogue, alors que la plupart n'ont vu qu'une centaine de films. Dans le bonus, l'IVF qui visite tout le catalogue (`nprobe` = 64) avec $k = 10$ ne prend que 6.7 µs par requête : la sur-sélection rend ici la recherche environ **16 fois plus lente**.

    **Pourquoi un index exact suffit ici ?** : une requête coûte $3\,706 \times 64 \approx 2.4 \cdot 10^5$ multiplications, et une requête seule ne prend que 0.420 ms. Avec dix millions d'articles, une seule requête coûte $6.4 \cdot 10^8$ multiplications, soit environ 2 700 fois plus, ce qui est trop lent pour des milliers de requêtes par seconde. Il faut alors un index approximatif (IVF, HNSW, PQ), qui ne visite qu'une petite partie du catalogue.

    -> Le filtrage des déjà vus doit se faire dans l'index (liste d'exclusion par utilisateur) ou avec un $k$ adapté à chaque utilisateur, pas avec le pire cas pour tout le monde.

### Question 3.6

- **Bonus : rappel de l’index IVF par rapport à l’index exact selon nprobe, et gain de temps. Quel nprobe choisiriez-vous ?**

    | `nprobe` | 1 | 2 | 4 | 8 | 16 | 64 |
    | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
    | Rappel de l'index | 0.4183 | 0.6316 | 0.8217 | 0.9315 | 0.9835 | 1.0000 |
    | µs par requête | 2.7 | 2.8 | 2.7 | 2.5 | 2.5 | 6.7 |

    L'IVF découpe les 3 706 films en 64 cellules par k-means, soit environ 58 films par cellule, et ne cherche que dans les `nprobe` cellules les plus proches de la requête. Avec `nprobe` = 64, il visite tout le catalogue et retrouve exactement l'index exact (rappel 1.0000).

    On choisirait **`nprobe` = 16** : le rappel est de **0.9835**, en 2.5 µs par requête contre 6.7 µs pour la recherche exhaustive, soit environ **2.7 fois plus rapide**. Avec `nprobe` = 8, le rappel tombe à 0.9315, et le temps ne baisse plus.

    NB : en dessous de 16, le temps reste à environ 2.5 µs : avec un catalogue aussi petit, le coût fixe de la recherche domine, et l'IVF n'apporte un vrai gain que sur des millions d'articles.

---

## Exercice 4 : Pointwise, pairwise, listwise

> **Note :** J'ai créé `train_ex4.py` à partir de `train_ex3.py` en complétant le tirage du négatif uniforme et le seuil des paires faciles ; `ex4.sh` et `ex4bis.sh` l'appellent. Dans `losses.py`, j'ai complété `bce` et `bpr`.

### Output du job (`logs/tp8-ex4-63347.out`)

![Exercice 4_1](ex4_1.png)

### Courbes TensorBoard

![Exercice 4_2](ex4_2.png)

![Exercice 4_3](ex4_3.png)

Courbes de `train/easy_frac` et `train/loss`, puis de `val/NDCG@10` et `val/R@10` : `bce` en rose et `bpr` en vert. Le lissage TensorBoard est à 0.6.

### Output du job (`logs/tp8-ex4bis-63348.out`) et de `results_tt.csv`

![Exercice 4_4](ex4_4.png)

![Exercice 4_5](ex4_5.png)

![Exercice 4_6](ex4_6.png)

![Exercice 4_7](ex4_7.png)

![Exercice 4_8](ex4_8.png)

### Question 4.1

- **Tableau BCE / BPR / softmax / softmax + logQ : moyenne et écart-type sur 3 graines du NDCG@10 et du Recall@10, popularité moyenne. L’écart entre les pertes est-il plus grand que l’écart entre les graines ?**

    Moyenne ± écart-type sur les graines 0, 1 et 2 (la graine 0 de la softmax est le run `sm` de l'exercice 3, et celle de la softmax + logQ le run `sm-logq`) :

    | Perte | Négatifs par positif | NDCG@10 | Recall@10 | `avg_pop` |
    | :--- | :--- | :--- | :--- | :--- |
    | BCE (pointwise) | 1 | 0.0317 ± 0.0017 | 0.0662 ± 0.0035 | 0.2227 ± 0.0014 |
    | BPR (pairwise) | 1 | 0.0312 ± 0.0006 | 0.0630 ± 0.0008 | 0.1697 ± 0.0003 |
    | Softmax in-batch (listwise) | 1 023 | 0.0206 ± 0.0002 | 0.0437 ± 0.0020 | 0.0480 ± 0.0012 |
    | Softmax in-batch + logQ | 1 023 | **0.0396 ± 0.0002** | **0.0810 ± 0.0017** | 0.1949 ± 0.0002 |

    Le classement est : **softmax + logQ > BCE ≈ BPR > softmax sans logQ**.

    Oui, l'écart entre les pertes est bien plus grand que l'écart entre les graines, sauf entre BCE et BPR. La softmax + logQ dépasse BCE de 0.0079 de NDCG@10, soit environ 5 fois le plus grand écart-type (0.0017), et la softmax sans logQ est loin derrière toutes les autres. En revanche, BCE et BPR ne diffèrent que de 0.0005 de NDCG@10, moins que l'écart-type de BCE : on ne peut pas les départager.

### Question 4.2

- **Combien de négatifs chaque perte voit-elle par positif ? Reliez à la séance 7 (« négatifs = batch ») pour expliquer le classement observé.**

    **BCE et BPR voient 1 seul négatif par positif**, tiré uniformément dans le catalogue. **La softmax in-batch en voit $B - 1 = 1\,023$**, les autres films du batch (un peu moins quand un film apparaît deux fois, car le masque retire les doublons).

    C'est le réflexe de la séance 7 : **les négatifs, c'est le batch**, et leur nombre règle la difficulté de la tâche. Avec un seul négatif, le modèle doit seulement placer le positif au-dessus d'un film pris au hasard. Avec 1 023 négatifs, il doit le placer au-dessus de presque tout le batch, ce qui ressemble beaucoup plus à l'évaluation, qui classe le film de test contre tout le catalogue. C'est pour cela que la softmax + logQ est la meilleure : NDCG@10 de 0.0396, contre 0.0317 pour BCE.

    Mais le nombre de négatifs ne suffit pas : leur **distribution** compte aussi. Sans logQ, les 1 023 négatifs in-batch sont surtout des films populaires, et la softmax devient la pire perte (0.0206), avec des recommandations très peu populaires (`avg_pop` = 0.0480). BCE et BPR, elles, tirent leurs négatifs uniformément : $Q(j)$ est constant, il n'y a donc aucun biais à corriger, et leur popularité moyenne (0.2227 et 0.1697) est proche de celle de la softmax + logQ (0.1949).

    -> Beaucoup de négatifs, oui, mais des négatifs corrigés de la façon dont ils ont été tirés.

### Question 4.3

- **Insérez la courbe train/easy_frac de BPR. Comment évolue-t-elle, et pourquoi ? Quel est le lien avec les triplets faciles de la séance 7 ? Quel remède proposeriez-vous ?**

    La courbe est dans la capture TensorBoard ci-dessus (en vert). Pour BPR, la part de paires faciles monte très vite, de **0.092** à la première époque à **0.339** à la cinquième, puis se stabilise vers **0.352** jusqu'à l'époque 20. BCE suit la même allure, avec un plateau à 0.322.

    Une paire est « facile » quand $\sigma(s_{ui} - s_{uj}) > 0.99$, c'est-à-dire $s_{ui} - s_{uj} > 4.6$, soit un écart de cosinus de plus de 0.46 avec $\tau = 0.1$. Le négatif $j$ est tiré uniformément : c'est souvent un film de la traîne, sans rapport avec l'utilisateur, et le modèle apprend en quelques époques à l'écarter. Or le gradient de BPR est proportionnel à $1 - \sigma(s_{ui} - s_{uj})$ : pour une paire facile, il vaut moins de 0.01. À partir de l'époque 5, environ **une paire sur trois** n'apporte donc plus rien. Le NDCG@10 de validation progresse encore lentement à l'époque 20 (meilleure époque 20 pour les trois graines de BPR), car seules les paires restantes font apprendre le modèle.

    C'est le même problème que les **triplets faciles** de la séance 7 : avec des négatifs aléatoires, une grande partie des triplets respecte déjà la marge, leur perte est nulle, et ils ne servent à rien.

    **Remède** : choisir des négatifs **difficiles**, par exemple les films non vus que le modèle classe le plus haut (cherchés dans l'index FAISS), ou des négatifs tirés selon la popularité (avec la correction logQ), ou encore plusieurs négatifs par positif (négatifs in-batch ou mixtes, comme la softmax).

### Question 4.4

- **Le classement des pertes est-il le même avec HR@10_s100 (100 négatifs échantillonnés) ? Commentez à la lumière de Krichene et Rendle (2020).**

    Moyennes sur les 3 graines :

    | Perte | NDCG@10 (tout le catalogue) | HR@10_s100 |
    | :--- | :--- | :--- |
    | BCE | 0.0317 | 0.6654 |
    | BPR | 0.0312 | 0.6518 |
    | Softmax in-batch | 0.0206 | 0.5257 |
    | Softmax in-batch + logQ | **0.0396** | **0.6987** |

    Ici, **le classement est le même** : softmax + logQ, puis BCE, BPR et la softmax sans logQ. Mais les écarts sont très comprimés : la softmax + logQ dépasse BCE de 25 % en NDCG@10 (0.0396 contre 0.0317), et seulement de 5 % en HR@10_s100 (0.6987 contre 0.6654).

    Avec 100 négatifs tirés au hasard, surtout des films de la traîne, presque tous les modèles placent le film de test devant la plupart des négatifs. La métrique ne mesure plus que la capacité à écarter des films faciles, et elle distingue mal les bons modèles des moyens. Krichene et Rendle (2020) montrent que ces métriques échantillonnées ne sont pas cohérentes avec les métriques exactes, et qu'elles peuvent inverser le classement de deux modèles proches. Ici, les écarts entre pertes sont grands, donc l'ordre résiste, mais rien ne le garantit en général.

    -> Pour comparer des pertes, on classe tout le catalogue : HR@10_s100 écrase les écarts et peut même inverser le classement de modèles proches.

---

## Exercice 5 : SASRec

> **Note :** `train_sasrec.py`, `test_padmask.py` et `ex5.sh` sont ceux de l'énoncé, avec les blancs de `train_sasrec.py` complétés. Le journal fait plus de 400 lignes (200 époques par run) : les captures n'en gardent que les lignes utiles, filtrées avec `grep` et `tail`.

### Output du job (`logs/tp8-ex5-63351.out`) : résultats de test des 3 runs

![Exercice 5_1](ex5_1.png)

### Perte à la première époque des 3 runs

![Exercice 5_2](ex5_2.png)

### Sortie de `test_padmask.py` et de `retrieve_faiss.py`

![Exercice 5_3](ex5_3.png)

### Courbes TensorBoard et `results_sasrec.csv`

![Exercice 5_4](ex5_4.png)

Courbes de `train/loss` et de `val/NDCG@10` : `sasrec_ce` en orange et `sasrec_shuffled` en bleu. Le lissage TensorBoard est à 0.6.

![Exercice 5_5](ex5_5.png)

### Question 5.1

- **SASRec face au meilleur Two-Tower et à la popularité, sur le même découpage : précision, popularité moyenne, couverture. Insérez la courbe du NDCG@10 de validation.**

    Test sur le découpage leave-last-out (la courbe `val/NDCG@10` est dans la capture TensorBoard ci-dessus) :

    | Modèle | R@10 | NDCG@10 | R@20 | `avg_pop` | `coverage` | `R@20_tail` |
    | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
    | Popularité | 0.0353 | 0.0173 | 0.0636 | 0.4163 | 0.0534 | 0.0 |
    | Two-Tower `sm-logq-feat` | 0.0823 | 0.0409 | 0.1386 | 0.1927 | 0.5820 | 0.0570 |
    | SASRec `ce` | **0.3245** | **0.1893** | **0.4329** | 0.1303 | 0.6900 | **0.3435** |

    **SASRec écrase les deux autres modèles** : son NDCG@10 est **4.6 fois** celui du meilleur Two-Tower (0.1893 contre 0.0409), et près d'un utilisateur sur trois retrouve son film de test dans le top-10 (R@10 = 0.3245). Il recommande aussi des films **moins populaires** (`avg_pop` = 0.1303 contre 0.1927) et couvre plus le catalogue (69.0 % contre 58.2 %). Pour les films de test hors des 20 % les plus vus, le `R@20_tail` passe de 0.0570 à **0.3435**.

    La courbe de validation monte vite jusqu'à environ 0.19 à l'époque 50, puis progresse lentement jusqu'à **0.2025** à l'époque 200, la meilleure. Les 200 époques prennent seulement 1.13 min, sous le budget de 5 min : le modèle n'est peut-être pas tout à fait à son plateau.

    SASRec résume l'utilisateur par l'état du **dernier pas**, qui dépend surtout des films notés juste avant la cible. Le Two-Tower apprend au contraire un seul vecteur par utilisateur, qui mélange tous ses goûts sans tenir compte de l'ordre. SASRec est aussi entraîné avec une entropie croisée sur **tout le catalogue** : chaque position compte comme un exemple, et chaque exemple voit les 3 706 films comme négatifs, sans biais de tirage à corriger.

### Question 5.2

- **Ablation (shuffled) : l’ordre des séquences d’entraînement est mélangé à chaque époque. Quelle part du gain de SASRec vient de l’ordre ? Reliez à la question 1.2 (dates identiques).**

    | Run | Perte finale | R@10 | NDCG@10 | NDCG@10 de validation (meilleur) |
    | :--- | :--- | :--- | :--- | :--- |
    | `ce` (ordre réel) | 5.3351 | 0.3245 | 0.1893 | 0.2025 (époque 200) |
    | `shuffled` (ordre mélangé) | 6.6347 | 0.0705 | 0.0353 | 0.0389 (époque 165) |
    | Two-Tower `sm-logq-feat` | | 0.0823 | 0.0409 | |

    **Tout le gain de SASRec vient de l'ordre**. Avec l'ordre mélangé, le NDCG@10 tombe de 0.1893 à 0.0353, **en dessous du Two-Tower** (0.0409). Sur TensorBoard, la perte de `shuffled` plafonne vers 6.6, contre 5.3 pour `ce` : sans ordre, le film suivant est beaucoup plus difficile à prédire. Le mélange ne touche que l'entraînement : le modèle garde les mêmes films, la même perte et la même architecture, mais ne peut plus apprendre les transitions « film précédent → film suivant ». Sans elles, il ne fait pas mieux qu'un modèle de goûts.

    Le lien avec la question 1.2 : **53.2 %** des interactions consécutives ont la même seconde, et pour **42.1 %** des utilisateurs les deux derniers films sont ex aequo. Dans ces groupes, l'ordre est celui des identifiants de films, et la cible de test est le film ex aequo de plus grand identifiant. SASRec peut apprendre cet ordre artificiel (« le film suivant a un identifiant plus grand, et il a été ajouté au catalogue à la même époque »), qui l'aide beaucoup sur ce découpage mais n'existe pas en production.

    -> Une partie de l'énorme gain de SASRec vient donc peut-être de l'ordre de départage, et pas d'un vrai ordre de visionnage : il faudrait le vérifier, par exemple en départageant les ex aequo au hasard.

### Question 5.3

- **Le run padmask ajoute src_key_padding_mask. Comparez sa perte à la première époque et ses métriques de test à celles du run ce. Puis lisez la sortie de test_padmask.py : que vaut la sortie de l’encodeur pour une séquence complétée à gauche, en mode entraînement et en mode évaluation ? (Indice : que voit la première position d’une telle séquence, si l’on masque toutes les positions de remplissage ?) Expliquez les métriques de padmask. Lisez enfin rank_of_target dans common.py : qu’obtiendrait ce modèle sans la dernière ligne de la fonction ?**

    | Run | Perte à l'époque 1 | R@10 | NDCG@10 | `coverage` |
    | :--- | :--- | :--- | :--- | :--- |
    | `ce` (200 époques) | 7.6635 | 0.3245 | 0.1893 | 0.6900 |
    | `padmask` (1 époque) | 7.6632 | **0.0091** | **0.0045** | 0.0545 |

    **La perte à l'époque 1 est la même** (7.6632 contre 7.6635), mais les métriques de test de `padmask` s'effondrent : NDCG@10 de 0.0045, **4 fois moins que la popularité** (0.0173). Une seule époque n'explique pas cet écart : à l'époque 5, le run `ce` avait déjà un NDCG@10 de validation de 0.0581, contre 0.0049 pour `padmask` à l'époque 1.

    **Sortie de `test_padmask.py`** (torch 2.14.0, CPU et GPU) : en mode **entraînement**, aucune sortie ne vaut NaN (norme en position 0 de 4.005 sur CPU et 4.467 sur GPU). En mode **évaluation**, toute la ligne 0 vaut **NaN**, aux 6 positions, sur CPU comme sur GPU. La ligne 1, sans remplissage, reste correcte dans tous les cas.

    **Ce que voit la première position** : la séquence est complétée à gauche, donc la position 0 est du remplissage. Le masque causal ne lui laisse voir que la clé 0, et `src_key_padding_mask` masque justement cette clé : **elle ne voit plus aucune clé**. Tous ses scores d'attention valent $-\infty$, et $\mathrm{softmax}(-\infty, \dots, -\infty) = 0/0$ = **NaN**. En mode entraînement, PyTorch traite ce cas à part et renvoie une valeur finie. En mode évaluation, le chemin rapide ne le fait pas. Au bloc suivant, les autres positions ne donnent qu'un poids 0 à cette clé, mais $0 \times \mathrm{NaN} = \mathrm{NaN}$ : le NaN se propage à toute la séquence, y compris au dernier pas, qui sert de $\varphi(u)$.

    **Métriques de `padmask`** : la perte est calculée en mode entraînement, donc elle est normale. Mais l'évaluation se fait en mode évaluation : tout utilisateur qui a moins de 200 films, donc du remplissage, obtient un $\varphi(u)$ NaN et des scores NaN. Grâce à la dernière ligne de `rank_of_target`, sa cible reçoit le pire rang, et il compte comme un échec. Seuls les utilisateurs d'au moins 200 films gardent un $\varphi(u)$ fini, d'où un R@10 presque nul (0.0091) et une couverture de 5.45 %.

    **Sans la dernière ligne de `rank_of_target`** : si le score de la cible est NaN, toutes les comparaisons `scores >= t` sont fausses, donc `rank = 0 - 1 = -1`. Tous les utilisateurs touchés compteraient comme des succès, d'où un $R@k$ proche de 1 pour tout $k$, et un NDCG **infini**, car $1/\log_2(-1 + 2) = 1/0$. Le modèle cassé paraîtrait **parfait**.

    -> Avec un remplissage à gauche, on garde seulement le masque causal : la perte ignore déjà les positions de remplissage (`ignore_index=0`).

### Question 5.4

- **Vérifiez avec la sortie de retrieve_faiss.py que FAISS retrouve les mêmes listes pour SASRec. Pourquoi le produit scalaire avec item.weight, non normalisé, convient-il quand même à IndexFlatIP ?**

    **FAISS retrouve les mêmes listes que `torch.topk` pour 100 % des utilisateurs** (1.0000), et son Recall@10 (0.3245) est exactement celui du test. La recherche prend 716.2 ms pour les 6 040 requêtes en un lot (118.6 µs par requête), et 0.383 ms pour une requête seule, avec $k = 2\,323$ (10 + 2 313 films déjà vus au maximum).

    **`IndexFlatIP` calcule le produit scalaire exact**, sans rien supposer sur la norme des vecteurs. SASRec classe les films par $h_u \cdot e_j$ avec `item.weight`, sans normaliser : c'est exactement ce produit scalaire. La recherche exhaustive du plus grand produit scalaire donne donc les mêmes listes que `torch.topk`, que les vecteurs soient normalisés ou non. La normalisation ne serait nécessaire que pour classer par **cosinus**, comme le Two-Tower, qui normalise ses embeddings avant de les sauvegarder.

    NB : `retrieve_faiss.py` retire la ligne 0 de `item.weight` (le remplissage) avant d'indexer les films.

---

## Rapport final

> **Note :** Dans `ex6.sh`, j'ai remplacé `train.py` par `train_ex4.py`, le script d'entraînement du Two-Tower complété à l'exercice 4. Le bonus EASE est lancé à part avec `baselines.py --model ease`. Sa ligne de `results_baselines.csv` a une colonne `lambda` de plus que l'en-tête : dans la sortie de `summarize.py`, ses valeurs sont décalées d'une colonne vers la droite à partir de `R@10`.

### Output du job (`logs/tp8-ex6-63352.out`) : résultats de test de la coupure globale

![Rapport final 1](final_1.png)

### Output du bonus EASE (`logs/tp8-ease-63355.out`)

![Rapport final 2](final_2.png)

### Output du script summarize.py

### results_baselines.csv

| tag | model | split | R@10 | NDCG@10 | R@20 | NDCG@20 | HR@10_s100 | avg_pop | coverage | pct_popular | dGAP_N | dGAP_D | dGAP_B | R@20_tail |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pop | pop | llo | 0.0353 | 0.0173 | 0.0636 | 0.0244 | 0.4363 | 0.4163 | 0.0534 | 1.0 | 2.8355 | 1.6637 | 1.0338 | 0.0 |
| pop-global | pop | global | 0.0568 | 0.0309 | 0.0949 | 0.0405 | 0.4805 | 0.34 | 0.0399 | 1.0 | 8.9161 | 1.7078 | 1.0589 | 0.0 |
| ease | ease | llo | 300 | 0.0972 | 0.0476 | 0.1642 | 0.0644 | 0.6882 | 0.2314 | 0.3748 | 0.9539 | 0.5938 | 0.504 | 0.3558 | 0.0383 |

### results_sasrec.csv

| tag | model | split | loss | shuffle | padding_mask | dim | max_len | seed | best_epoch | NDCG10_val | train_min | R@10 | NDCG@10 | R@20 | NDCG@20 | HR@10_s100 | avg_pop | coverage | pct_popular | dGAP_N | dGAP_D | dGAP_B | R@20_tail |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ce | sasrec | llo | ce-full | 0 | 0 | 64 | 200 | 0 | 200 | 0.2025 | 1.13 | 0.3245 | 0.1893 | 0.4329 | 0.2167 | 0.8296 | 0.1303 | 0.69 | 0.6561 | -0.1937 | -0.1614 | -0.1708 | 0.3435 |
| shuffled | sasrec | llo | ce-full | 1 | 0 | 64 | 200 | 0 | 165 | 0.0389 | 1.12 | 0.0705 | 0.0353 | 0.1215 | 0.048 | 0.6864 | 0.1899 | 0.6929 | 0.8145 | 0.0179 | 0.2214 | 0.289 | 0.0415 |
| padmask | sasrec | llo | ce-full | 0 | 1 | 64 | 200 | 0 | 1 | 0.0049 | 0.01 | 0.0091 | 0.0045 | 0.0157 | 0.0062 | 0.0974 | 0.166 | 0.0545 | 0.6936 | 1.1047 | 0.0767 | -0.5174 | 0.0 |
| ce-global | sasrec | global | ce-full | 0 | 0 | 64 | 200 | 0 | 100 | 0.0629 | 1.0 | 0.0602 | 0.0315 | 0.1068 | 0.0433 | 0.5703 | 0.1043 | 0.4563 | 0.6359 | 1.9037 | -0.2126 | -0.1835 | 0.0652 |

### results_tt.csv

| tag | model | split | loss | logq | features | tau | dim | seed | best_epoch | NDCG10_val | train_min | R@10 | NDCG@10 | R@20 | NDCG@20 | HR@10_s100 | avg_pop | coverage | pct_popular | dGAP_N | dGAP_D | dGAP_B | R@20_tail |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sm | two-tower | llo | softmax | 0 | 0 | 0.1 | 64 | 0 | 5 | 0.0265 | 0.43 | 0.0434 | 0.0204 | 0.0808 | 0.0297 | 0.5205 | 0.0493 | 0.9957 | 0.2325 | -0.8794 | -0.7393 | -0.4652 | 0.105 |
| sm-logq | two-tower | llo | softmax | 1 | 0 | 0.1 | 64 | 0 | 16 | 0.0444 | 0.47 | 0.079 | 0.0394 | 0.1387 | 0.0544 | 0.7008 | 0.1948 | 0.5626 | 0.8616 | 0.1339 | 0.2549 | 0.2732 | 0.0533 |
| sm-logq-feat | two-tower | llo | softmax | 1 | 1 | 0.1 | 64 | 0 | 20 | 0.0463 | 0.76 | 0.0823 | 0.0409 | 0.1386 | 0.0551 | 0.6944 | 0.1927 | 0.582 | 0.8501 | 0.1411 | 0.2396 | 0.2523 | 0.057 |
| sm-logq-t05 | two-tower | llo | softmax | 1 | 0 | 0.05 | 64 | 0 | 18 | 0.0426 | 0.47 | 0.0775 | 0.0375 | 0.1358 | 0.0521 | 0.6656 | 0.1814 | 0.6603 | 0.8108 | 0.047 | 0.1658 | 0.1964 | 0.0562 |
| bce | two-tower | llo | bce | 0 | 0 | 0.1 | 64 | 0 | 20 | 0.037 | 0.52 | 0.0695 | 0.0334 | 0.1174 | 0.0453 | 0.6753 | 0.2222 | 0.4895 | 0.9065 | 0.4518 | 0.4247 | 0.3854 | 0.0273 |
| bpr | two-tower | llo | bpr | 0 | 0 | 0.1 | 64 | 0 | 20 | 0.0359 | 0.56 | 0.0632 | 0.0307 | 0.1132 | 0.0432 | 0.6543 | 0.1696 | 0.5861 | 0.8237 | -0.0544 | 0.0789 | 0.1603 | 0.0468 |
| bce-s1 | two-tower | llo | bce | 0 | 0 | 0.1 | 64 | 1 | 13 | 0.0358 | 0.58 | 0.0664 | 0.0317 | 0.1184 | 0.0447 | 0.6626 | 0.2242 | 0.4811 | 0.9136 | 0.5446 | 0.4317 | 0.371 | 0.0265 |
| bpr-s1 | two-tower | llo | bpr | 0 | 0 | 0.1 | 64 | 1 | 20 | 0.0357 | 0.44 | 0.0637 | 0.031 | 0.1154 | 0.044 | 0.6513 | 0.1701 | 0.5866 | 0.8264 | -0.0326 | 0.0799 | 0.1588 | 0.0391 |
| sm-s1 | two-tower | llo | softmax | 0 | 0 | 0.1 | 64 | 1 | 12 | 0.0251 | 0.38 | 0.0459 | 0.0208 | 0.0821 | 0.0299 | 0.53 | 0.0497 | 0.9906 | 0.2175 | -0.8816 | -0.7542 | -0.4839 | 0.1099 |
| sm-logq-s1 | two-tower | llo | softmax | 1 | 0 | 0.1 | 64 | 1 | 17 | 0.0463 | 0.52 | 0.0823 | 0.0397 | 0.1401 | 0.0542 | 0.6967 | 0.1947 | 0.5602 | 0.8619 | 0.1311 | 0.2578 | 0.2663 | 0.0529 |
| bce-s2 | two-tower | llo | bce | 0 | 0 | 0.1 | 64 | 2 | 14 | 0.0352 | 0.44 | 0.0626 | 0.03 | 0.1093 | 0.0418 | 0.6584 | 0.2216 | 0.4879 | 0.9109 | 0.4561 | 0.4195 | 0.3795 | 0.0269 |
| bpr-s2 | two-tower | llo | bpr | 0 | 0 | 0.1 | 64 | 2 | 20 | 0.0345 | 0.41 | 0.0621 | 0.0318 | 0.1127 | 0.0445 | 0.6497 | 0.1695 | 0.5893 | 0.8198 | -0.0495 | 0.0833 | 0.146 | 0.0456 |
| sm-s2 | two-tower | llo | softmax | 0 | 0 | 0.1 | 64 | 2 | 8 | 0.0261 | 0.43 | 0.0419 | 0.0206 | 0.077 | 0.0294 | 0.5265 | 0.0478 | 0.997 | 0.2219 | -0.88 | -0.7488 | -0.4789 | 0.1062 |
| sm-logq-s2 | two-tower | llo | softmax | 1 | 0 | 0.1 | 64 | 2 | 19 | 0.046 | 0.41 | 0.0816 | 0.0397 | 0.1401 | 0.0543 | 0.6985 | 0.1951 | 0.5615 | 0.8656 | 0.1494 | 0.2562 | 0.2691 | 0.0513 |
| sm-logq-global | two-tower | global | softmax | 1 | 0 | 0.1 | 64 | 0 | 5 | 0.0294 | 0.32 | 0.0398 | 0.0193 | 0.0746 | 0.028 | 0.4559 | 0.1431 | 0.6082 | 0.7654 | 0.6259 | 0.2892 | 0.2913 | 0.0109 |

### Question 1

- **Tableau général : tous les modèles (popularité, Two-Tower et ses variantes, BCE, BPR, SASRec ; EASE si vous avez fait le bonus), avec Recall@10, NDCG@10, Recall@20, NDCG@20, HR@10_s100, popularité moyenne, couverture, ΔGAP par groupe et durée d’entraînement.**

    Graine 0 pour tous les runs (les moyennes sur 3 graines sont à la question 4.1). La durée est celle de l'entraînement, en minutes.

    | Modèle | Découpage | R@10 | NDCG@10 | R@20 | NDCG@20 | HR@10_s100 | `avg_pop` | `coverage` | ΔGAP N | ΔGAP D | ΔGAP B | Durée (min) |
    | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
    | Popularité | llo | 0.0353 | 0.0173 | 0.0636 | 0.0244 | 0.4363 | 0.4163 | 0.0534 | 2.8355 | 1.6637 | 1.0338 | – |
    | EASE (λ = 300) | llo | 0.0972 | 0.0476 | 0.1642 | 0.0644 | 0.6882 | 0.2314 | 0.3748 | 0.5938 | 0.5040 | 0.3558 | – |
    | Two-Tower softmax (`sm`) | llo | 0.0434 | 0.0204 | 0.0808 | 0.0297 | 0.5205 | 0.0493 | 0.9957 | -0.8794 | -0.7393 | -0.4652 | 0.43 |
    | Two-Tower softmax + logQ (`sm-logq`) | llo | 0.0790 | 0.0394 | 0.1387 | 0.0544 | 0.7008 | 0.1948 | 0.5626 | 0.1339 | 0.2549 | 0.2732 | 0.47 |
    | Two-Tower + features (`sm-logq-feat`) | llo | 0.0823 | 0.0409 | 0.1386 | 0.0551 | 0.6944 | 0.1927 | 0.5820 | 0.1411 | 0.2396 | 0.2523 | 0.76 |
    | Two-Tower τ = 0.05 (`sm-logq-t05`) | llo | 0.0775 | 0.0375 | 0.1358 | 0.0521 | 0.6656 | 0.1814 | 0.6603 | 0.0470 | 0.1658 | 0.1964 | 0.47 |
    | Two-Tower BCE (`bce`) | llo | 0.0695 | 0.0334 | 0.1174 | 0.0453 | 0.6753 | 0.2222 | 0.4895 | 0.4518 | 0.4247 | 0.3854 | 0.52 |
    | Two-Tower BPR (`bpr`) | llo | 0.0632 | 0.0307 | 0.1132 | 0.0432 | 0.6543 | 0.1696 | 0.5861 | -0.0544 | 0.0789 | 0.1603 | 0.56 |
    | SASRec (`ce`) | llo | **0.3245** | **0.1893** | **0.4329** | **0.2167** | **0.8296** | 0.1303 | 0.6900 | -0.1937 | -0.1614 | -0.1708 | 1.13 |
    | SASRec ordre mélangé (`shuffled`) | llo | 0.0705 | 0.0353 | 0.1215 | 0.0480 | 0.6864 | 0.1899 | 0.6929 | 0.0179 | 0.2214 | 0.2890 | 1.12 |
    | SASRec + masque de remplissage (`padmask`) | llo | 0.0091 | 0.0045 | 0.0157 | 0.0062 | 0.0974 | 0.1660 | 0.0545 | 1.1047 | 0.0767 | -0.5174 | 0.01 |
    | Popularité (`pop-global`) | global | 0.0568 | 0.0309 | 0.0949 | 0.0405 | 0.4805 | 0.3400 | 0.0399 | 8.9161 | 1.7078 | 1.0589 | – |
    | Two-Tower softmax + logQ (`sm-logq-global`) | global | 0.0398 | 0.0193 | 0.0746 | 0.0280 | 0.4559 | 0.1431 | 0.6082 | 0.6259 | 0.2892 | 0.2913 | 0.32 |
    | SASRec (`ce-global`) | global | **0.0602** | **0.0315** | **0.1068** | **0.0433** | **0.5703** | 0.1043 | 0.4563 | 1.9037 | -0.2126 | -0.1835 | 1.00 |

    La popularité et EASE n'ont pas d'entraînement itératif : EASE prend 1.5 s au total, inversion de la matrice et évaluation comprises.

    En leave-last-out, **SASRec domine toutes les métriques de précision**. **EASE** vient ensuite, devant tous les Two-Tower, puis le Two-Tower avec logQ, BCE, BPR, la softmax sans logQ et la popularité. Tous les modèles appris s'entraînent en moins de 1.2 min. En coupure globale, les écarts s'effondrent (question 3).

### Question 2

- **Biais de popularité : quels modèles amplifient la popularité par rapport aux profils, et pour quels groupes d’utilisateurs (niche, divers, blockbuster) ? Le meilleur modèle en NDCG est-il aussi le moins biaisé ? Appuyez-vous sur ΔGAP et la couverture.**

    Un ΔGAP positif signifie que les films recommandés sont plus populaires que ceux du profil : le modèle **amplifie** la popularité.

    - **La popularité amplifie le plus**, et surtout pour les utilisateurs **niche** : ΔGAP de **+2.84**, soit des films presque 4 fois plus populaires que leur profil, contre +1.03 pour les blockbusters. Elle ne couvre que 5.34 % du catalogue.
    - **EASE et BCE amplifient pour tous les groupes** : +0.59, +0.50, +0.36 pour EASE, et +0.45, +0.42, +0.39 pour BCE. Leurs couvertures sont les plus faibles des modèles appris, hors `padmask` (37.48 % et 48.95 %).
    - **Les Two-Tower avec logQ amplifient un peu**, et d'autant plus que l'utilisateur aime les blockbusters (`sm-logq` : +0.13, +0.25, +0.27). BPR et τ = 0.05 sont presque neutres pour les utilisateurs niche (-0.05 et +0.05).
    - **La softmax sans logQ fait l'inverse** : ΔGAP très négatif (-0.88 pour les niche), car elle pénalise trop les films populaires. Sa couverture est presque totale (99.57 %), mais sa précision est faible.
    - **SASRec suit les profils** : ΔGAP légèrement négatif et presque identique pour les trois groupes (-0.19, -0.16, -0.17), avec une couverture de 69.0 %, parmi les plus hautes (derrière `sm` et `shuffled`).

    **Oui, le meilleur modèle en NDCG est aussi l'un des moins biaisés** : SASRec n'amplifie la popularité pour aucun groupe et couvre plus le catalogue que tous les Two-Tower avec logQ. Il recommande le film qui suit l'historique, pas le film le plus vu.

    NB : en coupure globale, la conclusion change pour les utilisateurs niche : SASRec y amplifie la popularité (ΔGAP de +1.90 en niche, contre -0.21 et -0.18 pour les autres groupes), et la popularité atteint +8.92. Un modèle peu biaisé sur un protocole ne l'est pas forcément sur un autre.

    NB : un ΔGAP faible ne suffit pas : `sm` a la couverture la plus haute et le ΔGAP le plus bas, mais un NDCG@10 deux fois plus faible que `sm-logq`. Il faut toujours lire le biais avec la précision.

    -> Précision et faible biais ne s'opposent pas ici : l'information de séquence améliore les deux à la fois.

### Question 3

- **Coupure temporelle globale : nombre d’utilisateurs de validation et de test, part d’utilisateurs de test sans historique d’entraînement (journal de ex1.sh), et résultats des trois modèles. Le classement des modèles est-il le même qu’en leave-last-out ? Quel protocole reflète le mieux un déploiement, et pourquoi ? Que fait le Two-Tower (identifiants) pour un utilisateur sans historique d’entraînement, et SASRec ?**

    D'après le journal de `ex1.sh`, la coupure globale garde **523 utilisateurs de validation** et **1 180 utilisateurs de test**, dont **171 sans aucune interaction d'entraînement**, soit **14.5 %** de cold-start.

    | Modèle | R@10 | NDCG@10 | HR@10_s100 | `avg_pop` | `coverage` |
    | :--- | :--- | :--- | :--- | :--- | :--- |
    | Popularité (`pop-global`) | 0.0568 | 0.0309 | 0.4805 | 0.3400 | 0.0399 |
    | Two-Tower `sm-logq-global` | 0.0398 | 0.0193 | 0.4559 | 0.1431 | 0.6082 |
    | SASRec `ce-global` | **0.0602** | **0.0315** | **0.5703** | 0.1043 | 0.4563 |

    **Le classement n'est pas le même**. En leave-last-out, l'ordre est SASRec ≫ Two-Tower ≫ popularité, avec un NDCG@10 de 0.1893 pour SASRec, 0.0394 pour le Two-Tower et 0.0173 pour la popularité. En coupure globale, il devient **SASRec ≈ popularité > Two-Tower** : SASRec (0.0315) ne fait presque pas mieux que la popularité (0.0309), et le Two-Tower (0.0193) passe **sous la popularité**.

    Le gain énorme de SASRec en leave-last-out disparaît presque entièrement. Cela rejoint la question 5.2 : en leave-last-out, la cible est souvent notée dans la même session, et même à la même seconde, que les derniers films de l'historique, ce qui la rend facile à deviner. En coupure globale, la cible est le premier film vu après $T_{test}$, souvent dans une session plus tardive, et le modèle ne connaît pas les films sortis après $T_{val}$. Le Two-Tower souffre en plus des **14.5 %** d'utilisateurs de test sans historique d'entraînement.

    NB : il n'y a que 1 180 utilisateurs de test. L'écart-type d'un Recall@10 proche de 0.06 vaut environ $\sqrt{0.06 \times 0.94 / 1180} \approx 0.007$ : l'écart entre SASRec et la popularité (0.0602 contre 0.0568) n'est pas significatif.

    **La coupure globale reflète mieux un déploiement**. Le modèle n'apprend que sur le passé de $T_{val}$ et il est évalué sur le futur, comme en production. En leave-last-out, chaque utilisateur a sa propre date de coupure : le modèle s'entraîne sur des interactions postérieures au test d'autres utilisateurs, et voit donc des films et des tendances « du futur ». Chaque utilisateur a aussi au moins 18 films d'entraînement, alors qu'en vrai une part des utilisateurs arrive sans historique.

    **Utilisateur sans historique d'entraînement** :
    - le **Two-Tower** à identifiants n'a jamais mis à jour l'embedding de cet utilisateur, qui reste à son initialisation aléatoire. Son $\varphi(u)$ est une direction au hasard, et sa liste aussi, même s'il a vu des films entre $T_{val}$ et $T_{test}$ ;
    - **SASRec** ne garde aucun vecteur par utilisateur : il lit la séquence. Au test, son entrée contient les films qu'il a vus entre $T_{val}$ et $T_{test}$, ce qui lui donne un historique sans réentraînement. Seul un utilisateur à la séquence vide recevrait la même liste que tout le monde.

### Question 4

- **Les métriques échantillonnées : en vous appuyant sur toutes vos mesures, le classement des modèles en HR@10_s100 est-il le même que sur tout le catalogue ?**

    Classement en leave-last-out (graine 0) :

    | Rang | NDCG@10 (tout le catalogue) | HR@10_s100 |
    | :--- | :--- | :--- |
    | 1 | SASRec `ce` (0.1893) | SASRec `ce` (0.8296) |
    | 2 | `sm-logq-feat` (0.0409) | **`sm-logq` (0.7008)** |
    | 3 | `sm-logq` (0.0394) | **`sm-logq-feat` (0.6944)** |
    | 4 | `sm-logq-t05` (0.0375) | **`shuffled` (0.6864)** |
    | 5 | `shuffled` (0.0353) | **`bce` (0.6753)** |
    | 6 | `bce` (0.0334) | **`sm-logq-t05` (0.6656)** |
    | 7 | `bpr` (0.0307) | `bpr` (0.6543) |
    | 8 | `sm` (0.0204) | `sm` (0.5205) |
    | 9 | Popularité (0.0173) | Popularité (0.4363) |
    | 10 | `padmask` (0.0045) | `padmask` (0.0974) |

    **Non, le classement n'est pas le même** : les rangs 2 à 6 changent. `sm-logq` passe devant `sm-logq-feat`, et `sm-logq-t05` recule du 4e au 6e rang, derrière `shuffled` et BCE. Ces inversions touchent des modèles proches, comme le prévoient Krichene et Rendle (2020).

    Les écarts sont aussi **écrasés** : SASRec a un NDCG@10 4.6 fois plus grand que `sm-logq-feat`, mais un HR@10_s100 seulement 1.19 fois plus grand (0.8296 contre 0.6944). La popularité, presque au niveau de `sm` en NDCG@10 (0.0173 contre 0.0204), atteint déjà 0.4363 en HR@10_s100.

    Avec **EASE**, l'inversion est encore plus nette : il est 2e en NDCG@10 (0.0476, devant `sm-logq-feat`), mais seulement 4e en HR@10_s100 (0.6882), derrière `sm-logq` (0.7008) et `sm-logq-feat` (0.6944). En **coupure globale**, l'ordre est le même sur les deux protocoles (SASRec, popularité, Two-Tower), mais l'écart entre SASRec et la popularité passe de 2 % en NDCG@10 (0.0315 contre 0.0309) à 19 % en HR@10_s100 (0.5703 contre 0.4805).

    -> Les 100 négatifs échantillonnés gardent l'ordre des modèles très différents, mais pas celui des modèles proches : pour choisir entre deux variantes, on classe tout le catalogue.

### Question 5

- **Recommandation argumentée : une plateforme de vidéo à la demande a 10 millions d’articles et 50 ms par requête. Proposez une architecture (étages, modèles, pertes, négatifs), un protocole d’évaluation hors ligne, et les mesures que vous suivriez en plus de la précision.**

    **Architecture en trois étages**, car on ne peut pas scorer 10 millions d'articles avec un gros modèle en 50 ms :

    1. **Génération de candidats (environ 10 ms)** : un **Two-Tower** dont la tour utilisateur est **séquentielle** (un encodeur de type SASRec sur les derniers articles vus), puisque l'ordre apporte l'essentiel de la précision dans ce TP. La tour article utilise l'identifiant **et** des features de contenu (genres, description, image), pour servir les nouveaux articles dès le premier jour. Perte : **softmax in-batch avec correction logQ**, complétée par des négatifs uniformes ou difficiles (articles non vus que le modèle classe haut), pour réduire les paires faciles. Les vecteurs des articles sont indexés dans **FAISS en IVF** (ou IVF-PQ pour tenir en mémoire), avec un `nprobe` choisi pour un rappel d'environ 0.98 par rapport à la recherche exacte. On récupère environ 500 candidats, plus quelques articles tendances pour les utilisateurs sans historique.
    2. **Classement (environ 30 ms)** : un modèle plus lourd sur les 500 candidats seulement, avec des features croisées utilisateur × article (historique, contexte, heure, appareil). Perte listwise (softmax sur la liste) ou multi-tâche (clic et temps de visionnage).
    3. **Réordonnancement (quelques ms)** : diversité, nouveautés, retrait des articles déjà vus, et limite sur la part d'articles très populaires.

    **Protocole d'évaluation hors ligne** :
    - une **coupure temporelle globale** : entraînement avant une date, test sur la période suivante, avec les utilisateurs et articles nouveaux comptés à part ;
    - un classement sur **tout le catalogue**, sans négatifs échantillonnés : Recall@500 pour l'étage de candidats, NDCG@10 pour le classement final, avec les ex aequo comptés contre le modèle ;
    - le **rappel de l'index approché** par rapport à l'index exact, et plusieurs graines pour séparer un vrai gain du bruit ;
    - un départage aléatoire des dates identiques, pour qu'un modèle séquentiel n'apprenne pas un ordre artificiel.

    **Mesures en plus de la précision** : popularité moyenne, couverture du catalogue, ΔGAP par groupe d'utilisateurs et Recall de la traîne (`R@20_tail`), précision sur les utilisateurs et les articles en cold-start, latence au 99e centile et mémoire de l'index. En ligne, un test A/B sur le temps de visionnage et la rétention.

### Question 6

- **Bonus : EASE (python -u baselines.py --model ease, dernière ligne de ex2.sh) : où se place cette baseline linéaire à solution exacte ? Qu’en concluez-vous, avec la leçon de NCF ?**

    Le λ choisi sur la validation est **λ = 300** (NDCG@10 de validation : 0.0478, 0.0492, 0.0471 et 0.0442 pour λ = 100, 300, 1 000 et 3 000).

    Sur le test, EASE obtient un NDCG@10 de **0.0476** et un Recall@10 de **0.0972**. Il est **2e sur tous les modèles**, derrière SASRec (0.1893) mais **devant tous les Two-Tower**, y compris le meilleur, `sm-logq-feat` (0.0409, soit 16 % de plus pour EASE). Il ne prend que 1.5 s au total, contre 0.4 à 0.8 min d'entraînement pour un Two-Tower. Il est en revanche plus biaisé vers la popularité (`avg_pop` = 0.2314, ΔGAP de +0.59 en niche) et couvre moins le catalogue (37.48 %).

    EASE (Steck, 2019) apprend une matrice film × film $B$ en résolvant $\min_B \|X - XB\|^2 + \lambda \|B\|^2$ avec $\mathrm{diag}(B) = 0$. La solution est exacte : $B = I - P\,\mathrm{diag}(1/P_{jj})$ avec $P = (X^\top X + \lambda I)^{-1}$, soit une seule inversion d'une matrice 3 707 × 3 707, sans descente de gradient ni époque.

    C'est la **leçon de NCF** : Rendle et al. (2020) ont montré qu'un simple produit scalaire bien réglé fait mieux que le MLP de NCF, dont le gain venait surtout de baselines mal réglées. Ici aussi, un modèle linéaire à solution exacte bat tous nos Two-Tower neuronaux. Le seul modèle profond qui le dépasse, SASRec, apporte une information nouvelle, l'**ordre** des films, et pas seulement une fonction plus complexe.

    -> Avant de conclure qu'un modèle profond aide, on le compare à des baselines simples et bien réglées comme la popularité et EASE.

---

*Ce TP nous a permis de construire une chaîne de recommandation complète sur MovieLens-1M : préparer des retours implicites avec un découpage reproductible, évaluer correctement sur tout le catalogue et mesurer le biais de popularité, entraîner un Two-Tower avec négatifs in-batch et correction logQ, comparer les pertes pointwise, pairwise et listwise, servir les recommandations avec FAISS, et constater avec SASRec que l'ordre des interactions apporte l'essentiel de la précision.*

*Fin*
