# Compte Rendu — TP9 : Prévision de consommation électrique
**Cours :** CSC 8607 — Introduction au Deep Learning  
**Auteur :** Youssef DHOUIB

---

## Exercice 0 : Mise en place

> **Note :** Dans `tp9_env.sh`, j'ai remplacé l'activation par `mamba activate deeplearning`.

Les données sont celles d'ElectricityLoadDiagrams20112014 (Artur Trindade, UCI Machine Learning Repository, 2015, doi:10.24432/C58C86, licence CC BY 4.0), passées au pas horaire sur 2012-2014 pour les 321 clients actifs dès début 2012.

### Output du job (`logs/tp9-ex0-63377.out`)

![Exercice 0](ex0.png)

### Question 0.1

- **Les versions de torch, transformers et chronos, le GPU utilisé, et la ligne Chronos-2-small de la sortie de ex0.sh. La MAE de la médiane sur la sinusoïde vous paraît-elle raisonnable ?**

    ```text
    python       3.10.21
    torch        2.14.0+cu130 | CUDA 13.0
    numpy        2.2.6
    pandas       2.3.3
    matplotlib   3.10.9
    tensorboard  2.20.0
    transformers 5.20.2
    chronos      2.3.2
    GPU          NVIDIA L4 | 23.7 Go
    CPU du job   4 | OMP_NUM_THREADS = 4
    données      OK (/mnt/hdd/homes/jromero/tp9/electricity_hourly.npz)
    cache HF     /mnt/hdd/homes/jromero/tp9/hf_hub | hors ligne : 1
    Chronos-2-small : quantiles (1, 24, 3), MAE de la médiane 0.017 (amplitude 1), 271 ms sur CPU
    ```

    On utilise torch **2.14.0** (CUDA 13.0), transformers **5.20.2** et chronos **2.3.2**. Le job a été placé sur un **NVIDIA L4** avec **23.7 Go** de mémoire, et dispose de **4 CPU** (`OMP_NUM_THREADS = 4`). Le fichier `electricity_hourly.npz` et le cache des poids de Chronos-2 sont bien trouvés. L'installation de `chronos-forecasting` 2.3.2 a aussi installé transformers, absent de l'environnement, sans changer torch et sans ajouter de conflit à `pip check`.

    **Oui, la MAE est raisonnable** : **0.017** pour une sinusoïde d'amplitude 1, soit 1.7 % de l'amplitude. Pour juger ce chiffre, on a deux repères :

    *   une prévision constante égale au niveau moyen (10) ferait une MAE de $\frac{1}{24}\sum_{h} |\sin(2\pi h / 24)| \approx 0.633$ ;
    *   la naïve saisonnière ($m = 24$) recopie la veille et ferait une MAE nulle, puisque la série est parfaitement périodique.

    Chronos-2-small fait donc environ 37 fois mieux que la prévision constante, et presque aussi bien que la naïve saisonnière : sans aucun entraînement, il a reconnu la période de 24 pas dans le contexte et l'a prolongée. La prévision prend **271 ms** sur CPU pour une seule série.

    NB : les deux lignes `W1219 … register_constant()` du journal sont de simples avertissements de torch, sans effet sur le résultat.

    -> Ce premier appel vérifie surtout que le modèle se charge hors ligne depuis le cache partagé et qu'il renvoie bien un tenseur (variables, horizon, quantiles) de forme (1, 24, 3).

---

## Exercice 1 : Regarder la série d'abord

> **Note :** `explore.py` importe `load_series` depuis `data.py` : j'ai donc créé `data.py` dès cet exercice, et ses trous sont complétés à l'exercice 2.

### Output du job (`logs/tp9-ex1-63378.out`)

![Exercice 1](ex1.png)

### Question 1.1

- **Échelles : donnez la consommation moyenne du plus petit, du médian et du plus gros client. Pourquoi une MAE moyennée sur tous les clients serait-elle une mauvaise métrique ici ? Quel client la dominerait ?**

    | Client | Consommation moyenne (kW) |
    | :--- | :--- |
    | Plus petit | 2.46 |
    | Médian | 147.5 |
    | Plus gros | 50 133 |

    Le plus gros client consomme **20 384 fois plus** que le plus petit.

    La MAE est **dans l'unité de la série** (kW) : une erreur de 10 % coûte 5 013 kW sur le plus gros client et 0.25 kW sur le plus petit. Une MAE moyennée sur les 321 clients serait donc presque entièrement fixée par les quelques très gros clients, et un modèle pourrait rater complètement les petits clients sans que la métrique bouge.

    Elle serait dominée par **le plus gros client, MT_362** (50 133 kW en moyenne), le troisième de la figure `clients.png` ci-dessous : sur quatre semaines de juin 2013, sa consommation varie entre environ 10 000 et 130 000 kW, alors que celle de MT_026 reste entre 10 et 35 kW.

    -> Il faut une métrique sans unité, calculée client par client puis moyennée, comme la MASE, pour donner le même poids à chaque client.

### Figures (`figs/`)

![Trois clients](figs/clients.png)

![Semaine type](figs/semaine_type.png)

![Changements d'heure](figs/changement_heure.png)

### Question 1.2

- **Saisonnalités : décrivez la semaine type. Quelle saisonnalité domine ? Le week-end se distingue-t-il nettement, en moyenne ? Quelle période $m$ choisiriez-vous pour la naïve saisonnière, et pour l’échelle de la MASE ?**

    Chaque jour a la même forme : un creux la nuit, vers 3 h, à environ **0.62 fois** la moyenne du client, une montée le matin jusqu'à un plateau d'environ 1.19 en journée, puis un pic le soir, vers 19 h, à environ **1.30**, avant une chute rapide.

    C'est la **saisonnalité journalière** qui domine : le même motif de 24 heures se répète sept fois, et la consommation fait plus que doubler entre la nuit et le pic du soir.

    **Le week-end se distingue peu**, en moyenne : le samedi est presque identique aux jours ouvrés (pic à environ 1.27), et seul le dimanche est un peu plus bas, avec un plateau vers 1.12-1.18 et un pic vers 1.20. La saisonnalité hebdomadaire existe donc, mais elle est bien plus faible que la journalière. Ce profil agrégé est une moyenne sur 321 clients : certains clients, comme des bureaux ou des usines, peuvent avoir un week-end très différent, qui se compense dans la moyenne.

    **Naïve saisonnière** : on choisirait $m = 24$, qui recopie la veille, l'information la plus récente, et suit la saisonnalité dominante. Elle se trompe forcément le lundi (elle recopie le dimanche) et le samedi (elle recopie le vendredi), mais ces écarts sont faibles en moyenne. On garde aussi $m = 168$, qui recopie le même jour de la semaine précédente et gère le week-end, avec une information plus ancienne d'une semaine.

    **Échelle de la MASE** : $m = 24$, la saisonnalité dominante et la convention de GIFT-Eval pour les données horaires (`M = 24` dans `data.py`). C'est un dénominateur fixé une fois pour toutes, qui ne dépend pas du modèle évalué.

    -> On choisit $m$ d'après la saisonnalité qui domine sur la figure, et on garde les deux naïves dans le tableau pour vérifier sur les données lequel est le bon choix.

### Question 1.3

- **Changements d’heure : que se passe-t-il à 1 h la nuit du dernier dimanche de mars, et la nuit du dernier dimanche d’octobre ? La notice UCI l’explique : les horodatages sont en heure locale, et chaque jour compte 96 quarts d’heure, quoi qu’il arrive. Ces valeurs sont-elles des mesures ? Faut-il les corriger avant d’entraîner un modèle, et si oui, avec quelle information ?**

    | Nuit | 00 h | 01 h | 02 h |
    | :--- | :--- | :--- | :--- |
    | 2012-03-25 | 0.56 | **0.20** | 0.63 |
    | 2013-03-31 | 0.56 | **0.19** | 0.64 |
    | 2014-03-30 | 0.52 | **0.16** | 0.60 |
    | 2012-10-28 | 0.86 | **1.07** | 0.59 |
    | 2013-10-27 | 0.84 | **1.05** | 0.58 |
    | 2014-10-26 | 0.89 | **1.12** | 0.62 |

    (consommation agrégée, en fois la moyenne de chaque client)

    **En mars**, la valeur de 1 h s'effondre à **0.16-0.20** fois la moyenne, contre environ 0.62 un dimanche ordinaire (le 7 avril 2013 sur la figure). Le jour n'a que 23 heures : l'heure de 1 h à 2 h n'existe pas, mais le fichier garde 96 quarts d'heure et remplit ceux de cette heure avec des **zéros**. **En octobre**, elle monte à **1.05-1.12**, presque le double d'une nuit ordinaire : le jour a 25 heures, et les quarts d'heure de l'heure vécue deux fois **additionnent la consommation de deux heures**.

    L'effet touche aussi 00 h (0.52-0.56 en mars et 0.84-0.89 en octobre, contre environ 0.69 un dimanche ordinaire) : lors du passage au pas horaire, les quarts d'heure concernés sont répartis entre les heures de 00 h et 1 h. Au total, il manque environ une heure de nuit en mars ($0.13 + 0.42 \approx 0.55$) et il y en a une de trop en octobre ($0.17 + 0.45 \approx 0.62$).

    **Ce ne sont pas des mesures**, mais des artefacts du format du fichier : personne n'a consommé trois fois moins en mars, ni le double en octobre.

    **Oui, il faut les corriger**, car un modèle apprendrait sinon un motif qui n'existe pas, et l'évaluation le pénaliserait sur des cibles fausses. Dans notre backtesting, la nuit du 30 mars 2014 tombe dans la validation du pli 1 et dans le contexte des premières fenêtres de test de ce pli. L'information nécessaire est le **calendrier des changements d'heure** (dernier dimanche de mars et d'octobre), connu à l'avance, avec la règle de la notice UCI : en mars, on remplace les heures de 00 h et 1 h par une interpolation entre 23 h et 02 h ; en octobre, on retire l'heure comptée en trop, en ramenant 00 h et 1 h au niveau d'une nuit ordinaire.

    -> Ces deux nuits par an ne se voient que si l'on regarde la série avant de modéliser.

### Question 1.4

- **Zéros : combien de clients ont plus de 10 % d’heures à zéro, et que signifient ces zéros ? Que deviendrait la MASE d’un client dont la série d’entraînement est constante ?**

    **6 clients** ont plus de 10 % d'heures à zéro (8 en ont plus de 1 %). Leur dernière heure non nulle montre deux cas :

    *   **des clients qui s'arrêtent** (fin de contrat, compteur retiré) : l'un consomme pour la dernière fois le **2012-09-23**, et reste à zéro pendant plus de deux ans ; un autre s'arrête le **2014-12-18**, au milieu du test du pli 3 ;
    *   **des compteurs muets** : les quatre autres consomment encore le 2014-12-31 à 23 h, la dernière heure de la série (la liste n'affiche que les cinq premières dates triées, et la sixième ne peut pas être plus tardive), donc leurs zéros sont des périodes sans mesure et pas un arrêt définitif, c'est-à-dire des données manquantes codées par 0.

    Dans les deux cas, ces zéros ne sont pas une consommation nulle.

    Pour un client dont l'entraînement est constant, la naïve saisonnière ne fait aucune erreur sur l'entraînement : le dénominateur de la MASE, $\frac{1}{T-m}\sum_{t} |y_t - y_{t-m}|$, est **nul**, et la MASE est une **division par zéro**. Avec le `eps = 1e-3` de `mase_scale`, elle devient $\text{MAE} / 10^{-3}$ : une erreur de 1 kW donne une MASE de 1 000, assez pour dominer à elle seule la moyenne sur les 321 clients.

    -> Il faut repérer ces clients avant d'évaluer : les retirer de la moyenne, ou rapporter la MASE à part pour eux.

---

## Exercice 2 : Un backtesting sans fuite

> **Note :** Les trous de `data.py` sont complétés à cet exercice.

### Output du job (`logs/tp9-ex2-63404.out`)

![Exercice 2](ex2.png)

La sortie se termine par **TOUS LES TESTS PASSENT** : sur les trois plis, les neuf vérifications de `test_no_leak.py` sont OK.

### Question 2.1

- **La sortie de make_eval_windows.py (dates, nombre de fenêtres, empreintes). Pourquoi l’empreinte (sha) de chaque pli est-elle recopiée dans chaque fichier de prédictions ?**

    | Pli | Entraînement | Validation (fin) | Test (fin) | Fenêtres val. / test | sha |
    | :--- | :--- | :--- | :--- | :--- | :--- |
    | 1 | 2012-01-01 00:00 → 2014-03-09 23:00 (19 176 h) | 2014-04-06 23:00 | 2014-05-04 23:00 | 8 988 / 8 988 | `079a44a0eed12fb4` |
    | 2 | 2012-01-01 00:00 → 2014-07-06 23:00 (22 032 h) | 2014-08-03 23:00 | 2014-08-31 23:00 | 8 988 / 8 988 | `7a9a691a76f9b503` |
    | 3 | 2012-01-01 00:00 → 2014-11-02 23:00 (24 888 h) | 2014-11-30 23:00 | 2014-12-28 23:00 | 8 988 / 8 988 | `50c49821067a0891` |

    Chaque pli a bien $28 \times 321 = 8\,988$ fenêtres de validation et autant de test : une origine par jour à 00 h, pour chacun des 321 clients. L'entraînement est expansif : il gagne 2 856 h (17 semaines) d'un pli à l'autre, et les trois tests couvrent le printemps, l'été et le début de l'hiver 2014.

    L'empreinte est un **SHA-256 des fenêtres de test** du pli (contextes, cibles, clients et origines). `save_preds` la recopie dans chaque fichier de prédictions, et `evaluate.py` **ignore** un fichier dont l'empreinte diffère de celle des fenêtres du pli. On garantit ainsi que tous les modèles, baselines et Chronos-2 compris, sont notés sur **exactement les mêmes fenêtres, dans le même ordre**. Sans elle, des prédictions faites avant une modification de `data.py` (autre $L$, autre pli, bug corrigé) seraient comparées en silence à d'autres cibles : comme les quantiles prédits sont alignés sur `y_test` par leur indice, les métriques seraient fausses sans aucune erreur.

    -> L'empreinte transforme « même protocole pour tous » en une vérification automatique, au lieu d'une promesse.

### Question 2.2

- **Question de réflexion (normalisation). fit_scaler calcule la moyenne et l’écart-type de chaque client sur la partie entraînement du pli seulement. (a) Quelle information sur le test une normalisation calculée sur toute la série ferait-elle passer dans l’entraînement ? Donnez un exemple concret tiré de l’exercice 1. (b) En production, pourriez-vous calculer cette normalisation globale ? (c) Le modèle utilise aussi RevIN, qui normalise chaque fenêtre avec son propre contexte : est-ce une fuite ? RevIN rend-il la normalisation par pli inutile ? Vous mesurerez l’effet réel à l’exercice 4 (question 4.6) : faites ici une prédiction.**

    **(a)** La moyenne et l'écart-type de chaque client incluraient sa consommation de validation, de test et de tout ce qui suit : le **niveau futur** de chaque client entrerait dans l'entraînement. Par exemple, le client qui s'arrête le **2014-12-18** (exercice 1) a ensuite des zéros jusqu'à la fin de 2014 : une moyenne calculée sur toute la série intègre déjà cet arrêt, qui n'a pas encore eu lieu au moment d'entraîner, et les valeurs normalisées de son passé « savent » que son niveau va baisser. De même, pour le pli 1, toute la consommation d'avril à décembre 2014, postérieure au test, entrerait dans les statistiques.

    **(b) Non** : en production, on prévoit demain avec ce qu'on sait aujourd'hui, et le futur n'existe pas encore. On ne peut calculer les statistiques que sur le passé, exactement ce que fait `fit_scaler` avec `y[:train_end]`. Une normalisation globale donnerait un score impossible à reproduire en service.

    **(c)** RevIN n'est **pas une fuite** : il normalise chaque fenêtre avec la moyenne et l'écart-type de son **contexte** $y_{t-L:t}$, entièrement connu à l'origine $t$, comme en production. Il ne regarde jamais la cible.

    **RevIN rend la normalisation par pli presque inutile pour l'entrée du réseau.** Si $x' = (x - \mu)/\sigma$ est le contexte déjà normalisé par le scaler, alors $\text{moy}(x') = (\text{moy}(x) - \mu)/\sigma$ et $\text{std}(x') = \text{std}(x)/\sigma$, donc $\frac{x' - \text{moy}(x')}{\text{std}(x')} = \frac{x - \text{moy}(x)}{\text{std}(x)}$ : le réseau reçoit la même entrée quels que soient $\mu$ et $\sigma$, et après l'inversion de RevIN puis du scaler, il rend la même prévision en kW. Le scaler n'agit plus que sur la **perte** : la pinball est calculée en unités normalisées, donc chaque client y pèse $1/\sigma$, et un $\sigma$ calculé sur toute la série change un peu ces poids.

    Elle reste utile : sans RevIN (`--no-revin`), le réseau voit directement les niveaux normalisés, et la fuite du scaler agit à plein ; et c'est elle qui ramène les 321 clients à la même échelle pour la perte.

    **Prédiction pour la question 4.6** : avec RevIN, `dlinear-leakscaler` devrait donner **presque les mêmes chiffres** que `dlinear-ref`, car seule la pondération des clients dans la perte change. La fuite par les fenêtres (`leakwindows`) devrait avoir un effet plus visible, mais limité : les fenêtres du test ne représentent qu'une petite part des fenêtres tirées, et DLinear, linéaire, a trop peu de capacité pour les mémoriser.

    -> Une fuite peut être neutralisée par l'architecture et rester invisible dans les chiffres : il faut l'éviter par construction, pas compter sur le modèle.

### Question 2.3

- **Les contextes des fenêtres de test du pli 1 commencent deux semaines avant le 7 avril, donc dans la validation, et ceux du 8 avril contiennent le 7 avril, qui est dans le test. Est-ce une fuite ? Justifiez.**

    **Non, ce n'est pas une fuite.** Une fuite, c'est utiliser à l'instant $t$ une information qui ne sera connue qu'après $t$. Le contexte d'une fenêtre d'origine $t$ est $y_{t-L:t}$ : uniquement des valeurs **antérieures** à l'origine. Le 8 avril à 00 h, la consommation du 7 avril est déjà mesurée : en production, on prévoit chaque soir le lendemain avec les mesures des deux dernières semaines, y compris la veille.

    Ce qui compte, c'est que le **modèle** n'ait rien appris de la validation ni du test : ses poids sont entraînés sur des fenêtres tirées dans $[0, \text{train\_end})$ (vérifié par `test_no_leak.py`), le scaler est calculé sur l'entraînement seul, et la validation sert seulement à choisir le meilleur pas. Lire des valeurs passées en entrée, au moment de prévoir, est justement le principe de l'origine glissante.

    -> Le contexte peut contenir n'importe quelle valeur passée ; seuls les paramètres appris et les statistiques doivent s'arrêter avant la validation.

### Question 2.4

- **Pourquoi ne pas tirer au hasard 10 % des fenêtres comme test, comme pour des images ?**

    Parce que les fenêtres d'une série **ne sont pas indépendantes** : avec un pas de 1, deux fenêtres voisines partagent 359 de leurs 360 valeurs. Une fenêtre de test tirée au hasard aurait des voisines presque identiques dans l'entraînement, dont les contextes et les cibles contiennent déjà ses 24 valeurs à prévoir. On mesurerait une capacité à **interpoler**, pas à prévoir.

    De plus, le test doit être **postérieur** à l'entraînement : avec un tirage aléatoire, le modèle apprendrait sur des fenêtres de fin 2014 pour prévoir des jours de 2013, et connaîtrait déjà les niveaux, les arrêts de clients ou les ruptures à venir. Pour des images, chaque exemple est indépendant des autres et le temps ne joue aucun rôle, d'où le tirage aléatoire.

    -> Pour une série temporelle, on découpe dans le temps : l'entraînement avant, la validation puis le test après.

---

## Exercice 3 : Baselines et métriques

### Output du job (`logs/tp9-ex3-63405.out`) et de `results.csv`

![Exercice 3_1](ex3_1.png)

![Exercice 3_2](ex3_2.png)

### Question 3.1

- **Le tableau MASE et CRPS des trois baselines sur les trois plis (sortie de evaluate.py). Quelle naïve saisonnière gagne, et sur quels plis ? Proposez une explication : quels jours la naïve $m = 24$ se trompe-t-elle forcément, et quels jours la naïve $m = 168$ ?**

    | Modèle | Pli | MASE | CRPS (WQL) | Couverture 80 % | Largeur 80 % |
    | :--- | :--- | :--- | :--- | :--- | :--- |
    | `naive` | 1 | 3.057 | 0.2541 | 76.6 % | 0.798 |
    | `snaive24` | 1 | **0.919** | **0.0639** | 77.8 % | 0.191 |
    | `snaive168` | 1 | 1.101 | 0.0905 | 73.0 % | 0.207 |
    | `naive` | 2 | 3.742 | 0.2803 | 80.6 % | 1.086 |
    | `snaive24` | 2 | **0.992** | **0.0590** | 82.1 % | 0.235 |
    | `snaive168` | 2 | 1.300 | 0.0784 | 79.2 % | 0.366 |
    | `naive` | 3 | 3.419 | 0.2339 | 70.7 % | 0.891 |
    | `snaive24` | 3 | 1.265 | 0.0891 | 75.3 % | 0.275 |
    | `snaive168` | 3 | **1.163** | **0.0768** | 76.5 % | 0.338 |

    **La naïve $m = 24$ gagne sur les plis 1 et 2** (MASE 0.919 contre 1.101 en avril, 0.992 contre 1.300 en août), **la naïve $m = 168$ gagne sur le pli 3** (1.163 contre 1.265 en décembre). Le CRPS donne le même classement sur les trois plis.

    **La naïve $m = 24$** recopie la veille. Elle se trompe forcément **chaque lundi**, où elle recopie un dimanche, **chaque samedi**, où elle recopie un vendredi, et autour des jours fériés : le jour férié lui-même (elle recopie un jour ouvré) et le lendemain (elle recopie le jour férié). Cela fait au moins 2 jours sur 7.

    **La naïve $m = 168$** recopie le même jour de la semaine précédente. Elle gère le week-end, mais se trompe **les jours fériés** (elle recopie un jour ouvré) et **une semaine après** (elle recopie le jour férié). Elle réagit aussi avec une semaine de retard à un changement de niveau, par exemple une vague de froid ou de chaleur.

    En avril et en août, la semaine est régulière : recopier la veille, l'information la plus récente, l'emporte, et la naïve $m = 24$ ne perd que les lundis et les samedis, des jours peu différents en moyenne (exercice 1). Le pli 3 contient le 8 décembre (un lundi férié) et Noël, avec les fêtes de fin d'année. À Noël, la naïve $m = 24$ se trompe deux jours (le 25, où elle recopie le 24, et le 26, où elle recopie Noël), la naïve $m = 168$ un seul (le 25). La période des fêtes perturbe aussi les veilles et les lendemains, ce qui pénalise davantage la naïve qui recopie la veille.

    -> Le classement des deux naïves dépend de la période de test : c'est pour cela qu'on évalue sur plusieurs plis répartis dans l'année.

### Question 3.2

- **La MASE de la naïve $m = 24$ n’est pas exactement 1 : pourquoi ? Que signifie une MASE de 0,8 ? Le WQL pèse-t-il les clients de la même façon que la MASE ?**

    **Parce que le numérateur et le dénominateur ne portent pas sur la même période.** Le dénominateur est l'erreur de la naïve $m = 24$ sur **tout l'entraînement** du pli (depuis 2012), le numérateur son erreur sur les **28 jours de test**. La MASE de `snaive24` vaut donc 1 seulement si le test est exactement aussi « facile » que la moyenne de l'entraînement. Ici, elle vaut **0.919** (avril), **0.992** (août) et **1.265** (décembre) : les tests d'avril et d'août sont un peu plus faciles que la moyenne de l'entraînement, celui de décembre, avec ses fêtes, nettement plus difficile. S'y ajoutent deux petits effets : la MASE est une moyenne de rapports fenêtre par fenêtre, et le `eps` du dénominateur.

    **Une MASE de 0.8** signifie une erreur absolue moyenne **20 % plus faible** que celle de la naïve $m = 24$ sur l'historique d'entraînement, en moyenne sur les clients.

    **Non, le WQL ne pèse pas les clients de la même façon.** La MASE est calculée client par client puis moyennée : chaque fenêtre, donc chaque client, compte autant. Le WQL somme les CRPS en kW de toutes les fenêtres, puis divise par $\sum |y|$ : c'est une erreur relative **pondérée par le volume**, dominée par les gros clients comme MT_362 (50 133 kW en moyenne), tandis qu'un client de 2.46 kW n'y pèse presque rien.

    -> La MASE répond à « le modèle est-il bon pour un client typique ? », le WQL à « est-il bon sur l'énergie totale à acheter ? » : les deux sont utiles, et peuvent classer les modèles différemment.

### Question 3.3

- **Pourquoi la naïve (dernière valeur) est-elle si mauvaise à l’horizon de 24 heures ?**

    Elle répète **la valeur de 23 h la veille** sur les 24 heures du lendemain : une ligne plate, alors que la consommation suit un cycle journalier qui fait plus que doubler entre le creux de la nuit (0.62 fois la moyenne vers 3 h) et le pic du soir (1.30 vers 19 h). Elle surestime la nuit et sous-estime toute la journée, et son erreur est de l'ordre de l'amplitude du cycle.

    Sa MASE est de **3.057 à 3.742**, soit 2.7 à 3.8 fois celle de la naïve $m = 24$, et son CRPS est 2.6 à 4.8 fois plus grand (0.2541 contre 0.0639 sur le pli 1). Sa largeur d'intervalle est aussi la plus grande (0.798 à 1.086, contre 0.191 à 0.275 pour la naïve $m = 24$), car ses résidus contiennent tout le cycle journalier.

    -> La naïve simple n'a de sens qu'à très court terme ; à 24 heures, la bonne référence est la naïve saisonnière.

### Question 3.4

- **La couverture de l’intervalle à 80 % des baselines : est-elle de 80 % ? Donnez deux raisons pour lesquelles des quantiles de résidus appris sur la validation ne garantissent pas 80 % sur le test.**

    **Non** : elle va de **70.7 %** (naïve, pli 3) à **82.1 %** (naïve $m = 24$, pli 2), et 7 des 9 couvertures sont sous 80 %. Les intervalles sont surtout trop étroits en décembre (70.7 à 76.5 % sur le pli 3), où la validation de novembre ne prévoit pas les fêtes.

    Deux raisons :

    1. **La série n'est pas stationnaire** : les résidus de validation viennent des 28 jours qui précèdent le test, d'une autre période de l'année. Entre mars et avril (pli 1, avec Pâques), juillet et août (pli 2, congés d'été) ou novembre et décembre (pli 3, Noël), le niveau et la variabilité changent, et des quantiles appris sur la validation ne décrivent plus bien les erreurs du test.
    2. **Les quantiles sont les mêmes pour les 24 heures de l'horizon** : ils mélangent les résidus de toutes les heures du client. L'intervalle est donc trop large la nuit, où la consommation est stable, et trop étroit au pic du soir, où elle varie le plus. La couverture moyenne peut être proche de 80 % sans l'être à chaque heure.

    NB : chaque client n'a que $28 \times 24 = 672$ résidus de validation, issus de seulement 28 jours et très corrélés entre eux : les quantiles extrêmes (0.1 et 0.9) sont estimés avec peu d'information. La validation du pli 1 contient aussi la nuit du 30 mars 2014, avec son artefact de changement d'heure.

    -> Une couverture n'est jamais garantie sur une série temporelle : on la mesure toujours sur le test, à côté de la largeur.

---

## Exercice 4 : Quatre modèles entraînés

> **Note :** Après `ex4.sh` et `ex4b.sh`, j'ai relancé `evaluate.py` à part (`sbatch --wrap`) pour ajouter les nouveaux modèles au tableau.

### Lancement du tableau de tâches `ex4.sh` (une tâche à la fois)

![Exercice 4_0](ex4_0.png)

### Nombre de paramètres des quatre modèles (première ligne de chaque journal)

![Exercice 4_1](ex4_1.png)

### Question 4.1

- **Du CI 4 au CI 9 : complétez le tableau de l’étape 1 (entrée, sortie, perte), et ajoutez une ligne « génération » : comment le modèle du CI 4 produisait-il une séquence, et pourquoi ne fait-on pas pareil ici ? Calculez à la main le nombre de paramètres de chaque couche du LSTMForecaster (avec RevIN) et vérifiez avec la sortie de train.py.**

    | | CI 4 (texte, caractère suivant) | CI 9 (série, 24 prochaines heures) |
    | :--- | :--- | :--- |
    | Entrée | un indice de caractère parmi 95 : `nn.Embedding(vocab_size, embedding_dim)` | une valeur réelle : `nn.Linear(1, embedding_dim)` |
    | Sortie | à chaque pas, des logits sur le vocabulaire : `self.fc(out)` | au dernier pas seulement, $H \times K$ quantiles : `self.fc(out[:, -1])`, avec `nn.Linear(hidden_size, H * K)` |
    | Perte | entropie croisée | pinball (dans `train.py`) |
    | Génération | **récursive** : on tire un caractère dans le softmax (avec une température), on le réinjecte en entrée, et on recommence, un appel par caractère | **directe** : un seul appel donne les 24 heures et leurs 9 quantiles |

    On ne génère pas de façon récursive ici pour trois raisons. Les **erreurs s'accumuleraient** : à l'entraînement, le modèle ne voit que de vraies valeurs, mais au test il recevrait ses propres prévisions, déjà fausses. Il faudrait **24 appels séquentiels** au lieu d'un. Enfin, la sortie est un ensemble de **quantiles**, pas une loi discrète dans laquelle on tire : on ne saurait pas quelle valeur réinjecter pour garder une distribution cohérente sur 24 heures.

    **Paramètres du `LSTMForecaster`** ($H = 24$, $K = 9$, `embedding_dim` = 64, `hidden_size` = 256) :

    *   RevIN : $\gamma$ et $\beta$, soit $1 + 1 = \mathbf{2}$
    *   `embedding = nn.Linear(1, 64)` : $1 \times 64 + 64 = \mathbf{128}$
    *   `rnn = nn.LSTM(64, 256)` : 4 portes, chacune avec $W_{ih}$ (256 × 64), $W_{hh}$ (256 × 256) et deux biais de 256, soit $4 \times (16\,384 + 65\,536 + 512) = \mathbf{329\,728}$
    *   `fc = nn.Linear(256, 216)` : $256 \times 216 + 216 = \mathbf{55\,512}$
    *   **Total = 385 370 paramètres**

    `train.py` affiche **385,370** paramètres pour `lstm` : le calcul à la main est confirmé. 86 % des paramètres sont dans le LSTM lui-même, à cause de la matrice récurrente $W_{hh}$.

    -> Seules l'entrée, la tête et la perte changent : le cœur du modèle, `embedding -> rnn -> fc`, reste celui du CI 4.

### Question 4.2

- **TCN : calculez le champ réceptif avec receptive_field(). Couvre-t-il le contexte ? Combien de blocs faudrait-il au minimum pour couvrir une semaine (168 pas) ?**

    Avec $k = 3$, deux convolutions par bloc et les dilatations $1, 2, 4, \dots, 64$ (7 blocs) :

    *   $R = 1 + 2(k - 1)\sum_i d_i = 1 + 2 \times 2 \times 127 = \mathbf{509}$ pas

    **Oui, il couvre le contexte** : $509 \ge 336$, donc la sortie du dernier pas, la seule utilisée par la tête, dépend des 336 heures du contexte (les 173 pas en trop tombent dans le remplissage de zéros à gauche).

    Avec $n$ blocs, $R(n) = 1 + 4\,(2^n - 1)$ :

    *   5 blocs : $R = 1 + 4 \times 31 = 125 < 168$
    *   6 blocs : $R = 1 + 4 \times 63 = 253 \ge 168$

    Il faut donc **au minimum 6 blocs** pour couvrir une semaine.

    -> Grâce aux dilatations qui doublent, le champ réceptif croît exponentiellement avec la profondeur : 6 blocs suffisent pour une semaine, 7 pour deux.

### Question 4.3

- **PatchTST : combien de tokens l’encodeur voit-il pour $L = 336$ ? Par quel facteur le coût de l’attention est-il réduit par rapport à un token par heure ? Où se trouvent la plupart des paramètres du modèle ?**

    Avec des patchs de $P = 16$ pas et un glissement $S = 8$ : $\frac{336 - 16}{8} + 1 = \mathbf{41}$ **tokens**.

    L'attention compare toutes les paires de tokens : son coût est quadratique. Avec un token par heure, on aurait $336^2$ paires, contre $41^2$ ici, soit un coût réduit d'un facteur $(336/41)^2 \approx \mathbf{67}$.

    La plupart des paramètres sont dans la **tête aplatie** : `nn.Linear(41 × 128, 216)` a $5\,248 \times 216 + 216 = 1\,133\,784$ paramètres, soit **74 %** des 1 538 650 paramètres du modèle, contre 397 440 (26 %) pour les trois couches de l'encodeur et 2 176 pour la projection des patchs.

    -> Les patchs rendent l'attention bon marché, mais la tête qui relie chaque token à chaque pas et chaque quantile de sortie concentre les paramètres.

### Question 4.4

- **Indépendance par canal : combien de fenêtres d’entraînement distinctes le pli 1 offre-t-il ? Qu’apporte un seul modèle pour 321 clients, et que perd-on en ignorant les autres clients ?**

    L'entraînement du pli 1 compte 19 176 heures, et une fenêtre en occupe $L + H = 360$ :

    *   $(19\,176 - 360 + 1) \times 321 = 18\,817 \times 321 = \mathbf{6\,040\,257}$ fenêtres distinctes

    Avec 2 000 pas de 256 fenêtres, le modèle n'en tire que 512 000, soit environ 8.5 %.

    **Ce qu'apporte un seul modèle** : 321 fois plus d'exemples qu'un modèle par client, donc moins de surapprentissage ; les motifs communs (cycle journalier, week-end, jours fériés) sont appris une fois pour tous ; les petits clients bruités profitent de ce qui est appris sur les autres, et un nouveau client peut être prévu dès qu'il a deux semaines d'historique. RevIN rend cela possible en ramenant chaque fenêtre à la même échelle.

    **Ce qu'on perd** : le modèle ne voit qu'un client à la fois. Il ignore les **liens entre clients** : un jour férié, une vague de froid ou une panne qui touche tous les clients en même temps se voit dans les autres séries au même instant, et serait un signal utile. Il ne sait pas non plus **quel client** il prévoit, en dehors de ce que dit son contexte.

    -> L'indépendance par canal échange l'information croisée entre clients contre beaucoup plus d'exemples et un modèle plus robuste.

### Résultats de `train.py` (`results_train.csv`) et de `evaluate.py`

![Exercice 4_2](ex4_2.png)

![Exercice 4_3](ex4_3.png)

### Courbes TensorBoard (`val/pinball`)

![Exercice 4_4](ex4_4.png)

### Question 4.5

- **Résultats : ajoutez les quatre modèles au tableau de l’exercice 3 (evaluate.py, puis summarize.py à l’exercice 6). Lesquels battent la naïve saisonnière ? DLinear fait-il aussi bien que les modèles plus complexes ? Le meilleur pas est-il le dernier (TensorBoard) : le budget est-il suffisant ?**

    | Modèle | Paramètres | MASE pli 1 | MASE pli 2 | MASE pli 3 | CRPS pli 1 | CRPS pli 2 | CRPS pli 3 | Meilleur pas (plis 1 / 2 / 3) |
    | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
    | `snaive24` | 0 | 0.919 | 0.992 | 1.265 | 0.0639 | 0.0590 | 0.0891 | - |
    | `snaive168` | 0 | 1.101 | 1.300 | 1.163 | 0.0905 | 0.0784 | 0.0768 | - |
    | `dlinear` | 145 586 | 0.816 | 0.892 | 1.055 | 0.0604 | 0.0568 | 0.0727 | 2000 / 1800 / 2000 |
    | `lstm` | 385 370 | 0.963 | 1.046 | 1.179 | 0.0691 | 0.0645 | 0.0754 | 2000 / 2000 / 2000 |
    | `tcn` | 175 002 | 0.860 | 0.937 | 1.097 | 0.0628 | 0.0578 | 0.0724 | 2000 / 2000 / 2000 |
    | `patchtst` | 1 538 650 | **0.789** | **0.855** | **0.999** | **0.0572** | **0.0509** | **0.0658** | 2000 / 1400 / 2000 |

    **Battre la naïve saisonnière** : la meilleure naïve est `snaive24` aux plis 1 et 2 et `snaive168` au pli 3. **DLinear, TCN et PatchTST la battent sur les trois plis**, en MASE comme en CRPS ; PatchTST gagne environ 14 % de MASE sur chaque pli (0.789 contre 0.919, 0.855 contre 0.992, 0.999 contre 1.163). Le **LSTM ne la bat pas** : sa MASE reste au-dessus sur les trois plis (0.963, 1.046, 1.179), et seul son CRPS du pli 3 passe sous celui de `snaive168` (0.0754 contre 0.0768).

    **DLinear fait presque aussi bien** : il est deuxième en MASE sur les trois plis, de 3 à 6 % au-dessus de PatchTST (0.816 contre 0.789, 0.892 contre 0.855, 1.055 contre 0.999). L'écart est plus grand en CRPS (+6 %, +12 %, +10 %), car PatchTST a aussi des intervalles plus étroits (largeur 0.207 contre 0.261 au pli 1, pour une couverture voisine). DLinear y arrive avec **10 fois moins de paramètres** (145 586 contre 1 538 650) et environ 3 fois moins de temps (3.5 à 3.8 s contre 10.7 à 12.2 s sur H100), et il devance le TCN et le LSTM en MASE partout.

    **Budget : pas tout à fait suffisant.** Le meilleur pas est le dernier (2 000) pour **10 des 12 entraînements** ; seuls DLinear et PatchTST au pli 2 atteignent leur meilleur score plus tôt (pas 1 800 et 1 400). Sur TensorBoard, la perte d'entraînement se stabilise vers 600 pas, mais `val/pinball` baisse encore lentement à 2 000 pas, surtout pour le LSTM et le TCN (courbe la plus haute : LSTM du pli 2, encore vers 0.11). Les modèles ne voient d'ailleurs que 512 000 fenêtres sur plus de 6 millions (question 4.4) : plus de pas amélioreraient sans doute encore un peu les scores.

    -> Trois modèles sur quatre battent la naïve saisonnière sur chaque pli : PatchTST est le meilleur, mais DLinear en obtient l'essentiel avec dix fois moins de paramètres.

### Output du job `ex4b.sh` (journal complet)

![Exercice 4_5](ex4_5.png)

### Question 4.6

- **Retour sur la question 2.2 (sortie de ex4b.sh) : comparez dlinear-ref, dlinear-leakscaler (normalisation calculée sur toute la série) et dlinear-leakwindows (fenêtres d’entraînement tirées dans toute la série, test compris). Votre prédiction était-elle juste ? Les fuites se voient-elles dans les chiffres ? Proposez des raisons, en pensant à RevIN, à la capacité de DLinear et à la part du test dans les fenêtres tirées.**

    | Modèle (pli 1) | Validation (pinball) | Meilleur pas | MASE | CRPS (WQL) | Couverture 80 % | Largeur |
    | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
    | `dlinear-ref` | 0.07662 | 2000 | 0.816 | 0.0603 | 77.5 % | 0.258 |
    | `dlinear-leakscaler` | 0.07733 | 2000 | 0.817 | 0.0604 | 77.9 % | 0.264 |
    | `dlinear-leakwindows` | 0.0773 | 2000 | 0.813 | 0.0607 | 79.9 % | 0.302 |

    **La prédiction était juste pour le scaler, et les fuites ne se voient presque pas.** Les trois versions ont la même MASE à 0.004 près et le même CRPS à 0.0004 près. Ces écarts sont de l'ordre du bruit : `dlinear` (H100) et `dlinear-ref` (L4) sont le même entraînement avec la même graine, et donnent déjà 0.0604 contre 0.0603 de CRPS (validation 0.07666 contre 0.07662), à cause du non-déterminisme du GPU.

    *   `leakscaler` donne les mêmes chiffres que `ref`, comme prévu.
    *   `leakwindows` n'a pas l'effet « plus visible » que nous attendions : la MASE gagne 0.003 mais le CRPS perd 0.0004. Seule différence nette : des intervalles plus larges (0.302 contre 0.258), avec une couverture plus proche de 80 % (79.9 % contre 77.5 %), sans gain de CRPS.

    NB : la validation de `leakscaler` est calculée avec son propre scaler (poids $1/\sigma$ différents), elle n'est pas strictement comparable aux deux autres.

    Trois éléments limitent l'effet des fuites :

    *   **RevIN** : chaque fenêtre est renormalisée avec son propre contexte, ce qui annule toute normalisation affine par client (question 2.2). Le scaler calculé sur toute la série ne change donc ni l'entrée du réseau ni sa prévision en kW, seulement le poids $1/\sigma$ de chaque client dans la perte.
    *   **La part du test dans les fenêtres tirées** : avec `--leak windows`, les débuts de fenêtre sont tirés parmi $26\,304 - 360 + 1 = 25\,945$ positions, dont seulement 695 ont une cible dans le test (2.7 %), et 1 031 touchent le test par le contexte ou la cible (4.0 %).
    *   **La capacité de DLinear** : deux couches linéaires partagées par les 321 clients ne peuvent pas mémoriser des fenêtres précises ; voir 2.7 % de fenêtres de test déplace à peine la projection apprise sur des millions d'autres. Même la validation, dont les fenêtres sont aussi tirées par `leakwindows`, ne s'améliore pas (0.0773 contre 0.0766).

    -> Ici, les deux fuites restent dans le bruit : RevIN neutralise celle du scaler, la faible part du test et la capacité de DLinear celle des fenêtres.

### Question 4.7

- **Une fuite qui ne change presque pas les chiffres est-elle acceptable ? Argumentez.**

    **Non.** Un résultat obtenu avec une fuite n'est pas une mesure de ce que le modèle ferait en production, même si l'écart est petit :

    *   un petit effet ne vaut que pour **cette configuration** : sans RevIN, avec un modèle de plus grande capacité capable de mémoriser (PatchTST, 1.5 million de paramètres), ou avec plus de pas d'entraînement, la même fuite pourrait devenir importante ;
    *   les écarts entre modèles sont souvent faibles eux aussi : une fuite de l'ordre de l'écart entre deux modèles **peut inverser un classement**, et on ne peut pas savoir à l'avance qu'elle est négligeable sans faire l'expérience, ce qui demande justement le protocole propre ;
    *   en production, la normalisation globale et les fenêtres du futur **n'existent pas** : le chiffre publié ne serait pas reproductible ;
    *   un protocole avec une fuite connue perd sa **crédibilité** : le lecteur ne peut plus faire confiance aux autres chiffres du tableau.

    -> Une fuite se corrige par construction, quel que soit son effet mesuré : c'est le protocole qui garantit les chiffres, pas leur valeur.

---

## Exercice 5 : Chronos-2 en zéro-shot

> **Note :** Après `ex5.sh`, un second job (`sbatch --wrap`) lance le bonus `--context-length 2048` avec `amazon/chronos-2`, puis `evaluate.py`.

### Lancement de `ex5.sh` et du job bonus (en attente de la dépendance)

![Exercice 5_0](ex5_0.png)

### Output du job `ex5.sh` (paramètres, croisements et temps d'inférence)

![Exercice 5_1](ex5_1.png)

### Output du job bonus (contexte de 2 048 heures) et de `evaluate.py`

![Exercice 5_2](ex5_2.png)

![Exercice 5_3](ex5_3.png)

### Temps d'entraînement et d'inférence (`results.csv`)

![Exercice 5_4](ex5_4.png)

### Question 5.1

- **Protocole : quelles précautions garantissent que Chronos-2 est évalué comme les autres modèles ? Chronos-2 accepte jusqu’à 8 192 pas de contexte : est-il équitable de le limiter à 336 ? (Bonus : --context-length 2048, à comparer.)**

    Chronos-2 reçoit **exactement les mêmes fenêtres** et passe par **le même code de mesure** :

    *   les contextes sont `w["ctx_test"]`, lus dans le fichier figé de l'exercice 2 : mêmes origines, mêmes clients, et `save_preds` enregistre l'empreinte des fenêtres, que `evaluate.py` vérifie avant de calculer les métriques ;
    *   même contexte $L = 336$, même horizon $H = 24$ et mêmes 9 quantiles (`quantile_levels=QUANTILES.tolist()`), choisis parmi ceux que le modèle prédit ;
    *   aucun entraînement ni réglage sur nos données : seuls les poids pré-entraînés servent, et rien n'est choisi en regardant le test ;
    *   les contextes sont donnés en kW, sans notre scaler : Chronos-2 normalise chaque série avec son propre contexte, donc sans information sur la cible ;
    *   les métriques (MASE, CRPS, couverture) viennent du même `evaluate.py`, avec la même échelle de MASE, et les quantiles croisés sont triés par `save_preds` comme pour les autres modèles.

    **Limiter à 336 est équitable pour comparer les modèles** : à chaque origine, tous reçoivent la même information, et l'écart mesuré vient du modèle, pas des données. Mais c'est une **contrainte pour Chronos-2**, qui sait exploiter jusqu'à 8 192 pas ; en production, l'historique long existe, et nos modèles entraînés pourraient eux aussi prendre un $L$ plus grand. On répond donc à la question « quel modèle est le meilleur à information égale », pas à « quel est le meilleur système possible ».

    **Bonus** (`chronos-2`, contexte de 2 048 heures contre 336) :

    | Contexte | MASE pli 1 | MASE pli 2 | MASE pli 3 | CRPS pli 1 | CRPS pli 2 | CRPS pli 3 | Inférence (s / 1 000 fenêtres) |
    | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
    | 336 h | 0.716 | 0.758 | 0.878 | 0.0507 | 0.0460 | 0.0574 | 1.22 à 1.23 |
    | 2 048 h | **0.687** | **0.727** | **0.862** | **0.0479** | **0.0438** | **0.0566** | 6.40 à 6.45 |

    **Le contexte long aide sur les trois plis** : la MASE baisse de 4.1 %, 4.1 % et 1.8 %, et le CRPS de 5.5 %, 4.8 % et 1.4 %. Le gain le plus faible est au pli 3. En échange, l'inférence est environ **5 fois plus lente** (6.4 s contre 1.2 s pour 1 000 fenêtres), pour un contexte 6 fois plus long.

    NB : 2 048 heures font environ 85 jours : le contexte ne contient toujours pas la même période de l'année précédente (8 760 heures).

    -> La limite de 336 heures rend la comparaison juste, mais elle sous-estime Chronos-2, qui gagne encore 2 à 5 % avec 2 048 heures.

### Question 5.2

- **Résultats : MASE, CRPS et couverture des trois modèles Chronos-2 sur les trois plis. Comparez-les aux baselines et aux modèles entraînés.**

    | Modèle | MASE pli 1 | MASE pli 2 | MASE pli 3 | CRPS pli 1 | CRPS pli 2 | CRPS pli 3 | Couverture 80 % (plis 1 / 2 / 3) |
    | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
    | `snaive24` | 0.919 | 0.992 | 1.265 | 0.0639 | 0.0590 | 0.0891 | 77.8 / 82.1 / 75.3 % |
    | `snaive168` | 1.101 | 1.300 | 1.163 | 0.0905 | 0.0784 | 0.0768 | 73.0 / 79.2 / 76.5 % |
    | `dlinear` | 0.816 | 0.892 | 1.055 | 0.0604 | 0.0568 | 0.0727 | 77.6 / 78.4 / 75.7 % |
    | `patchtst` | 0.789 | 0.855 | 0.999 | 0.0572 | 0.0509 | 0.0658 | 78.6 / 74.8 / 78.8 % |
    | `chronos-2-small` | 0.731 | 0.798 | 0.987 | 0.0516 | 0.0490 | 0.0644 | 76.2 / 76.0 / 72.2 % |
    | `chronos-2` | **0.716** | **0.758** | **0.878** | **0.0507** | **0.0460** | **0.0574** | 77.5 / 78.1 / 74.7 % |
    | `chronos-2-synth` | 0.802 | 0.841 | 1.011 | 0.0576 | 0.0519 | 0.0647 | 75.0 / 76.2 / 72.1 % |

    **Face aux baselines** : les trois modèles **battent nettement la naïve saisonnière sur chaque pli**, même `chronos-2-synth` (MASE 0.802, 0.841, 1.011 contre 0.919, 0.992, 1.163 ; CRPS 0.0576, 0.0519, 0.0647 contre 0.0639, 0.0590, 0.0768).

    **Face aux modèles entraînés** : **`chronos-2` est le meilleur modèle du tableau sur les trois plis**, sans avoir été entraîné sur nos plis : 9 à 12 % de MASE en moins que PatchTST (0.716 contre 0.789, 0.758 contre 0.855, 0.878 contre 0.999), et 10 à 13 % de CRPS en moins. `chronos-2-small` (28 M de paramètres) bat aussi PatchTST partout, de peu au pli 3 (0.987 contre 0.999). `chronos-2-synth` fait jeu égal avec PatchTST, à 2 % près en MASE comme en CRPS (meilleur au pli 2, moins bon aux plis 1 et 3), et bat DLinear sur les trois plis.

    **Couverture** : elle reste sous 80 % pour les trois modèles (72.1 à 78.1 %). `chronos-2` couvre autant que PatchTST (77.5 / 78.1 / 74.7 % contre 78.6 / 74.8 / 78.8 %) avec des intervalles plus étroits sur chaque pli (largeur 0.182, 0.168, 0.160 contre 0.207, 0.182, 0.214), d'où son meilleur CRPS. `chronos-2-small` et `chronos-2-synth` descendent à 72 % au pli 3 : leurs intervalles sont un peu trop étroits en décembre.

    -> Sans aucun entraînement sur nos données, `chronos-2` fait mieux que tous nos modèles entraînés, et même sa version synthétique égale PatchTST.

### Question 5.3

- **Contamination : consultez la table 6 de l’article de Chronos-2 (Ansari et al., 2025, arXiv:2510.15821), qui liste les séries réelles du pré-entraînement. Electricity y figure-t-il ? Avec quelles fréquences et combien de séries ? Qu’en concluez-vous sur les résultats de chronos-2 et chronos-2-small ? Que vous apprend la comparaison avec chronos-2-synth ?**

    **Oui.** La table 6 (« Real univariate datasets used for pretraining Chronos-2 ») contient la ligne :

    | Dataset Name | Frequencies | # Time Series | Domain | Source |
    | :--- | :--- | :--- | :--- | :--- |
    | Electricity | 15min, 1H, 1W, 1D | 370 | Energy | Godahewa et al. (2021) |

    Electricity y figure donc à **quatre fréquences** (15 minutes, heure, jour, semaine), avec **370 séries** : ce sont tous les clients du jeu UCI, dont nos 321 clients font partie. Les auteurs écrivent seulement avoir retiré les **parties de test des tâches GIFT-Eval** ; le reste de ces séries a pu être vu, et on ne peut pas exclure que nos périodes de test en fassent partie, au moins pour un pli.

    **Conséquence pour `chronos-2` et `chronos-2-small`** : leurs résultats ne sont **pas strictement zéro-shot**. Ils ont pu apprendre ces clients précis, voire les semaines prévues, et leur score est peut-être optimiste : il ne mesure pas ce qu'ils feraient sur un réseau électrique jamais vu.

    **Comparaison avec `chronos-2-synth`** : pré-entraîné sur des données synthétiques seulement, il n'a jamais vu Electricity, et c'est la seule vraie mesure zéro-shot. À taille presque égale (119.0 M contre 119.5 M de paramètres), il fait nettement moins bien que `chronos-2` : MASE plus élevée de **11 à 15 %** et CRPS de **13 à 14 %**. Même `chronos-2-small`, quatre fois plus petit mais pré-entraîné sur des données réelles, le devance (0.731 contre 0.802 au pli 1). Cet écart mélange l'apport des données réelles en général et celui de la contamination : c'est une borne haute de l'effet de la contamination. Or l'avance de `chronos-2` sur PatchTST (9 à 12 %) est du même ordre : on ne peut pas dire si elle vient d'une meilleure généralisation ou d'avoir déjà vu ces séries.

    -> Le seul résultat zéro-shot garanti est celui de `chronos-2-synth`, au niveau de PatchTST : l'avance de `chronos-2` est à prendre avec prudence.

### Question 5.4

- **Coût : temps d’inférence pour 1 000 fenêtres, sur CPU et sur GPU, à comparer au temps d’entraînement des modèles de l’exercice 4.**

    | Modèle | Matériel | Entraînement (s, pli 1) | Inférence (s / 1 000 fenêtres, pli 1) |
    | :--- | :--- | :--- | :--- |
    | `chronos-2-small` | CPU (4 cœurs) | 0 | 3.5939 |
    | `chronos-2-small` | L4 | 0 | 1.401 |
    | `chronos-2` | L4 | 0 | 1.2308 |
    | `chronos-2-synth` | L4 | 0 | 1.2408 |
    | `dlinear` | H100 NVL | 3.8 | 0.0002 |
    | `lstm` | H100 NVL | 25.3 | 0.0063 |
    | `tcn` | H100 NVL | 19.4 | 0.0105 |
    | `patchtst` | H100 NVL | 11.7 | 0.0031 |

    **CPU contre GPU** : `chronos-2-small` met **3.59 s** pour 1 000 fenêtres sur CPU (32.3 s pour le pli) contre **1.40 s** sur L4, soit 2.6 fois plus lent. Mais ce premier passage sur GPU (pli 1) est plus lent que les plis 2 et 3 (0.48 et 0.50 s, même modèle), sans doute un effet de démarrage : sans lui, le CPU est environ 7 fois plus lent. Les prévisions sont les mêmes sur CPU et sur GPU (MASE 0.731 et CRPS 0.0516 dans les deux cas).

    **Face à l'entraînement** : sans entraînement, `chronos-2` prévoit tout un pli (8 988 fenêtres) en **11 s environ** sur L4, autant que l'entraînement de PatchTST (11.7 s) et moins que celui du TCN (19.4 s) ou du LSTM (25.3 s). Mais par fenêtre, son inférence est environ **400 fois plus lente** que celle de PatchTST (1.23 s contre 0.0031 s pour 1 000 fenêtres), et des milliers de fois plus lente que celle de DLinear. Elle reste faible à notre échelle : les 321 prévisions d'une journée prennent environ 0.4 s.

    NB : les modèles de l'exercice 4 tournent sur H100 et Chronos-2 sur L4 : les temps ne sont comparables qu'en ordre de grandeur.

    -> Chronos-2 supprime le coût de l'entraînement mais rend chaque prévision des centaines de fois plus chère, ce qui reste négligeable ici.

---

## Exercice 6 : Prévision probabiliste et synthèse

### Output du job `ex6.sh` : `evaluate.py`

![Exercice 6_1](ex6_1.png)

### Output du job `ex6.sh` : tableaux de `summarize.py` (`tableaux.md`)

![Exercice 6_2](ex6_2.png)

### Figure de `plot_forecast.py` (pli 3, client MT_297, prévision du 2014-12-15)

![Prévision du 2014-12-15 pour MT_297](figs/prevision_2014-12-15_MT_297.png)

### Question 6.1

- **Calibration : la couverture de l’intervalle à 80 % de chaque modèle. Quels modèles sont bien calibrés, lesquels sont trop confiants (couverture trop basse) ou trop prudents ? À couverture comparable, lequel donne l’intervalle le plus étroit ?**

    Un intervalle à 80 % est **bien calibré** si environ 80 % des valeurs observées tombent dedans. En dessous, le modèle est **trop confiant** (intervalle trop étroit) ; au-dessus, il est **trop prudent** (intervalle trop large).

    | Modèle | Couverture 80 % (moyenne des plis) | Largeur 80 % | Verdict |
    | :--- | :--- | :--- | :--- |
    | `chronos-2-ctx2048` | 76.2 % | 0.160 | un peu trop confiant |
    | `chronos-2` | 76.7 % | 0.170 | un peu trop confiant |
    | `chronos-2-small` | 74.8 % | 0.174 | trop confiant |
    | `patchtst` | 77.4 % | 0.201 | bien calibré |
    | `chronos-2-synth` | 74.4 % | 0.193 | trop confiant |
    | `dlinear` | 77.2 % | 0.290 | bien calibré |
    | `tcn` | 79.4 % | 0.255 | bien calibré |
    | `lstm` | 76.2 % | 0.258 | un peu trop confiant |
    | `snaive24` | 78.4 % | 0.233 | bien calibré |
    | `snaive168` | 76.3 % | 0.304 | un peu trop confiant |
    | `naive` | 76.0 % | 0.925 | un peu trop confiant |

    **Aucun modèle n'est trop prudent** : toutes les couvertures moyennes sont sous 80 %, de 74.4 % à 79.4 %. Seuls quelques plis passent au-dessus (`snaive24` 82.1 % et `tcn` 81.6 % au pli 2).

    **Bien calibrés** (à moins de 3 points de 80 %) : **TCN** (79.4 %), `snaive24` (78.4 %), PatchTST (77.4 %) et DLinear (77.2 %).

    **Trop confiants** : **`chronos-2-synth` (74.4 %) et `chronos-2-small` (74.8 %)**, dont les intervalles laissent sortir plus d'une valeur sur quatre ; `chronos-2`, le LSTM et les autres naïves le sont un peu (76.0 à 76.7 %).

    **À couverture comparable**, **Chronos-2 donne l'intervalle le plus étroit** : 0.170 à 76.7 %, contre 0.258 pour le LSTM (76.2 %), 0.304 pour `snaive168` (76.3 %) et 0.925 pour `naive` (76.0 %). Parmi les modèles bien calibrés, c'est PatchTST : 0.201 à 77.4 %, contre 0.290 pour DLinear (77.2 %).

    -> Les meilleurs CRPS viennent des intervalles les plus étroits pour une couverture proche de 80 % : Chronos-2 et PatchTST.

### Question 6.2

- **Croisements : quel taux de croisements de quantiles pour chaque modèle ? Pourquoi les modèles entraînés en ont-ils, et Chronos-2 très peu ? Le tri fait par save_preds peut-il dégrader la perte pinball ?**

    | Modèle | Croisements |
    | :--- | :--- |
    | `chronos-2-ctx2048` | 0.15 % |
    | `chronos-2` | 0.14 % |
    | `chronos-2-small` | 0.11 % |
    | `patchtst` | 4.24 % |
    | `chronos-2-synth` | 0.13 % |
    | `dlinear` | **9.08 %** |
    | `tcn` | 0.69 % |
    | `lstm` | 2.71 % |
    | `snaive24`, `snaive168`, `naive` | 0.00 % |

    Les **baselines n'ont aucun croisement** : leurs quantiles sont la prévision ponctuelle plus les quantiles des résidus, déjà rangés dans l'ordre par `torch.quantile`.

    **Les modèles entraînés en ont** parce que rien n'impose l'ordre : la tête `nn.Linear(..., H * K)` sort 9 valeurs indépendantes par heure, et la perte pinball entraîne chaque quantile séparément. Là où l'incertitude est faible, deux quantiles voisins sont très proches, et la moindre erreur d'un modèle entraîné seulement 2 000 pas (question 4.5) les inverse. DLinear en a le plus (9.08 %) : chaque quantile y est une fonction linéaire du contexte, donc l'écart $q_{k+1} - q_k$ l'est aussi, et une fonction linéaire non constante ne peut pas rester positive pour tous les contextes.

    **Chronos-2 en a très peu** (0.11 à 0.15 %) alors que sa tête de sortie ne trie pas non plus ses quantiles (le code de `chronos` 2.3.2 ne contient aucun tri) : pré-entraîné longtemps sur un très grand corpus, il apprend des quantiles bien séparés. Pour `chronos-2`, nos 9 niveaux ne sont en plus qu'un sur deux de ses 21 niveaux (écart de 0.1 au lieu de 0.05).

    **Le tri ne peut pas dégrader la perte pinball totale**, il ne peut que la réduire. Soient deux niveaux $\alpha_1 < \alpha_2$ dont les quantiles sont croisés, $q_1 > q_2$. Avec $\rho_\alpha(y - q) = \alpha (y - q) + (q - y)^+$, échanger $q_1$ et $q_2$ change la somme des deux pertes de :

    $$\alpha_1 (q_1 - q_2) + \alpha_2 (q_2 - q_1) = -(\alpha_2 - \alpha_1)(q_1 - q_2) < 0$$

    car les termes $(q - y)^+$ se compensent exactement. Trier revient à faire une suite de tels échanges : la somme des pertes, donc le CRPS, baisse à chaque fois, quel que soit $y$. Seule la perte d'un quantile pris isolément peut augmenter.

    -> Les croisements touchent surtout les modèles entraînés, jusqu'à 9 % pour DLinear, et le tri de `save_preds` les corrige sans jamais augmenter le CRPS.

### Question 6.3

- **Montrez que le CRPS d’une prévision ponctuelle (une distribution concentrée en un point $\hat{y}$) est $|y - \hat{y}|$. Qu’en déduisez-vous pour comparer un modèle ponctuel et un modèle probabiliste avec le CRPS ?**

    Le CRPS compare la fonction de répartition prévue $F$ à l'observation $y$ :

    $$\text{CRPS}(F, y) = \int_{-\infty}^{+\infty} \big(F(x) - \mathbb{1}\{x \ge y\}\big)^2 \, dx$$

    Pour une prévision ponctuelle, $F(x) = \mathbb{1}\{x \ge \hat{y}\}$. La différence des deux indicatrices vaut $\pm 1$ quand $x$ est entre $\hat{y}$ et $y$, et 0 ailleurs. Son carré vaut donc 1 sur un intervalle de longueur $|y - \hat{y}|$ :

    $$\text{CRPS} = |y - \hat{y}|$$

    Notre formule à 9 quantiles donne le même résultat. Si tous les quantiles valent $\hat{y}$ et $u = y - \hat{y} \ge 0$ : $\frac{2}{K}\sum_k \alpha_k u = \frac{2}{9} \times 4.5 \, u = u$ ; et si $u < 0$ : $\frac{2}{K}\sum_k (1 - \alpha_k)|u| = |u|$, car les niveaux sont symétriques autour de 0.5.

    **Le CRPS d'un modèle ponctuel est donc son MAE** : le CRPS généralise le MAE, dans la même unité que la série. On peut ainsi classer modèles ponctuels et probabilistes dans le même tableau : un modèle probabiliste n'apporte quelque chose que si son CRPS est plus bas que le MAE du meilleur modèle ponctuel. Un modèle ponctuel n'est pas exclu, mais il paie toute son erreur, sans rien gagner à dire son incertitude.

    -> Le CRPS est un juge commun : on n'a pas besoin d'une métrique à part pour les prévisions ponctuelles.

### Question 6.4

- **Commentez la figure de plot_forecast.py : la largeur de l’intervalle varie-t-elle avec l’heure de la journée, pour chaque modèle ? Pourquoi les baselines ont-elles un intervalle de largeur constante ?**

    Le client MT_297 consomme environ 70 kWh la nuit et 200 kWh le jour, avec une montée vers 6 h et une chute vers 22 h. **Pour les quatre modèles appris, la largeur varie avec l'heure** : l'intervalle est très étroit la nuit, où la consommation est stable, et s'élargit le jour, surtout pendant la montée du matin et autour du pic. C'est net pour Chronos-2 et `chronos-2-synth`, dont la bande est presque invisible la nuit. **Seule `snaive24` garde la même largeur** toute la journée, aussi large la nuit qu'au pic.

    Les CRPS de cette fenêtre sont 4.7 kWh pour `snaive24`, 4.8 pour `chronos-2`, 5.3 pour `chronos-2-synth`, 5.6 pour PatchTST et 6.4 pour DLinear. La veille ressemble beaucoup au jour prévu, ce qui favorise la naïve.

    **Les baselines ont un intervalle de largeur constante** par construction : `baselines.py` calcule, pour chaque client, les quantiles de ses résidus de validation toutes heures confondues, puis les ajoute tels quels à chacune des 24 heures (`point.unsqueeze(-1) + rq[w["client_test"]].unsqueeze(1)`). La largeur vaut toujours $r_{0.9} - r_{0.1}$ du client : elle ne dépend ni de l'heure, ni du jour, ni du contexte. Les modèles entraînés et Chronos-2, eux, prévoient un quantile par heure et peuvent élargir l'intervalle là où l'erreur est la plus probable.

    -> Une seule fenêtre ne dit rien du classement moyen (la naïve y bat Chronos-2), mais elle montre que seuls les modèles appris adaptent l'incertitude à l'heure.

---

## Rapport final

> **Note :** J'ai ajouté `plot_cout_crps.py`, lancé à part (`sbatch --wrap`), pour le graphique « coût total » contre « CRPS » de la question 2 : il lit `results.csv` et affiche aussi le gain de CRPS de chaque modèle par rapport à `snaive24`. Le bonus choisi est `--context-length 2048` (exercice 5).

### Output de `plot_cout_crps.py`

![Rapport final](final.png)

### Graphique coût total contre CRPS

![Coût total contre CRPS](figs/cout_crps.png)

### Question 1

- **Tableau général : tous les modèles (baselines, DLinear, LSTM, TCN, PatchTST, les trois Chronos-2), avec MASE, gain de MASE par rapport à la naïve saisonnière, CRPS (WQL), couverture et largeur à 80 %, en moyenne sur les trois plis avec l’écart entre plis. Précisez le protocole (plis, $L$, $H$, normalisation, budget) et le matériel.**

    | Modèle | Plis | MASE | Gain MASE / naïve saisonnière | CRPS (WQL) | Couverture 80 % | Largeur 80 % | Croisements |
    | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
    | `chronos-2-ctx2048` | 3 | **0.759 ± 0.075** | **+27.9 %** | **0.0494 ± 0.0053** | 76.2 % | 0.160 | 0.15 % |
    | `chronos-2` | 3 | 0.784 ± 0.069 | +25.4 % | 0.0514 ± 0.0047 | 76.7 % | 0.170 | 0.14 % |
    | `chronos-2-small` | 3 | 0.839 ± 0.108 | +20.7 % | 0.0550 ± 0.0067 | 74.8 % | 0.174 | 0.11 % |
    | `patchtst` | 3 | 0.881 ± 0.087 | +16.3 % | 0.0580 ± 0.0061 | 77.4 % | 0.201 | 4.24 % |
    | `chronos-2-synth` | 3 | 0.885 ± 0.090 | +16.0 % | 0.0581 ± 0.0052 | 74.4 % | 0.193 | 0.13 % |
    | `dlinear` | 3 | 0.921 ± 0.100 | +12.6 % | 0.0633 ± 0.0068 | 77.2 % | 0.290 | 9.08 % |
    | `tcn` | 3 | 0.965 ± 0.099 | +8.4 % | 0.0643 ± 0.0061 | 79.4 % | 0.255 | 0.69 % |
    | `lstm` | 3 | 1.062 ± 0.089 | -1.1 % | 0.0697 ± 0.0045 | 76.2 % | 0.258 | 2.71 % |
    | `snaive24` | 3 | 1.059 ± 0.149 | +0.0 % | 0.0707 ± 0.0132 | 78.4 % | 0.233 | 0.00 % |
    | `snaive168` | 3 | 1.188 ± 0.083 | -14.3 % | 0.0819 ± 0.0061 | 76.3 % | 0.304 | 0.00 % |
    | `naive` | 3 | 3.406 ± 0.280 | -226.7 % | 0.2561 ± 0.0190 | 76.0 % | 0.925 | 0.00 % |

    Moyenne sur les trois plis, ± écart-type entre plis ; le gain de MASE est la moyenne, pli par pli, de $1 - \text{MASE}/\text{MASE}_{\text{snaive24}}$. `chronos-2-ctx2048` est le bonus (contexte de 2 048 heures).

    **Protocole** (le même pour tous les modèles) :

    *   **Données** : 321 clients, 26 304 heures (2012-2014), en kW.
    *   **Plis** : backtesting à origine glissante, 3 plis à entraînement croissant (19 176, 22 032 et 24 888 heures), puis 28 jours de validation et 28 jours de test ; le test commence le 2014-04-07, le 2014-08-04 et le 2014-12-01.
    *   **Fenêtres** : contexte $L = 336$ heures, horizon $H = 24$ heures, une origine par jour à 00 h, soit 28 × 321 = 8 988 fenêtres de test par pli, figées dans un fichier avec leur empreinte.
    *   **Normalisation** : moyenne et écart-type de chaque client sur l'entraînement du pli seulement, puis RevIN sur chaque fenêtre ; Chronos-2 reçoit les kW bruts et normalise lui-même.
    *   **Sortie et perte** : 9 quantiles (0.1 à 0.9), perte pinball.
    *   **Budget** : 2 000 pas de 256 fenêtres, AdamW (taux 1e-3, 5e-4 pour PatchTST, weight decay 1e-4), gradient coupé à 1.0, validation tous les 200 pas et meilleur pas gardé ; une graine (0), aucun réglage d'hyperparamètres. Chronos-2 en zéro-shot, sans entraînement.
    *   **Métriques** : MASE (naïve saisonnière $m = 24$ sur l'entraînement), CRPS approché par la WQL sur 9 quantiles, couverture et largeur de l'intervalle [q0.1, q0.9], toutes calculées par `evaluate.py`.
    *   **Matériel** : modèles entraînés sur une NVIDIA H100 NVL, Chronos-2 sur une NVIDIA L4 (et `chronos-2-small` aussi sur 4 cœurs CPU), baselines sur CPU.

    **Lecture** : les trois Chronos-2 et PatchTST forment le groupe de tête ; DLinear et TCN battent nettement la naïve saisonnière ; le LSTM fait jeu égal avec elle (-1.1 %) ; `snaive168` et surtout `naive` sont en dessous.

    -> Chronos-2 est le meilleur modèle en moyenne (+25.4 % de MASE, +27.9 % avec 2 048 heures), devant PatchTST (+16.3 %), le meilleur modèle entraîné.

### Question 2

- **Coût et précision : tableau des paramètres, du temps d’entraînement (somme des plis) et du temps d’inférence pour 1 000 fenêtres. Placez chaque modèle sur un graphique « coût total » contre « CRPS ». Quel gain de CRPS chaque modèle apporte-t-il par rapport à la naïve saisonnière, et à quel coût ? Les écarts entre modèles sont-ils plus grands que les écarts entre plis ?**

    | Modèle | Paramètres | Entraînement (s, somme des plis) | Inférence (s / 1 000 fenêtres) | Matériel |
    | :--- | :--- | :--- | :--- | :--- |
    | `chronos-2-ctx2048` | 119 477 664 | 0 | 6.4191 | NVIDIA L4 |
    | `chronos-2` | 119 477 664 | 0 | 1.2228 | NVIDIA L4 |
    | `chronos-2-small-cpu` | 27 934 624 | 0 | 3.5939 | CPU |
    | `patchtst` | 1 538 650 | 35 | 0.0031 | NVIDIA H100 NVL |
    | `chronos-2-small` | 27 934 624 | 0 | 0.7914 | NVIDIA L4 |
    | `chronos-2-synth` | 118 985 888 | 0 | 1.2359 | NVIDIA L4 |
    | `dlinear` | 145 586 | 11 | 0.0002 | NVIDIA H100 NVL |
    | `tcn` | 175 002 | 53 | 0.0107 | NVIDIA H100 NVL |
    | `lstm` | 385 370 | 75 | 0.0062 | NVIDIA H100 NVL |
    | `snaive24` | 0 | 0 | 0.0036 | CPU |
    | `snaive168` | 0 | 0 | 0.0035 | CPU |
    | `naive` | 0 | 0 | 0.0178 | CPU |

    Le graphique place chaque modèle selon son **coût total** (entraînement sur les 3 plis + inférence sur leurs 3 × 8 988 fenêtres) et son CRPS moyen :

    | Modèle | Coût total (s) | CRPS (WQL) | Gain CRPS / naïve saisonnière (plis 1 / 2 / 3) | Gain CRPS moyen |
    | :--- | :--- | :--- | :--- | :--- |
    | `chronos-2-ctx2048` | 173.1 | **0.0494 ± 0.0053** | +25.0 % / +25.8 % / +36.5 % | **+29.1 %** |
    | `chronos-2` | 33.0 | 0.0514 ± 0.0047 | +20.7 % / +22.0 % / +35.6 % | +26.1 % |
    | `chronos-2-small` | 21.3 | 0.0550 ± 0.0067 | +19.2 % / +16.9 % / +27.7 % | +21.3 % |
    | `patchtst` | 34.7 | 0.0580 ± 0.0061 | +10.5 % / +13.7 % / +26.2 % | +16.8 % |
    | `chronos-2-synth` | 33.3 | 0.0581 ± 0.0052 | +9.9 % / +12.0 % / +27.4 % | +16.4 % |
    | `dlinear` | 11.1 | 0.0633 ± 0.0068 | +5.5 % / +3.7 % / +18.4 % | +9.2 % |
    | `tcn` | 53.7 | 0.0643 ± 0.0061 | +1.7 % / +2.0 % / +18.7 % | +7.5 % |
    | `lstm` | 75.1 | 0.0697 ± 0.0045 | -8.1 % / -9.3 % / +15.4 % | -0.7 % |
    | `snaive24` | 0.1 | 0.0707 ± 0.0132 | +0.0 % / +0.0 % / +0.0 % | +0.0 % |
    | `snaive168` | 0.1 | 0.0819 ± 0.0061 | -41.6 % / -32.9 % / +13.8 % | -20.2 % |
    | `naive` | 0.5 | 0.2561 ± 0.0190 | -297.7 % / -375.1 % / -162.5 % | -278.4 % |

    **Gain et coût** :

    *   **`chronos-2`** apporte **+26.1 %** de CRPS pour 33.0 s, autant que PatchTST (34.7 s) qui n'apporte que +16.8 % ; avec 2 048 heures de contexte, il monte à +29.1 % mais coûte 5 fois plus (173.1 s).
    *   **`chronos-2-small`** apporte +21.3 % pour 21.3 s, et **DLinear** +9.2 % pour 11.1 s, le moins cher des modèles appris.
    *   **TCN (+7.5 %, 53.7 s) et LSTM (-0.7 %, 75.1 s)** sont les plus chers des modèles entraînés et ceux qui gagnent le moins : DLinear fait mieux pour moins cher.
    *   Les modèles **sur la frontière** coût-précision du graphique sont donc `snaive24` (0.1 s), DLinear, `chronos-2-small`, `chronos-2` et `chronos-2-ctx2048` ; PatchTST et `chronos-2-synth` sont dominés par `chronos-2`, pour le même coût.
    *   Les gains sont les plus forts au pli 3 pour tous les modèles (de +13.8 % à +36.5 %, hors `naive`), car la naïve saisonnière y est particulièrement mauvaise (CRPS 0.0891).

    NB : le coût des modèles entraînés est mesuré sur H100 et celui de Chronos-2 sur L4 : seuls les ordres de grandeur sont comparables.

    **Écarts entre modèles et écarts entre plis** : en moyenne, les écarts entre modèles voisins sont **du même ordre que l'écart entre plis**. L'écart-type du CRPS entre plis va de 0.0045 à 0.0132 (hors `naive`), alors que `chronos-2` et PatchTST ne diffèrent que de 0.0066. Mais l'écart entre plis vient surtout de la **difficulté du pli**, commune à tous : le pli 3 (décembre) a le plus fort CRPS pour tous les modèles appris. Il faut donc comparer **pli par pli** :

    *   écarts **réguliers** : `chronos-2` bat PatchTST sur les trois plis (CRPS 0.0507, 0.0460, 0.0574 contre 0.0572, 0.0509, 0.0658), et PatchTST bat DLinear sur les trois plis (0.0604, 0.0568, 0.0727) ;
    *   écarts **non réguliers** : PatchTST et `chronos-2-synth` s'échangent la place (0.0576, 0.0519, 0.0647 pour `chronos-2-synth`), DLinear et TCN aussi (0.0628, 0.0578, 0.0724 pour TCN), et le LSTM fait moins bien que `snaive24` aux plis 1 et 2 mais mieux au pli 3 (0.0691, 0.0645, 0.0754 contre 0.0639, 0.0590, 0.0891).

    -> Chronos-2 donne le meilleur CRPS pour le coût d'un PatchTST ; parmi les modèles entraînés, seul DLinear reste sur la frontière, grâce à son coût minime.

### Question 3

- **Recommandation argumentée : un fournisseur d’électricité doit prévoir chaque soir la consommation du lendemain de 300 000 clients, avec des intervalles pour acheter son énergie. Quel modèle recommandez-vous, avec quel protocole de réentraînement et quelles mesures de suivi en production (voir le cours de MLOps pour la dérive) ? Que changeriez-vous si les données de ces clients étaient dans le corpus de pré-entraînement du modèle de fondation, ou s’il était sous une licence qui interdit l’usage commercial ?**

    **Modèle recommandé : `chronos-2`, avec un contexte long, après validation sur les données du fournisseur, et DLinear en secours.**

    *   **Pourquoi Chronos-2** : c'est le meilleur modèle sur les trois plis (CRPS 0.0514, et 0.0494 avec 2 048 heures), sans entraînement à maintenir, et sous licence Apache 2.0, donc utilisable commercialement. Le coût est faible : à 1.22 s pour 1 000 fenêtres sur une L4, 300 000 prévisions prennent environ 6 minutes chaque soir (environ 32 minutes avec 2 048 heures de contexte).
    *   **Mais nos chiffres ne suffisent pas** : Electricity est dans son corpus de pré-entraînement (question 5.3). Avant de choisir, on refait **le même backtesting** sur les données du fournisseur, que le modèle n'a jamais vues : plusieurs plis à origine glissante couvrant hiver, été et jours fériés, comparés à `snaive24` et à un PatchTST et un DLinear entraînés sur ces données.
    *   **Intervalles** : toutes nos couvertures sont sous 80 % (76.7 % pour `chronos-2`). Pour acheter l'énergie, on recalibre les quantiles sur les dernières semaines (élargissement de type conforme, réglé pour retrouver 80 % sur la validation). Comme l'achat porte sur le **total** du portefeuille, on prévoit aussi le total directement : les quantiles d'une somme ne sont pas la somme des quantiles.
    *   **Secours** : DLinear, entraîné sur les données du fournisseur, bien calibré (77.2 %), 11 s d'entraînement pour nos trois plis, et inférence quasi gratuite. Et `snaive24` si tout échoue.

    **Protocole de réentraînement** :

    *   Chronos-2 n'est pas réentraîné, mais il est **réévalué chaque semaine** sur les jours écoulés, avec les mêmes métriques que le modèle de secours ;
    *   DLinear (et un éventuel PatchTST) est réentraîné **chaque semaine** sur une fenêtre croissante, avec le même protocole qu'ici : scaler calculé sur l'entraînement seulement, validation sur les 28 derniers jours, meilleur pas choisi sur la validation, fenêtres d'évaluation figées ;
    *   un modèle ne remplace l'autre qu'après avoir fait mieux en CRPS sur plusieurs semaines de prévisions réelles, pas sur un seul pli.

    **Suivi en production** (chaque jour, dès que la consommation réelle est connue) :

    *   **performance** : MASE et CRPS glissants, comparés à `snaive24` ; alerte si le gain disparaît ;
    *   **calibration** : couverture glissante de l'intervalle à 80 % (alerte en dehors de 75-85 %, par exemple) et taux de croisements ;
    *   **dérive des données** : niveau et variabilité de chaque client, part de zéros et de valeurs manquantes (compteurs muets, arrêts), jours de changement d'heure, nouveaux clients sans deux semaines d'historique (prévus par un profil type) ;
    *   **dérive du concept** : erreur par type de jour (fériés, vagues de froid) et par segment de clients ; on ajouterait la température prévue comme covariable, que Chronos-2 sait utiliser.

    **Si les données des clients étaient dans le corpus de pré-entraînement**, le backtesting sur ces données serait optimiste, comme le nôtre : on ne pourrait plus s'en servir pour choisir. On comparerait alors les modèles sur une **période postérieure** au pré-entraînement, ou en **test en ombre** quelques semaines sur de nouveaux jours, et on garderait `chronos-2-synth` comme référence propre. En production, la prévision du lendemain porte toujours sur des jours nouveaux : le risque touche le choix du modèle, pas son usage.

    **Si la licence interdisait l'usage commercial**, on ne pourrait pas l'utiliser du tout. On choisirait alors un **modèle entraîné sur nos données** : PatchTST, le meilleur (MASE +16.3 %), ou DLinear, presque aussi bon, bien calibré et bien moins cher, ou un autre modèle de fondation sous licence permissive, évalué avec le même protocole.

    -> On choisit Chronos-2 pour sa précision, mais sur la preuve d'un backtesting sur les données du fournisseur, avec des intervalles recalibrés et un modèle simple prêt à prendre le relais.

### Question 4

- **Limites : trois plis, une graine, aucun réglage d’hyperparamètres, contamination : lesquelles de vos conclusions sont solides, lesquelles ne le sont pas ?**

    **Conclusions solides** :

    *   **DLinear, TCN, PatchTST et les trois Chronos-2 battent la naïve saisonnière** sur chacun des trois plis, avec des écarts nets (PatchTST : environ 14 % de MASE en moins sur chaque pli).
    *   **`chronos-2` bat tous nos modèles entraînés sur chaque pli**, et le contexte de 2 048 heures l'améliore encore sur chaque pli : c'est vrai **sur ce jeu de données**.
    *   **Les fuites testées n'ont presque pas d'effet dans cette configuration** (RevIN et DLinear) : les écarts sont du même ordre que le non-déterminisme du GPU.
    *   Les résultats démontrés ou dus au code : la largeur constante des baselines, l'absence de croisements des naïves, le tri qui ne peut pas augmenter la perte pinball, et le CRPS d'une prévision ponctuelle égal à son erreur absolue.

    **Conclusions fragiles** :

    *   **Le classement des modèles proches** : PatchTST contre `chronos-2-synth`, DLinear contre TCN, LSTM contre `snaive24`. Ils s'échangent la place selon le pli, et avec une seule graine, on ne connaît pas l'écart dû à l'initialisation.
    *   **La faiblesse du LSTM et du TCN** : sans réglage d'hyperparamètres et avec un budget trop court (meilleur pas au dernier pas pour 10 entraînements sur 12), elle peut venir du réglage plutôt que de l'architecture.
    *   **L'avance de Chronos-2 en zéro-shot** : à cause de la contamination, seule `chronos-2-synth` mesure un vrai zéro-shot, et elle est au niveau de PatchTST. L'avance de `chronos-2` sur nos modèles ne se transpose pas sûrement à un réseau jamais vu.
    *   **La généralité dans le temps** : trois plis de quatre semaines, tous en 2014, dont un seul contient les fêtes de fin d'année. L'écart-type entre plis est estimé sur trois valeurs.
    *   **Les coûts** : matériels différents (H100, L4, CPU), une seule mesure et des effets de démarrage (`chronos-2-small` au pli 1) ; seuls les ordres de grandeur comptent.

    -> Les conclusions qualitatives (apprendre bat la naïve, Chronos-2 est très fort ici) sont solides ; les classements fins entre modèles proches et la portée zéro-shot de Chronos-2 ne le sont pas.

### Question 5

- **Bonus (au choix) : chronos-2 avec --cross-learning (attention entre les 321 clients d’une même origine : une forme de canaux mélangés) ou avec --context-length 2048 ; PatchTST ou DLinear avec 3 graines (--seed 1, --seed 2) pour comparer l’écart entre graines et l’écart entre modèles ; DLinear sans RevIN (--no-revin), avec et sans fuite de normalisation.**

    J'ai choisi **`chronos-2` avec `--context-length 2048`** (exercice 5, question 5.1), sur les trois plis :

    | Modèle | MASE | Gain MASE / naïve saisonnière | CRPS (WQL) | Couverture 80 % | Largeur 80 % | Inférence (s / 1 000 fenêtres) |
    | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
    | `chronos-2` (336 h) | 0.784 ± 0.069 | +25.4 % | 0.0514 ± 0.0047 | 76.7 % | 0.170 | 1.2228 |
    | `chronos-2-ctx2048` | **0.759 ± 0.075** | **+27.9 %** | **0.0494 ± 0.0053** | 76.2 % | 0.160 | 6.4191 |

    Le contexte long **améliore les trois plis** (MASE 0.687, 0.727, 0.862 contre 0.716, 0.758, 0.878) : il donne le meilleur modèle du TP, avec des intervalles plus étroits mais une couverture un peu plus basse (76.2 % contre 76.7 %). L'inférence est **5.2 fois plus lente**.

    -> Donner plus d'historique à Chronos-2 est le gain le plus simple à obtenir, pour un coût d'inférence qui reste modeste.

---

*Ce TP nous a permis de construire un protocole complet de prévision probabiliste de séries temporelles : regarder la série avant de modéliser, évaluer sans fuite par backtesting à origine glissante avec des fenêtres figées, comparer des baselines naïves, des modèles entraînés (DLinear, LSTM, TCN, PatchTST) et un modèle de fondation en zéro-shot (Chronos-2) avec les mêmes métriques (MASE, CRPS, couverture), et mesurer ce que coûtent les fuites, la contamination et la calibration des intervalles.*

*Fin*
