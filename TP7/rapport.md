# Compte Rendu — TP7 : Représentations contrastives
**Cours :** CSC 8607 — Introduction au Deep Learning  
**Auteur :** Youssef DHOUIB

---

## Exercice 0 : Mise en place

> **Note :** Dans `tp7_env.sh`, j'ai remplacé l'activation par `mamba activate deeplearning`.

### Output du job (`logs/tp7-ex0-57749.out`)

![Exercice 0](ex0.png)

### Question 0.1

- **Les versions de torch, torchvision et tensorboard, et le GPU utilisé (sortie de ex0.sh).**

    ```text
    python       3.10.21
    torch        2.14.0+cu130 | CUDA 13.0
    torchvision  0.28.0
    tensorboard  2.20.0
    GPU          NVIDIA H100 NVL | 100.0 Go | bf16 : True
    CPU du job   4
    TP7_CIFAR    /tmp/ydhouib/tp7/cifar10 OK
    TP7_CUB_LOCAL /tmp/ydhouib/tp7/cub_256 OK
    TP7_TEACHER  /mnt/hdd/homes/jromero/tp7/checkpoints OK
    poids ResNet18_Weights.IMAGENET1K_V1 : OK
    ```

    On utilise torch **2.14.0** (CUDA 13.0), torchvision **0.28.0** et tensorboard **2.20.0**. Le job a été placé sur un **H100 NVL entier**, avec **100.0 Go** de mémoire et le support du bf16, et dispose de **4 CPU**. Les données CIFAR-10 et CUB sont bien copiées dans `/tmp`, et les poids ImageNet du ResNet-18 sont téléchargés.

---

## Exercice 1 : Pré-entraîner SimCLR sans étiquettes

> **Note :** Dans `common.py`, j'ai aussi complété `extract` et `knn_indices`, car l'évaluation k-NN de `train_simclr.py` en a besoin.

### Output du test de la perte

![Exercice 1_1](ex1_1.png)

### Output du job (`logs/tp7-ex1-57757.out`)

![Exercice 1_2](ex1_2.png)

### Courbes TensorBoard

![Exercice 1_3](ex1_3.png)

![Exercice 1_4](ex1_4.png)

Courbes de `train/epoch_s`, `train/loss` et `train/lr`, puis de `eval/knn_acc`, du run `simclr_e30`. Le lissage TensorBoard est à 0.6.

### Question 1.1

- **Résultats du test de la perte (étape 2). Expliquez les trois valeurs. Comparez la perte à la première itération de votre entraînement (journal de ex1.sh) à $\log(2N-1)$.**

    Avec $N = 256$, chaque ancre a $2N - 1 = 511$ candidats, et $\tau = 0.2$.

    *   **Deux vues identiques : 1.5690.** Le positif a une similarité de 1, soit un logit de $1/\tau = 5$, alors que les négatifs, tirés au hasard en dimension 128, ont une similarité proche de 0. Le positif a le plus grand logit, d'où une perte bien plus faible que $\log 511$. Elle reste loin de 0, car les 510 négatifs pèsent chacun environ $e^0 = 1$ : leur somme dépasse $e^5 \approx 148$.
    *   **Vues indépendantes : 6.3559.** Le positif n'est pas plus proche que les négatifs : la perte est au niveau du hasard parmi 511 candidats, $\log 511 = 6.2364$. Elle est un peu au-dessus, car le logit du positif est aléatoire et souvent plus petit que ceux de certains négatifs.
    *   **Toutes égales : 6.2364.** Toutes les similarités valent 1, donc tous les logits sont égaux et le softmax est uniforme : la perte vaut exactement $\log(2N-1) = \log 511 = 6.2364$. C'est le cas de l'effondrement (*collapse*) : la perte ne récompense pas une représentation qui envoie tout au même point.

    Au début de l'entraînement, avec $N = 512$, la perte vaut **6.8997**, pour $\log(2N-1) = \log 1023 = 6.9305$. Elle est très proche du hasard, à peine en dessous : même avec des poids aléatoires, les deux vues d'une même image partagent leur contenu et sont déjà un peu plus proches que deux images différentes.

    -> Au départ, le réseau ne distingue pas le positif des négatifs : la perte part du niveau du hasard, $\log(2N-1)$.

### Question 1.2

- **Pour $N = 512$, donnez les dimensions de la matrice des logits et le nombre de négatifs par ancre. Estimez la mémoire de cette matrice en fp32, et comparez-la au pic mémoire mesuré (peak_gb). Où passe la mémoire ?**

    La matrice des logits est de taille **$2N \times 2N = 1024 \times 1024$**, et chaque ancre a **$2N - 2 = 1022$ négatifs**.

    En fp32, elle occupe $1024^2 \times 4 \text{ o} \approx$ **4.2 Mo**. Même en comptant quelques copies (masque, softmax, gradient), on reste à quelques dizaines de Mo, contre un pic mesuré de **2.64 Go** : la matrice en représente moins de 0.2 %.

    La mémoire passe dans **les activations du ResNet-18**, gardées pour le backward. On traite $2N = 1024$ vues par pas, et comme on a supprimé le pas 2 et le max-pooling, les premières couches travaillent à la pleine résolution 32 × 32 avec 64 canaux. Les paramètres, eux, ne coûtent presque rien : environ 11.5 M paramètres × 12 octets (poids, gradient et moment de SGD), soit environ 0.14 Go.

    -> La matrice $2N \times 2N$ est minuscule : c'est le nombre de vues, donc la taille du batch, qui fixe la mémoire.

### Question 1.3

- **Insérez les courbes TensorBoard de la perte et de la précision k-NN. Continuent-elles de progresser à la fin du job ?**

    Elles **progressent encore, mais de plus en plus lentement**.

    La perte chute vite pendant le warm-up, de 5.4539 à l'époque 1 à 3.9443 à l'époque 5, puis descend régulièrement jusqu'à **3.0804** à l'époque 30. Sur les dernières époques, elle ne baisse presque plus : 3.1040, 3.0828 puis 3.0804.

    La précision k-NN monte de 0.6206 à l'époque 5 à **0.7804** à l'époque 30. Elle gagne encore 2.8 points entre les époques 20 et 25, mais seulement 1.2 point entre 25 et 30.

    Ce ralentissement vient du taux d'apprentissage : après le warm-up jusqu'à 0.6 à l'époque 5, il décroît en cosinus et devient presque nul à la fin du job (courbe `train/lr`). Le modèle n'a donc pas convergé : c'est le budget de 30 époques qui l'arrête.

    -> Avec un cosinus plus long, la représentation continuerait de s'améliorer, ce qui confirme que SimCLR demande des centaines d'époques.

### Question 1.4

- **CIFAR-10 a 10 classes. Avec $N = 512$, quelle proportion des négatifs d'une ancre sont en réalité des images de la même classe (faux négatifs) ? Est-ce gênant ?**

    Les classes sont équilibrées, donc chacune des 511 autres images du batch a une chance sur 10 d'être de la même classe que l'ancre. Environ **10 % des négatifs** sont donc des faux négatifs, soit environ 102 vues sur 1022.

    C'est **peu gênant** : 90 % des négatifs restent de vrais négatifs, et chacun n'est repoussé qu'en proportion de son poids dans le softmax. Le problème grandit avec une température faible, qui concentre le gradient sur les négatifs les plus proches, souvent de la même classe.

### Question 1.5

- **Que se passerait-il si l'on oubliait de masquer la diagonale de la matrice des logits ? (Indice : que vaut $s_{ii}$, et quel est son gradient ?)**

    Les vecteurs étant normalisés, **$s_{ii} = \hat{z}_i \cdot \hat{z}_i = 1$ toujours**. Son logit vaut donc $1/\tau = 5$, la valeur maximale possible, et son **gradient est nul**, puisque $s_{ii}$ est constant.

    Le terme $e^{1/\tau}$ s'ajoute alors comme une constante au dénominateur. Il prend une grande part du softmax sans que le réseau puisse le réduire : la perte ne peut plus descendre sous $\log 2$, même avec un positif parfait. Les négatifs, dont le poids $p_{ik}$ diminue d'autant, sont moins repoussés.

    -> Sans le masque, rien ne plante, mais l'uniformité est moins bien imposée et l'apprentissage est moins efficace.

---

## Exercice 2 : Évaluer les représentations

> **Note :** J'ai ajouté le script `plot_ex2.py`, qui trace la courbe de la question 2.2 à partir de `results_eval.csv`.

### Output du job (`logs/tp7-ex2a-57768.out`)

![Exercice 2_1](ex2_1.png)

![Exercice 2_2](ex2_2.png)

### Output du job (`logs/tp7-ex2b-57769.out`)

![Exercice 2_3](ex2_3.png)

### Fichiers de résultats

![Exercice 2_4](ex2_4.png)

### Question 2.1

- **Un tableau (k-NN et sonde linéaire, 100 % des étiquettes) pour : l'encodeur aléatoire, votre SimCLR, les six checkpoints de l'enseignant, et le supervisé. Pour le supervisé, donnez aussi la précision de sa propre tête (results_sup.csv).**

    | Encodeur | Époques | k-NN | Sonde linéaire | Tête propre |
    | :--- | :---: | :---: | :---: | :---: |
    | Aléatoire | — | 0.3901 | 0.4264 | — |
    | Mon SimCLR (`e30`) | 30 | 0.7800 | 0.8110 | — |
    | Enseignant | 10 | 0.6687 | 0.7315 | — |
    | Enseignant | 25 | 0.7034 | 0.7593 | — |
    | Enseignant | 50 | 0.7264 | 0.7700 | — |
    | Enseignant | 100 | 0.7140 | 0.7751 | — |
    | Enseignant | 200 | 0.7503 | 0.7957 | — |
    | Enseignant | 500 | **0.8753** | **0.8887** | — |
    | Supervisé (`sup-e30`) | 30 | **0.9271** | **0.9270** | **0.9260** |

    Toutes les mesures sont faites sur $h$, avec 100 % des étiquettes. Avec toutes les étiquettes, le supervisé reste devant, même face au SimCLR de 500 époques.

### Question 2.2

- **Tracez la précision (k-NN et sonde) des checkpoints de l'enseignant en fonction du nombre d'époques, avec une échelle logarithmique en abscisse, et placez-y votre propre point. Attention : les checkpoints sont des étapes d'un seul entraînement de 500 époques (encadré « Le compromis du budget »). Comment évolue la précision au fil de cet entraînement, et quel rôle joue le taux d'apprentissage ? Votre run complet de 30 époques fait-il mieux ou moins bien que le checkpoint de l'époque 25 ? Pourquoi ? Que dit cette courbe du budget nécessaire ?**

    ![Exercice 2_5](ex2_5.png)

    **Évolution de la précision :** elle **progresse lentement de l'époque 10 à l'époque 200, puis fait un bond à l'époque 500**. Le k-NN passe de 0.6687 à 0.7503 en 190 époques, et baisse même entre les époques 50 et 100 (0.7264 puis 0.7140). Il gagne ensuite 12.5 points entre les époques 200 et 500, pour finir à **0.8753**.

    **Rôle du taux d'apprentissage :** les checkpoints intermédiaires sont pris en plein cosinus, avec un taux encore élevé. Les poids bougent alors beaucoup d'un pas à l'autre, et la représentation n'est pas stabilisée, d'où la petite baisse à l'époque 100. C'est la fin du cosinus, quand le taux tend vers 0, qui donne le bond final.

    **Mon run de 30 époques contre l'époque 25 :** mon run fait **nettement mieux**, avec 0.7800 contre 0.7034 en k-NN et 0.8110 contre 0.7593 en sonde. Il dépasse même le checkpoint de l'époque 200 (0.7503 et 0.7957). Mon run va au bout de son cosinus, alors que le checkpoint de l'époque 25 est pris avec un taux encore proche du maximum.

    Côté budget, passer de 30 à 500 époques, soit environ 17 fois plus de calcul, apporte 9.5 points en k-NN et 7.8 points en sonde.

    -> Un checkpoint intermédiaire sous-estime ce qu'on obtiendrait avec le même budget : pour mesurer ce que coûte une bonne représentation, il faut comparer des entraînements menés au bout de leur cosinus.

### Question 2.3

- **Comparez la sonde linéaire sur $h$ et sur $z$. Le constat de l'article SimCLR (cours) se vérifie-t-il ? Pourquoi ?**

    | Encodeur | Étiquettes | Sonde sur $h$ | Sonde sur $z$ |
    | :--- | :---: | :---: | :---: |
    | Mon SimCLR (`e30`) | 100 % | **0.8110** | 0.7612 |
    | Mon SimCLR (`e30`) | 10 % | **0.7744** | 0.7423 |
    | Mon SimCLR (`e30`) | 1 % | **0.6890** | 0.6531 |
    | Enseignant, ép. 500 | 10 % | **0.8733** | 0.8638 |
    | Enseignant, ép. 500 | 1 % | **0.8070** | 0.7957 |

    Oui, le constat se vérifie : **la sonde sur $h$ fait toujours mieux que sur $z$**, de 5.0 points pour mon SimCLR avec toutes les étiquettes, et d'environ 1 point pour l'enseignant.

    La perte InfoNCE s'applique sur $z$ : elle pousse $z$ à être **invariant aux augmentations**, donc à oublier la couleur, le cadrage ou l'orientation. Or ces informations peuvent servir à distinguer les classes. La tête $g$ absorbe cet oubli, et $h$, en amont, garde davantage d'information. La tête réduit aussi la dimension de 512 à 128.

    NB : en k-NN, l'écart disparaît, et $z$ fait même un peu mieux avec 1 % des étiquettes (0.6876 contre 0.6791 pour mon SimCLR). C'est logique, car $z$ est entraîné précisément pour la similarité cosinus qu'utilise le k-NN.

### Question 2.4

- **Qu'est-ce qu'un « budget égal » entre SimCLR et le supervisé ? Proposez trois définitions (époques, images traitées par le réseau, temps GPU), et comparez vos deux entraînements de 30 époques selon chacune (durées dans results_simclr.csv et results_sup.csv).**

    *   **Époques :** les deux entraînements font **30 époques**, donc le budget est égal selon cette définition.
    *   **Images traitées par le réseau :** SimCLR traite deux vues par image, soit $97 \times 1024 = 99\,328$ vues par époque, et environ **2.98 M** en 30 époques. Le supervisé traite $50\,000$ images par époque, soit **1.5 M**. SimCLR fait donc environ **2 fois plus** de passes avant et arrière.
    *   **Temps GPU :** SimCLR a duré **10.0 min** sur un H100, contre **4.0 min** sur une L4 pour le supervisé (environ 7.5 s par époque).

    Le supervisé utilise donc moins de calcul selon les trois définitions, puisqu'il est 2.5 fois plus rapide sur une L4 que SimCLR sur un H100, nettement plus puissant. Il atteint pourtant 0.9271 en k-NN, contre 0.7800 pour mon SimCLR.

    NB : le `total_min` de SimCLR inclut aussi les 6 évaluations k-NN.

    -> Avec toutes les étiquettes, SimCLR n'est pas rentable : son intérêt n'est pas de battre le supervisé à budget égal, mais de se passer des étiquettes.

### Question 2.5

- **Avec 10 % et 1 % des étiquettes : comparez la sonde linéaire sur le SimCLR de l'enseignant (500 époques) au supervisé entraîné sur 10 % des étiquettes. Dans quelle situation le pré-entraînement auto-supervisé est-il le plus utile ?**

    | Encodeur | Étiquettes | k-NN | Sonde linéaire | Tête propre |
    | :--- | :---: | :---: | :---: | :---: |
    | SimCLR enseignant, ép. 500 | 10 % | 0.8576 | **0.8733** | — |
    | SimCLR enseignant, ép. 500 | 1 % | 0.8088 | **0.8070** | — |
    | Supervisé (`sup-e30-frac10`) | 10 % | 0.6382 | 0.6526 | **0.6456** |

    Avec 10 % des étiquettes, la sonde sur le SimCLR de l'enseignant atteint **0.8733**, contre 0.6456 pour le supervisé, soit 22.8 points de plus. Même avec **1 % des étiquettes** (500 images), elle atteint **0.8070** et bat encore de 16 points le supervisé entraîné sur 10 fois plus d'étiquettes. Mon SimCLR de 30 époques le bat aussi avec 1 % des étiquettes (0.6890).

    Le pré-entraînement auto-supervisé est le plus utile **quand on a beaucoup d'images mais peu d'étiquettes**. L'encodeur apprend sa représentation sur les 50 000 images sans étiquettes, et il ne reste qu'un classifieur linéaire à apprendre avec les quelques étiquettes disponibles. Le supervisé, lui, doit apprendre tout le réseau avec ces seules étiquettes, et sur-apprend.

### Question 2.6

- **L'encodeur aléatoire n'est pas au niveau du hasard (10 %). Pourquoi ?**

    L'encodeur aléatoire atteint **0.3901 en k-NN** et **0.4264 en sonde linéaire**, soit environ 4 fois le hasard.

    Un réseau aux poids aléatoires n'efface pas l'information de l'image : ses convolutions et ses ReLU calculent des **caractéristiques aléatoires** qui restent liées aux couleurs, aux contours et aux textures. Deux images qui se ressemblent pixel à pixel ont donc des $h$ proches, comme un k-NN sur les pixels bruts. Or sur CIFAR-10, la couleur et la forme globale sont déjà liées à la classe : un fond bleu pour un avion ou un bateau, un fond vert pour une grenouille ou un cerf.

    -> Le hasard (10 %) correspond à un modèle qui ne regarde pas l'image, pas à un réseau aléatoire qui la regarde.

---

## Exercice 3 : Température et augmentations

### Output du job (`logs/tp7-ex3-57772.out`)

![Exercice 3_1](ex3_1.png)

![Exercice 3_2](ex3_2.png)

### Output du job (`logs/tp7-ex3bis-57773.out`)

![Exercice 3_3](ex3_3.png)

### Fichier de résultats

![Exercice 3_4](ex3_4.png)

### Question 3.1

- **Un tableau des six runs : précision k-NN, alignement, uniformité, perte finale.**

    | Run | $\tau$ | Augmentations | k-NN | Alignement | Uniformité | Perte finale |
    | :--- | :---: | :--- | :---: | :---: | :---: | :---: |
    | `abl-ref` | 0.2 | complètes | **0.7019** | 0.3566 | -3.6965 | 2.6971 |
    | `abl-tau005` | 0.05 | complètes | 0.6763 | 0.3767 | -3.4433 | 0.7130 |
    | `abl-tau05` | 0.5 | complètes | 0.6697 | 0.2796 | -3.2921 | 4.6796 |
    | `abl-tau1` | 1.0 | complètes | 0.6225 | 0.2391 | -2.7925 | 5.4327 |
    | `abl-nocolor` | 0.2 | sans couleur | 0.4590 | 0.1596 | -3.8430 | 2.0166 |
    | `abl-nocrop` | 0.2 | sans recadrage | 0.4332 | 0.0202 | -3.9248 | 1.6042 |

    Tous les runs font 10 époques avec $N = 256$ et la même graine. L'alignement et l'uniformité sont mesurés sur $\hat{z}$ : plus ils sont bas, mieux c'est.

### Question 3.2

- **Effet de la température. Reliez vos observations au cours : poids donné aux négatifs difficiles, faux négatifs. Pourquoi la perte finale ne permet-elle pas de comparer deux températures ?**

    C'est **$\tau = 0.2$ qui donne le meilleur k-NN**, avec 0.7019. On perd 2.6 points avec $\tau = 0.05$ (0.6763), 3.2 points avec $\tau = 0.5$ (0.6697) et 7.9 points avec $\tau = 1$ (0.6225).

    Le gradient d'InfoNCE repousse chaque négatif en proportion de son poids $p_{ik} = \text{softmax}_k(s_{ik}/\tau)$. Avec un **$\tau$ petit**, presque tout le poids va aux négatifs les plus proches, comme un minage batch-hard automatique. Mais ces négatifs proches sont souvent des **faux négatifs**, de la même classe que l'ancre : le réseau les repousse aussi, et sépare des images qu'il faudrait regrouper. Avec un **$\tau$ grand**, tous les négatifs sont repoussés à peu près autant, et l'espace devient peu discriminant.

    Nos mesures le confirment. Quand $\tau$ augmente de 0.2 à 1, l'alignement s'améliore (de 0.3566 à 0.2391), mais l'uniformité se dégrade (de -3.6965 à -2.7925) : les négatifs sont moins repoussés, et les points s'étalent moins sur la sphère. Avec $\tau = 0.05$, l'alignement et l'uniformité sont tous deux moins bons qu'avec 0.2 (0.3767 et -3.4433) : en repoussant fortement les négatifs les plus proches, dont les faux négatifs, le réseau désorganise l'espace.

    **Pourquoi la perte finale ne permet pas de comparer :** la température change l'échelle des logits $s_{ik}/\tau$, donc la fonction de coût elle-même. Pour une même représentation, un $\tau$ plus petit écarte davantage le logit du positif de ceux des négatifs, et donne une perte plus faible. Deux températures optimisent deux fonctions différentes : on les compare sur une mesure commune, comme le k-NN. Dans nos runs, la perte finale croît avec $\tau$, de 0.7130 pour $\tau = 0.05$ à 5.4327 pour $\tau = 1$, sans aucun lien avec le k-NN.

### Question 3.3

- **Effet de la suppression de la distorsion de couleur, puis du recadrage. Quel « raccourci » le réseau peut-il prendre sans distorsion de couleur ?**

    Les deux suppressions font **chuter le k-NN** : de 0.7019 à **0.4590** sans distorsion de couleur (-24.3 points), et à **0.4332** sans recadrage (-26.9 points).

    **Sans distorsion de couleur**, les deux vues d'une même image gardent les mêmes couleurs. Le réseau peut alors **comparer les histogrammes de couleur** des deux vues pour reconnaître la paire, sans rien apprendre de la forme ni de l'objet. C'est un raccourci : la perte baisse, mais la représentation est peu utile pour classer.

    **Sans recadrage**, les deux vues ne diffèrent plus que par le retournement et les couleurs. La tâche devient trop facile, et le réseau n'apprend pas l'invariance à la position, à l'échelle ni à la partie de l'objet visible.

    Pourtant, ces deux runs ont les meilleurs alignement et uniformité (0.0202 et -3.9248 sans recadrage), et les pertes finales les plus basses. Ces mesures sont faites avec les mêmes augmentations affaiblies : elles montrent seulement que le réseau résout facilement une tâche devenue trop simple.

    -> Ce sont les augmentations qui définissent ce que le réseau considère comme « semblable » : la combinaison recadrage + couleur est la plus importante.

### Question 3.4

- **Ces conclusions, obtenues à 10 époques, valent-elles pour un entraînement de 500 époques ? Quelle expérience faudrait-il pour le vérifier, et combien coûterait-elle ?**

    **Pas forcément.** À 10 époques, on mesure surtout la vitesse d'apprentissage au début, pas la qualité finale. Une configuration plus difficile, comme une température basse ou des augmentations plus fortes, peut apprendre plus lentement au début et finir meilleure. L'exercice 2 l'a montré : une mesure prise en cours d'entraînement prédit mal le résultat final.

    Pour le vérifier, il faudrait refaire les six runs avec un cosinus complet de 500 époques, idéalement avec plusieurs graines pour mesurer le bruit. Avec la durée de l'enseignant (51 minutes pour 500 époques sur un GPU entier), cela représente $6 \times 51 \approx$ **5 h de GPU entier** pour une seule graine, et environ 15 h avec trois graines. Sur notre H100, avec 3 workers, un run de 10 époques dure environ 3.4 min, soit environ 2.8 h pour 500 époques : les six runs coûteraient environ **17 h**, et 50 h avec trois graines.

### Question 3.5

- **Pour aller plus loin : comparez abl-b64, abl-b64-acc4 et abl-ref. L'accumulation de gradients remplace-t-elle un vrai grand batch pour InfoNCE ? Pourquoi ?**

    | Run | $N$ par micro-batch | Accumulation | Batch effectif | Négatifs par ancre | k-NN |
    | :--- | :---: | :---: | :---: | :---: | :---: |
    | `abl-b64` | 64 | 1 | 64 | 126 | 0.6974 |
    | `abl-b64-acc4` | 64 | 4 | 256 | 126 | 0.6940 |
    | `abl-ref` | 256 | 1 | 256 | 510 | **0.7019** |

    L'accumulation n'apporte rien : `abl-b64-acc4` fait même un peu moins bien que `abl-b64`, avec 0.6940 contre 0.6974. Le vrai batch de 256 reste le meilleur, avec 0.7019.

    **Non**, l'accumulation ne remplace pas un vrai grand batch. InfoNCE ne se décompose pas en une somme de termes indépendants par micro-batch : chaque ancre ne voit que les $2 \times 64 - 2 = 126$ négatifs de son micro-batch, contre 510 avec un vrai batch de 256. L'accumulation donne le même nombre d'images par pas d'optimiseur, mais pas plus de négatifs, donc la tâche contrastive reste aussi facile. Son seul gain est la mémoire : 0.87 Go de pic, contre 1.42 Go pour `abl-ref`.

    NB : les écarts restent inférieurs à 1 point, avec une seule graine et 10 époques. `abl-b64` fait aussi 4 fois plus de pas d'optimiseur (781 par époque contre 195), ce qui compense en partie ses négatifs moins nombreux.

### Question 3.6

- **Comparez la durée d'une époque (epoch_s) entre les runs. Pourquoi les runs sans distorsion de couleur ou sans recadrage sont-ils plus rapides ? Qu'en déduisez-vous sur ce qui limite l'entraînement (séance 6) ?**

    | Run | `epoch_s` (dernière époque) | Durée des époques |
    | :--- | :---: | :---: |
    | `abl-ref` | 13.9 s | 13.9 à 32.6 s |
    | `abl-tau005` | 21.0 s | 13.9 à 23.0 s |
    | `abl-tau05` | 20.4 s | 20.4 à 22.6 s |
    | `abl-tau1` | 14.1 s | 14.0 à 21.0 s |
    | `abl-nocolor` | **11.6 s** | **6.9 à 11.6 s** |
    | `abl-nocrop` | 17.4 s | 17.1 à 18.5 s |

    `epoch_s` ne garde que la dernière époque, qui varie beaucoup pour une même configuration : de 13.9 à 21.0 s avec les augmentations complètes. On regarde donc la plage des époques. Le run **sans distorsion de couleur est nettement le plus rapide**, avec des époques de 6.9 à 11.6 s. Le run sans recadrage est plus régulier, autour de 17.5 s, mais pas clairement plus rapide que les runs complets.

    Retirer une augmentation accélère l'époque parce que **le CPU fait moins de travail par image**, alors que le calcul sur le GPU est le même pour tous les runs : le réseau et la taille du batch ne changent pas. Le gain est surtout visible sans couleur, car `ColorJitter` modifie quatre propriétés de l'image et coûte cher, alors que le recadrage d'une image de 32 px coûte peu.

    -> Si retirer une augmentation accélère l'époque, c'est que **l'entraînement est limité par le chargement des données**, avec 3 workers pour préparer deux vues de chaque image, et non par le calcul.

---

## Exercice 4 : Recherche d'images sur CUB-200

> **Note :** Dans `common.py` et `losses.py`, j'ai complété à cet exercice `recall_at_k`, `batch_hard_triplet` et `ArcFaceHead`.

### Output du test des pertes

![Exercice 4_1](ex4_1.png)

### Output du job (`logs/tp7-ex4-57774.out`)

![Exercice 4_2](ex4_2.png)

### Courbes TensorBoard

![Exercice 4_3](ex4_3.png)

![Exercice 4_4](ex4_4.png)

Courbes de `train/loss` et `val/recall@k` des runs `cub_triplet` (vert) et `cub_arcface` (gris), puis de `train/active_frac` du run `cub_triplet`. Le lissage TensorBoard est à 0.6.

### Output du job (`logs/tp7-ex4bis-57775.out`)

![Exercice 4_5](ex4_5.png)

### Fichier de résultats

![Exercice 4_6](ex4_6.png)

### Question 4.1

- **Résultats du test de l'étape 1 : expliquez la valeur du triplet pour des classes parfaitement séparées. Puis un tableau des Recall@1, 2, 4 et 8 pour imagenet, triplet et arcface.**

    Le test donne **0.3534** pour le triplet sur des embeddings aléatoires, avec 100 % d'ancres actives, **0.0** pour des classes séparées, et **13.4201** pour ArcFace, avec un gradient fini.

    Avec des classes parfaitement séparées, le triplet vaut **0** : les images d'une même classe ont le même vecteur, donc $d_{ap} \approx 0$, et deux classes différentes sont sur des axes orthogonaux, donc $d_{an} = \sqrt{2 - 2 \times 0} = \sqrt{2} \approx 1.41$. Le terme $d_{ap} - d_{an} + m = 0 - 1.41 + 0.2$ est négatif pour toutes les ancres, et le ReLU l'annule : aucune ancre n'est active.

    | Embedding | R@1 | R@2 | R@4 | R@8 |
    | :--- | :---: | :---: | :---: | :---: |
    | `imagenet` (512, sans entraînement) | 0.4784 | 0.6055 | **0.7326** | **0.8385** |
    | `triplet` | 0.4659 | 0.5908 | 0.7110 | 0.8194 |
    | `arcface` | **0.4954** | **0.6193** | 0.7301 | 0.8309 |

    Les Recall@k sont mesurés sur les 100 espèces de test, jamais vues à l'entraînement. ArcFace gagne 1.7 point de R@1 sur la référence `imagenet`, alors que le triplet en perd 1.3. Pour $k \geq 4$, la référence reste même la meilleure.

### Question 4.2

- **Insérez les courbes de Recall@1 de validation et de perte pour les deux pertes, et celle de la proportion d'ancres actives du triplet. À quelle époque le meilleur modèle est-il atteint (best_epoch) ? Comment évolue la proportion d'ancres actives, et pourquoi ?**

    Le meilleur modèle est atteint à l'époque **10** pour le triplet (R@1 de validation de 0.8607) et à l'époque **5** pour ArcFace (0.8691).

    Les deux pertes baissent pendant les 15 époques : de 0.2304 à 0.1318 pour le triplet, et de 12.6796 à 1.6144 pour ArcFace. Le R@1 de validation, lui, plafonne vite. Celui d'ArcFace atteint son maximum dès l'époque 5, puis redescend à 0.8364 à l'époque 15. Celui du triplet oscille entre 0.8263 et 0.8607, sans tendance nette.

    La proportion d'ancres actives **reste à 1 jusqu'à l'époque 9 environ, puis descend vers 0.71 à l'époque 15** (courbe brute). Une ancre est active tant que son négatif le plus proche n'est pas à plus de $m$ au-delà de son positif le plus loin. Au début, l'encodeur ImageNet ne sépare pas les espèces voisines, et toutes les ancres violent la marge. Au fil de l'entraînement, les 80 espèces vues se séparent, et de plus en plus d'ancres respectent la marge : leur coût devient nul. Comme on prend toujours le cas le plus difficile du batch, une grande partie des ancres reste active.

### Question 4.3

- **Comparez le Recall@1 sur les classes d'entraînement (R1_train_classes), sur les classes de validation (R1_val) et sur le test. Que mesurent ces écarts ? Pourquoi la perte d'entraînement ne suffit-elle pas à choisir l'époque ?**

    | Embedding | R@1 classes d'entraînement | R@1 validation | R@1 test |
    | :--- | :---: | :---: | :---: |
    | `imagenet` | 0.6098 | 0.8641 | 0.4784 |
    | `triplet` | 0.8048 | 0.8607 | 0.4659 |
    | `arcface` | **0.8771** | 0.8691 | 0.4954 |

    Les trois colonnes n'ont pas le même nombre d'espèces : 80 pour les classes d'entraînement, 20 pour la validation et 100 pour le test. Avec moins d'espèces à confondre, le Recall@1 est plus élevé : c'est pourquoi la validation dépasse les autres colonnes, même sans entraînement. On compare donc chaque colonne à la référence `imagenet`.

    Sur les classes d'entraînement, l'entraînement fait gagner **19.5 points** au triplet et **26.7 points** à ArcFace. Sur les classes jamais vues, le gain disparaît presque : de -0.3 à +0.5 point en validation, et de -1.3 à +1.7 point en test. Cet écart mesure le **sur-apprentissage aux espèces vues** : l'encodeur apprend à reconnaître ces 80 espèces-là, ce qui ne l'aide presque pas à séparer des espèces nouvelles.

    La perte d'entraînement est calculée sur les classes vues : elle baisse pendant les 15 époques, alors que le R@1 de validation d'ArcFace baisse après l'époque 5.

    -> Pour choisir l'époque, il faut une mesure sur des classes jamais vues, d'où la validation par classes.

### Question 4.4

- **Le recouvrement entre CUB et ImageNet biaise-t-il votre comparaison ? Lesquels de vos chiffres sont concernés, et quel protocole éviterait ce biais ?**

    **Oui, en partie.** Les trois embeddings partent du même ResNet-18 pré-entraîné sur ImageNet. Si certaines images de test de CUB figurent dans ImageNet, le réseau les a déjà vues, et **tous les Recall@k de test sont surestimés**, en particulier celui de la référence `imagenet` (R@1 = 0.4784), qui n'utilise que ces poids.

    La comparaison entre triplet et ArcFace est moins touchée, puisque les deux méthodes partent du même biais. En revanche, le faible gain de l'entraînement sur la référence (au plus 1.7 point) est difficile à interpréter, car la référence est peut-être avantagée.

    Pour éviter ce biais, il faudrait pré-entraîner l'encodeur sur un jeu sans les images de CUB, par exemple ImageNet dont on a retiré les images en double avec CUB, ou bien choisir un jeu de test sans recouvrement avec les données de pré-entraînement.

### Question 4.5

- **À la maison : avec la seconde graine, l'écart entre triplet et ArcFace est-il plus grand que l'écart entre deux graines d'une même méthode ? Que conclure de votre comparaison ? Commentez l'effet de la marge d'ArcFace, en la choisissant d'après la validation.**

    | Run | Graine | Marge | `best_epoch` | R@1 validation | R@1 test |
    | :--- | :---: | :---: | :---: | :---: | :---: |
    | `triplet` | 0 | 0.2 | 10 | 0.8607 | 0.4659 |
    | `triplet-s1` | 1 | 0.2 | 5 | 0.8708 | 0.4683 |
    | `arcface` | 0 | 0.3 | 5 | 0.8691 | **0.4954** |
    | `arcface-s1` | 1 | 0.3 | 3 | **0.8750** | 0.4831 |
    | `arcface-m05` | 0 | 0.5 | 3 | 0.8607 | 0.4728 |

    **Oui, mais de peu.** Entre deux graines, le R@1 de test varie de 0.2 point pour le triplet et de 1.2 point pour ArcFace. Entre les deux méthodes, l'écart est de 3.0 points avec la graine 0 et de 1.5 point avec la graine 1, soit 2.2 points en moyenne (0.4893 contre 0.4671).

    ArcFace fait donc un peu mieux que le triplet, et l'écart dépasse le bruit entre graines. Mais avec deux graines seulement, la conclusion reste fragile, et ArcFace ne bat pas nettement la référence `imagenet` : +1.7 point avec la graine 0, -0.5 point avec la graine 1.

    **Marge d'ArcFace :** d'après la validation, on garde **$m = 0.3$** (0.8691 contre 0.8607 pour $m = 0.5$). Le test le confirme, avec 0.4954 contre 0.4728. Une marge plus grande rend la tâche plus dure sur les espèces vues, et spécialise davantage l'encodeur sur ces espèces : son meilleur modèle est atteint dès l'époque 3.

### Question 4.6

- **À la maison : ex4bis.sh entraîne aussi les deux pertes avec un taux d'apprentissage de l'encodeur de $3 \cdot 10^{-5}$ au lieu de $10^{-4}$. Comparez à la référence imagenet. Le faible gain de l'entraînement vient-il d'un mauvais réglage ? Qu'est-ce qui limite ici l'apport du fine-tuning, et que faudrait-il essayer ?**

    | Run | lr de l'encodeur | `best_epoch` | R@1 validation | R@1 test |
    | :--- | :---: | :---: | :---: | :---: |
    | `imagenet` | — | — | 0.8641 | 0.4784 |
    | `triplet` | $10^{-4}$ | 10 | 0.8607 | 0.4659 |
    | `triplet-lr3e5` | $3 \cdot 10^{-5}$ | 10 | 0.8624 | 0.4772 |
    | `arcface` | $10^{-4}$ | 5 | 0.8691 | 0.4954 |
    | `arcface-lr3e5` | $3 \cdot 10^{-5}$ | 15 | **0.8758** | **0.5039** |

    Le taux plus faible aide un peu : le triplet remonte au niveau de la référence (0.4772 contre 0.4784), et ArcFace atteint le meilleur R@1 de test, **0.5039**, soit 2.6 points au-dessus de la référence. Son meilleur modèle est à la dernière époque : en modifiant moins l'encodeur, il ne se spécialise plus sur les espèces vues.

    Le gain reste faible, donc il ne vient pas seulement d'un mauvais réglage. L'apport du fine-tuning est limité par **les données** : on n'entraîne que sur 80 espèces, avec une soixantaine d'images chacune, alors que le test porte sur 100 autres espèces. L'encodeur ImageNet a déjà appris des caractéristiques générales, et le fine-tuning risque surtout de le spécialiser sur les espèces vues.

    Il faudrait essayer de geler la plus grande partie de l'encodeur et de n'entraîner que les dernières couches et la projection, d'utiliser des augmentations plus fortes, ou de partir d'un encodeur plus grand.

---

## Exercice 5 : Visualiser et analyser les échecs

### Output du job (`logs/tp7-ex5-57776.out`)

![Exercice 5_1](ex5_1.png)

### Question 5.1

- **Captures du projector (t-SNE ou UMAP) pour CIFAR-10 : encodeur aléatoire, votre SimCLR, SimCLR de l'enseignant, supervisé. Quelles classes se mélangent, et pour quel encodeur ? Qu'apprend-on que les chiffres de l'exercice 2 ne disaient pas ?**

    ![Exercice 5_2](ex5_2.png)

    ![Exercice 5_3](ex5_3.png)

    ![Exercice 5_4](ex5_4.png)

    ![Exercice 5_5](ex5_5.png)

    Projections UMAP (2D, 15 voisins, MinDist 0.1) des 2 000 images de test, colorées par classe : encodeur aléatoire, mon SimCLR (30 époques), SimCLR de l'enseignant (500 époques) et supervisé.

    NB : le projector affiche les vignettes des images, teintées par la couleur de leur classe, à la place des points.

    - **Encodeur aléatoire :** deux nuages où **toutes les classes se mélangent**. Les images se regroupent par couleur et par luminosité, pas par contenu.
    - **Mon SimCLR (30 époques) :** un **continuum** plutôt que des amas. Automobile et camion sont accolés en haut et se mélangent un peu. Avion et bateau se mélangent au milieu, avec oiseau à la transition. En bas, **chat, chien, grenouille et cerf forment une seule masse**, et cheval est un peu à part.
    - **Enseignant (500 époques) :** les véhicules (automobile et camion) forment un **amas bien séparé**. Bateau et avion sont proches, avec oiseau entre eux et les animaux. Cerf, cheval et grenouille se détachent, mais **chat et chien restent mélangés**.
    - **Supervisé :** environ **9 amas compacts et nets**. Seuls **chat et chien** sont accolés, quelques chiens tombent dans l'amas des chevaux, et oiseau est proche d'avion.

    Les chiffres de l'exercice 2 donnaient un seul score global (k-NN 0.7804, 0.8753 puis 0.9271). La projection montre **quelles classes se confondent** : ce sont toujours les mêmes groupes visuellement proches (chat et chien, automobile et camion, avion, bateau et oiseau). Les époques en plus de l'enseignant séparent d'abord les véhicules des animaux, et même le supervisé ne sépare pas complètement chat et chien.

    -> SimCLR organise l'espace par ressemblance visuelle, et les étiquettes servent surtout à séparer les classes qui se ressemblent.

### Question 5.2

- **Captures pour CUB, triplet et ArcFace. Les amas d'une méthode sont-ils plus compacts ou mieux séparés ? Appuyez-vous sur les voisinages, pas sur la taille des amas.**

    ![Exercice 5_6](ex5_6.png)

    ![Exercice 5_7](ex5_7.png)

    Projections UMAP (mêmes réglages) des 1 165 images des 20 premières espèces de test, pour le triplet puis pour ArcFace.

    Les deux projections ont **la même structure**. Quelques espèces au plumage distinctif (pélican blanc, corbeaux…) forment de **petits amas isolés**, où les voisins sont de la même espèce. Les autres, surtout **les 8 espèces de moineaux et les pies-grièches**, se retrouvent dans **un grand amas commun**, où les voisins d'une image appartiennent souvent à une autre espèce. Dans cet amas, ArcFace semble regrouper un peu mieux les images d'une même espèce, mais l'écart n'est pas net à l'œil.

    -> Aucune méthode n'est clairement mieux séparée sur la projection, ce qui est cohérent avec le faible écart de R@1 (0.4954 pour ArcFace contre 0.4659 pour le triplet) : les deux confondent les mêmes espèces proches.

### Question 5.3

- **Insérez failures_triplet.png et failures_arcface.png. Classez les échecs (espèces très proches, pose ou cadrage, arrière-plan dominant, mâle et femelle d'aspect différent, occultation, autre). Pour chaque catégorie, proposez une hypothèse et un remède.**

    ![Échecs du triplet](failures_triplet.png)

    ![Échecs d'ArcFace](failures_arcface.png)

    Chaque ligne montre une requête ratée en Recall@1 (cadre bleu), puis ses 5 plus proches voisins : cadre vert pour la même espèce, rouge pour une autre. Le triplet rate **3171** requêtes sur **5924** (R@1 de 0.4647), et ArcFace **2997** (R@1 de 0.4941). Chaque grille montre 8 de ces échecs, tirés au hasard.

    | Catégorie | Nombre d'échecs (triplet / ArcFace) | Hypothèse | Remède |
    | :--- | :---: | :--- | :--- |
    | Espèces très proches | 5 / 3 | Les espèces ne diffèrent que par un détail fin (bec, barre alaire) que l'image de 224 px et l'encodeur rendent mal. | Images en plus haute résolution, ou recadrage sur l'oiseau ; plus d'exemples difficiles dans les batchs. |
    | Pose ou cadrage | 1 / 1 | L'encodeur n'est pas assez invariant à l'angle de vue et à l'échelle : un oiseau de face ressemble plus à un autre oiseau de face. | Augmentations de recadrage et de rotation plus fortes ; plusieurs vues par espèce dans les batchs. |
    | Arrière-plan dominant | 1 / 0 | L'oiseau est petit, et l'encodeur compare surtout le fond (eau, ciel, branches). | Recadrage sur la boîte englobante de l'oiseau, ou masquage du fond. |
    | Mâle et femelle d'aspect différent | 0 / 1 | Une même espèce forme deux groupes visuels, et l'un ressemble davantage à une autre espèce. | Plusieurs prototypes par espèce (ArcFace à sous-centres), ou une marge plus souple. |
    | Occultation | 0 / 1 | Une partie de l'oiseau est cachée, et l'embedding perd l'information. | Augmentations d'effacement aléatoire (*random erasing*). |
    | Autre : motif de couleur partagé | 1 / 2 | Des espèces éloignées partagent un motif de couleur (noir et orange, calotte noire et blanche, sourcil blanc), et l'embedding s'appuie sur ce motif plus que sur la forme. | Plus de négatifs difficiles entre espèces au même motif ; images en plus haute résolution pour que la forme compte davantage. |

    La catégorie la plus fréquente est **espèces très proches** (5 échecs sur 8 pour le triplet, 3 sur 8 pour ArcFace) : troglodytes (Rock Wren pris pour Winter Wren), viréos, parulines jaunes (Canada, Kentucky, Nashville Warbler) et sternes (Caspian Tern contre Forster, Arctic et Common Tern). Viennent ensuite les **motifs de couleur partagés** : Barn Swallow et mâle d'American Redstart (noir et orange), White-crowned Sparrow et Least Tern (calotte noire et blanche), Red-eyed Vireo et Black-throated Sparrow (sourcil blanc). Les autres échecs sont isolés : une American Redstart ailes déployées et un Geococcyx petit et dans l'ombre (pose ou cadrage), un Blue-headed Vireo dans les branchages (arrière-plan), un Mourning Warbler caché dans les branches (occultation), et une American Redstart grise et jaune (femelle ou jeune mâle) plus proche d'une Golden-winged Warbler que des mâles de son espèce.

    NB : dans 11 lignes sur 16, la bonne espèce apparaît parmi les 5 voisins, donc ces échecs disparaissent en Recall@5. Avec 8 échecs par méthode, l'écart entre triplet et ArcFace n'est pas significatif.

    -> Les échecs sont rarement grossiers : les deux méthodes confondent surtout des espèces que seul un détail fin distingue, et c'est là qu'il faut agir (résolution, recadrage sur l'oiseau, négatifs difficiles).

### Question 5.4

- **Rappelez les limites de t-SNE et UMAP pour interpréter vos captures (cours).**

    t-SNE et UMAP **préservent les voisinages locaux, mais pas la géométrie globale**. La **taille des amas** et les **distances entre amas** ne veulent presque rien dire : un amas compact peut correspondre à des points éloignés dans l'espace d'origine, et deux amas proches à l'écran peuvent être loin l'un de l'autre. De plus, le résultat change avec les paramètres (perplexité pour t-SNE, nombre de voisins pour UMAP) et avec l'initialisation aléatoire.

    -> Il faut lire les voisinages et appuyer chaque conclusion sur une mesure, comme le k-NN ou le Recall@k, plutôt que sur la forme de la projection.

---

## Rapport final

### Output du script summarize.py

![Rapport final 1](final_1.png)

![Rapport final 2](final_2.png)

### Question 1

- **Tableaux comparatifs : tous les encodeurs CIFAR-10 (k-NN, sonde linéaire, fraction d'étiquettes, coût en temps GPU), puis toutes les configurations CUB (Recall@k, graines).**

    | Encodeur | Étiquettes | k-NN | Sonde linéaire | Coût de l'entraînement |
    | :--- | :---: | :---: | :---: | :---: |
    | Aléatoire | 100 % | 0.3901 | 0.4264 | 0 |
    | Aléatoire | 10 % | 0.3227 | 0.3774 | 0 |
    | Aléatoire | 1 % | 0.2489 | 0.2645 | 0 |
    | Mon SimCLR (`e30`) | 100 % | 0.7800 | 0.8110 | 10.0 min (H100) |
    | Mon SimCLR (`e30`) | 10 % | 0.7405 | 0.7744 | 10.0 min (H100) |
    | Mon SimCLR (`e30`) | 1 % | 0.6791 | 0.6890 | 10.0 min (H100) |
    | Enseignant, ép. 10 | 100 % | 0.6687 | 0.7315 | ≈ 1.0 min |
    | Enseignant, ép. 25 | 100 % | 0.7034 | 0.7593 | ≈ 2.6 min |
    | Enseignant, ép. 50 | 100 % | 0.7264 | 0.7700 | ≈ 5.1 min |
    | Enseignant, ép. 100 | 100 % | 0.7140 | 0.7751 | ≈ 10.2 min |
    | Enseignant, ép. 200 | 100 % | 0.7503 | 0.7957 | ≈ 20.4 min |
    | Enseignant, ép. 500 | 100 % | 0.8753 | 0.8887 | 51 min |
    | Enseignant, ép. 500 | 10 % | **0.8576** | **0.8733** | 51 min |
    | Enseignant, ép. 500 | 1 % | **0.8088** | **0.8070** | 51 min |
    | Supervisé (`sup-e30`) | 100 % | **0.9271** | **0.9270** | 4.0 min (L4) |
    | Supervisé (`sup-e30-frac10`) | 10 % | 0.6382 | 0.6526 | 0.7 min (L4) |

    Toutes les mesures sont faites sur $h$. Le coût des checkpoints intermédiaires de l'enseignant est estimé au prorata des 51 min de son entraînement complet sur un GPU entier (énoncé), et celui des évaluations n'est pas compté.

    | Run | Graine | Marge | lr de l'encodeur | `best_epoch` | R@1 validation | R@1 | R@2 | R@4 | R@8 | Durée |
    | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
    | `imagenet` | 0 | — | — | — | 0.8641 | 0.4784 | 0.6055 | 0.7326 | 0.8385 | 0.2 min |
    | `triplet` | 0 | 0.2 | $10^{-4}$ | 10 | 0.8607 | 0.4659 | 0.5908 | 0.7110 | 0.8194 | 1.6 min |
    | `triplet-s1` | 1 | 0.2 | $10^{-4}$ | 5 | 0.8708 | 0.4683 | 0.5955 | 0.7223 | 0.8133 | 1.6 min |
    | `triplet-lr3e5` | 0 | 0.2 | $3 \cdot 10^{-5}$ | 10 | 0.8624 | 0.4772 | 0.6080 | 0.7338 | 0.8366 | 1.5 min |
    | `arcface` | 0 | 0.3 | $10^{-4}$ | 5 | 0.8691 | 0.4954 | 0.6193 | 0.7301 | 0.8309 | 1.6 min |
    | `arcface-s1` | 1 | 0.3 | $10^{-4}$ | 3 | 0.8750 | 0.4831 | 0.6067 | 0.7232 | 0.8207 | 1.6 min |
    | `arcface-m05` | 0 | 0.5 | $10^{-4}$ | 3 | 0.8607 | 0.4728 | 0.6004 | 0.7215 | 0.8209 | 1.5 min |
    | `arcface-lr3e5` | 0 | 0.3 | $3 \cdot 10^{-5}$ | 15 | **0.8758** | **0.5039** | **0.6364** | **0.7473** | **0.8418** | 1.4 min |

    Les Recall@k sont mesurés sur les 100 espèces de test, et les durées sur un H100.

    Sur CIFAR-10, **avec toutes les étiquettes, le supervisé est le meilleur et le moins cher** : 0.9271 en k-NN, en 4.0 min sur une L4. **Avec 10 % des étiquettes, l'ordre s'inverse** : la sonde sur l'enseignant atteint 0.8733, contre 0.6526 pour le supervisé, et même mon SimCLR de 10 min fait mieux (0.7744).

    Sur CUB, **`arcface-lr3e5` est la seule configuration qui dépasse la référence `imagenet` pour tous les $k$**, avec 2.6 points de plus en R@1. Les autres écarts à la référence sont du même ordre que l'écart entre deux graines, de 0.2 point pour le triplet à 1.2 point pour ArcFace.

    -> SimCLR est rentable quand les étiquettes sont rares, alors que le fine-tuning sur CUB n'apporte que quelques points à un encodeur ImageNet.

### Question 2

- **Analyse des courbes et des visualisations : convergence de SimCLR, effet de la température et des augmentations, évolution des triplets actifs, organisation des espaces. Appuyez chaque affirmation sur une mesure ou une capture.**

    *   **Convergence de SimCLR :** la perte part du niveau du hasard (6.8997, pour $\log 1023 = 6.9305$) et descend à **3.0804** en 30 époques, pendant que le k-NN monte de 0.6206 à l'époque 5 à **0.7804** (`ex1_3.png`, `ex1_4.png`). Les deux progressent encore à la fin : c'est le budget qui arrête l'entraînement. L'enseignant atteint 0.8753 après 500 époques, avec un bond final quand le taux d'apprentissage tend vers 0 (`ex2_5.png`).
    *   **Température :** $\tau = 0.2$ donne le meilleur k-NN (0.7019). Avec $\tau = 0.05$, le réseau repousse surtout les négatifs les plus proches, souvent des faux négatifs (0.6763). Avec $\tau = 1$, les négatifs sont moins repoussés : l'uniformité passe de -3.6965 à -2.7925, et le k-NN tombe à 0.6225.
    *   **Augmentations :** ce sont elles qui comptent le plus. Sans distorsion de couleur ou sans recadrage, le k-NN perd 24.3 et 26.9 points, alors que ces runs ont la perte et l'alignement les plus bas : la tâche devient trop facile.
    *   **Triplets actifs :** leur proportion reste à 1 jusqu'à l'époque 9 environ, puis descend à 0.71 à l'époque 15 (`ex4_4.png`), car les 80 espèces vues se séparent. Le R@1 de validation, lui, plafonne : le meilleur modèle est atteint entre les époques 3 et 10 pour tous les runs à $10^{-4}$.
    *   **Organisation des espaces :** sur CIFAR-10, les images se regroupent par couleur avec l'encodeur aléatoire, forment un continuum avec mon SimCLR, des groupes séparés avec l'enseignant et environ 9 amas nets avec le supervisé. Chat et chien restent mélangés pour tous les encodeurs (`ex5_2.png` à `ex5_5.png`). Sur CUB, les espèces distinctives sont isolées et les moineaux mélangés (`ex5_6.png`, `ex5_7.png`), et la plupart des échecs viennent d'espèces très proches (5 sur 8 pour le triplet, 3 sur 8 pour ArcFace).

    -> Sur les deux tâches, l'espace appris dépend surtout de ce qu'on définit comme « semblable » (augmentations, étiquettes) et du budget, et on le juge sur une mesure faite sur des données non vues (k-NN, Recall@k), jamais sur la perte.

### Question 3

- **Recommandation argumentée : une entreprise dispose d'un million d'images non annotées et de 5 000 images annotées. Quand recommanderiez-vous un pré-entraînement auto-supervisé ? Et pour construire un moteur de recherche de produits similaires, quelle perte choisiriez-vous, et à quel coût de calcul ?**

    **Pré-entraînement auto-supervisé :** on le recommanderait ici, car **les étiquettes sont rares** : 5 000 images annotées, soit 0.5 % du million d'images. C'est la situation de l'exercice 2 : avec 1 % des étiquettes, la sonde sur le SimCLR de l'enseignant atteint 0.8070, contre 0.6526 pour le supervisé entraîné sur 10 fois plus d'étiquettes. Avec toutes les étiquettes, au contraire, le supervisé gagne (0.9271 contre 0.8753 en k-NN) et coûte bien moins cher.

    Il est surtout utile si les images de l'entreprise sont **loin d'ImageNet** (images industrielles, médicales…). Si elles en sont proches, on commencerait par un encodeur ImageNet, qui est gratuit : sur CUB, il fait presque aussi bien que nos fine-tunings (0.4784 de R@1, contre 0.5039 au mieux).

    Le coût est élevé, car SimCLR demande des **centaines d'époques et de grands batchs**. L'enseignant a demandé 51 min pour 500 époques sur 50 000 images de 32 px. Un million d'images, c'est 20 fois plus d'images, et à 224 px un ResNet-18 standard calcule environ 3 fois plus qu'à 32 px dans notre version sans pas 2 ni max-pooling. On estime donc environ **50 h de GPU entier** pour 500 époques, ou environ 10 h pour 100 époques, avec un chargement des données qui risque de limiter le débit (exercice 3).

    **Moteur de recherche de produits :** on choisirait **ArcFace**, entraîné sur les 5 000 images annotées en partant de l'encodeur pré-entraîné. Dans nos mesures, il bat le triplet de 2.2 points de R@1 en moyenne sur deux graines, et c'est le seul qui dépasse la référence pour tous les $k$ (0.5039 de R@1 avec un taux de $3 \cdot 10^{-5}$). Il faut des identifiants de produit avec plusieurs images chacun, une validation sur des produits jamais vus pour choisir l'époque, et plusieurs graines, car les écarts sont proches du bruit.

    Ce fine-tuning coûte peu : environ **1.5 min sur un H100** pour 15 époques sur CUB, dont le jeu d'entraînement a une taille proche de 5 000 images. La recherche est aussi bon marché : un million d'embeddings de dimension 128 occupe 0.5 Go en fp32, et un k-NN se réduit à un produit matriciel.

    -> On recommande un pré-entraînement auto-supervisé coûteux sur le million d'images seulement si les images sont loin d'ImageNet, puis un fine-tuning ArcFace de quelques minutes sur les 5 000 images annotées.

---
---

*Ce TP nous a permis d'apprendre une représentation sans étiquettes avec SimCLR et la perte InfoNCE, de l'évaluer gelée par k-NN et sonde linéaire face au supervisé, de comprendre le rôle de la température et des augmentations, et de construire une recherche d'images d'oiseaux avec la triplet loss et ArcFace, évaluée en Recall@k et analysée avec le projector de TensorBoard.*

*Fin*
