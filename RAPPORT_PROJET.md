# Detection of Personal Protective Equipment (PPE)

Rapport de projet. Les chiffres proviennent des fichiers produits pendant le projet : `outputs/dataset_analysis/summary.txt`, `outputs/feature_extraction/summary.txt`, `outputs/training/ppe_yolov8n/run_report.json`, `outputs/training/ppe_yolov8n/results.csv` et `outputs/evaluation/metrics.json`. L'entraînement n'a pas été relancé pour ce rapport.

## 1. Introduction et contexte

Sur un chantier, le casque et le gilet haute visibilité réduisent le risque qu'un ouvrier soit heurté ou blessé à la tête. Les contrôler un par un prend du temps, et un contrôle visuel ponctuel ne couvre pas toute la journée.

Ce projet de computer vision construit une chaîne simple : détecter les personnes, les casques et les gilets sur une image, puis proposer un statut de conformité pour chaque personne détectée. Le détecteur est un YOLOv8-nano affiné sur un jeu d'images public. La conformité n'est pas une quatrième classe du réseau. Elle se déduit de la position des boîtes.

Le travail suit quatre phases : prétraitement, extraction de caractéristiques, apprentissage, puis reconnaissance. La démonstration finale est une interface Streamlit qui charge les poids déjà entraînés.

## 2. Problématique

Une image de chantier contient souvent plusieurs personnes, parfois coupées par le cadre, de dos, éloignées ou masquées. Il ne suffit pas de dire que l'image contient un casque et un gilet. Il faut rattacher chaque équipement à une personne, et refuser de compter un casque tenu à la main comme un casque porté.

Le modèle ne prédit que trois classes : `person`, `helmet` et `vest`. Il ne prédit pas `no-helmet` ni `no-vest`. Une boîte absente peut vouloir dire que l'équipement n'est pas là, ou que le modèle ne l'a pas vu. L'absence de détection ne prouve donc pas l'absence de l'équipement.

## 3. Objectifs

1. Préparer un dataset public qui contient les trois classes, avec des annotations YOLO valides.
2. Montrer les cartes de caractéristiques du backbone YOLOv8n, sans créer un second extracteur.
3. Affiner YOLOv8n à 416 × 416 pixels et garder le meilleur point de contrôle de validation.
4. Évaluer ce point de contrôle sur le split test, qui ne sert pas à choisir les hyperparamètres.
5. Associer casques et gilets aux personnes par une règle géométrique documentée.
6. Présenter le résultat dans une interface, avec le temps de traitement et le statut de chaque personne.

## 4. Technologies utilisées

L'environnement visé est Python 3.11. Les versions installées pour ce projet sont fixées dans `requirements.txt` :

| Bibliothèque | Version |
| --- | --- |
| torch | 2.15.0 |
| torchvision | 0.29.2 |
| ultralytics | 8.4.226 |
| opencv-python | 5.1.0.95 |
| streamlit | 1.68.0 |
| numpy | 2.4.6 |
| pillow | 13.0.0 |
| matplotlib | 3.11.2 |
| huggingface_hub | 2.5.0 |

L'entraînement a été exécuté sur Apple M4 Pro, avec le device MPS de PyTorch. L'évaluation et la démonstration tournent sur CPU. Les scripts retrouvent la racine du projet à partir de leur propre fichier. Ils ne dépendent pas du nom de l'utilisateur de la machine.

## 5. Présentation du dataset et de sa licence

Le dataset d'abord envisagé, Hard Hat Workers (Northeastern University, domaine public), contient `head`, `helmet` et `person`. Il n'a pas de classe gilet. Il a été écarté.

Le dataset retenu est Construction Safety, du benchmark Roboflow 100, identifiant `construction-safety-gsnvb`.

- Origine : <https://universe.roboflow.com/roboflow-100/construction-safety-gsnvb/dataset/1>
- Projet amont cité par l'export : <https://universe.roboflow.com/computer-vision/worker-safety>
- Miroir utilisé, sans authentification : <https://huggingface.co/datasets/LibreYOLO/construction-safety-gsnvb>
- Licence : CC BY 4.0
- Export du 27 janvier 2023 : 1 206 images, annotations YOLOv8

Les classes source sont `helmet`, `no-helmet`, `no-vest`, `person` et `vest`. Seules les trois classes cibles sont gardées. Les 129 boîtes `no-helmet` et les 892 boîtes `no-vest` sont retirées des fichiers de labels. Les images restent dans leur split d'origine. Aucune image n'a été sous-échantillonnée. Après filtre, chaque image garde au moins une boîte cible.

| ID | Classe |
| --- | --- |
| 0 | person |
| 1 | helmet |
| 2 | vest |

| Split | Images | person | helmet | vest |
| --- | ---: | ---: | ---: | ---: |
| train | 997 | 2 362 | 2 116 | 1 073 |
| val | 119 | 241 | 232 | 141 |
| test | 90 | 214 | 195 | 129 |
| total | 1 206 | 2 817 | 2 543 | 1 343 |

Les contrôles de préparation indiquent 1 206 empreintes SHA-256 distinctes, aucun doublon entre splits, aucune boîte rejetée, aucune boîte rognée et aucun label manquant. Toutes les images font 640 × 640. La classe `vest` est la moins nombreuse.

Pour reconstruire le dataset sur une autre machine, suivre `RECUPERATION_DATASET.md`.

## 6. Prétraitement

L'éditeur du dataset a déjà appliqué une orientation automatique et un redimensionnement **étiré** à 640 × 640. Le rapport d'aspect des photos d'origine n'est plus récupérable. Le projet ne réécrit pas ces pixels.

Le passage à 416 × 416 est fait au moment de l'entraînement et de l'inférence par `ultralytics.data.augment.LetterBox`, avec `auto=False` et sans étirement supplémentaire. Comme les images sont déjà carrées, ce letterbox est une mise à l'échelle uniforme, sans bande de padding. Les coordonnées normalisées restent valides. Le contrôle sur les 1 206 images donne une erreur maximale de 3,05 × 10⁻⁵ pixel.

La figure `outputs/report_assets/avant_apres_416.png` montre la même image annotée avant et après cette mise à l'échelle. Le contenu ne change pas. Seule la résolution change, de 640 × 640 à 416 × 416.

## 7. Extraction des caractéristiques

Les poids de départ sont le YOLOv8n officiel, 3 157 200 paramètres, téléchargé depuis `https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.pt`.

Aucun extracteur séparé n'est entraîné. Des hooks lisent quatre couches du réseau pré-entraîné, sur l'image de validation `ppe_0006`, après letterbox 416 × 416, sur CPU.

| Couche | Module | Tenseur NCHW |
| --- | --- | --- |
| 1 | Conv | 1 × 32 × 104 × 104 |
| 4 | C2f | 1 × 64 × 52 × 52 |
| 6 | C2f | 1 × 128 × 26 × 26 |
| 9 | SPPF | 1 × 256 × 13 × 13 |

Les premières cartes gardent des contours de l'image. La carte SPPF, en 13 × 13, est une représentation plus grossière. La figure est `outputs/report_assets/feature_maps.png`.

## 8. Architecture YOLOv8n

YOLOv8n est un détecteur à une passe. Le réseau chargé a 23 modules :

- **Backbone**, couches 0 à 9. Des convolutions et des blocs C2f réduisent la résolution. Le SPPF de la couche 9 agrège plusieurs tailles de contexte. Les cartes utiles pour la détection sont P3, P4 et P5, aux strides 8, 16 et 32.
- **Neck**, couches 10 à 21. Il remonte l'information fine par suréchantillonnage et la redescend par des concaténations avec le backbone, dans le schéma FPN/PAN. Chaque fusion est suivie d'un bloc C2f.
- **Tête**, couche 22. Le module `Detect` lit trois échelles, les couches 15, 18 et 21. Il prédit, pour chaque ancre, une boîte et un score par classe.

Pour ce projet, la tête COCO de 80 classes est remplacée par 3 classes. Le réseau affiné compte 3 011 433 paramètres et 8,2 GFLOPs. Une ligne de la tête, celle de la classe `person`, est reprise des poids COCO parce que le nom de classe est commun.

## 9. Fine-tuning

Le script `src/train.py` a été exécuté une fois, sur MPS. La configuration demandée est la suivante.

| Argument | Valeur |
| --- | --- |
| modèle de départ | yolov8n.pt |
| données | data/data.yaml |
| imgsz | 416 |
| epochs | 20 |
| batch | 16 |
| device | mps |
| patience | 5 |
| workers | 0 |
| seed | 42 |
| project / name | outputs/training / ppe_yolov8n |

Ultralytics a choisi l'optimiseur AdamW, avec un learning rate initial de 0,001429, et a activé l'AMP. Un essai de passage arrière sur MPS, avec un batch de 16, a réussi avant l'entraînement complet. Le batch n'a pas été abaissé. Les 20 epochs ont toutes été faites : la patience de 5 n'a pas arrêté la boucle. L'appel `model.train` a duré 275 secondes. Le fichier `results.csv` cumule 266 secondes à l'epoch 20.

PyTorch a signalé que `scatter_reduce` et `index_put` n'ont pas d'implémentation MPS déterministe. L'entraînement s'est terminé malgré cet avertissement.

Ultralytics choisit le meilleur epoch avec le mAP@50-95 de validation. C'est l'epoch 18. Ces chiffres sont ceux du split **val**, 119 images. Ils ne sont pas les résultats de test.

| Validation, epoch 18 | Valeur |
| --- | ---: |
| Precision | 0,925 |
| Recall | 0,859 |
| mAP@50 | 0,932 |
| mAP@50-95 | 0,568 |

À l'epoch 1, la validation était à 0,773 de précision, 0,777 de rappel, 0,790 de mAP@50 et 0,443 de mAP@50-95. À l'epoch 20, le mAP@50-95 de validation est 0,564, un peu sous le meilleur epoch. Les pertes d'entraînement baissent encore à la dernière epoch (box 1,129, classe 0,626, DFL 1,155). Vingt epochs ne montrent donc pas un plateau pleinement stabilisé.

Les poids retenus sont `models/best.pt`. Les courbes sont dans `outputs/report_assets/courbes_entrainement.png`.

## 10. Évaluation et résultats réels

L'évaluation charge `models/best.pt` et mesure le split **test** : 90 images, 538 objets, CPU, `imgsz=416`. Ce split n'a pas servi à choisir les hyperparamètres.

| | Precision | Recall | mAP@50 | mAP@50-95 |
| --- | ---: | ---: | ---: | ---: |
| toutes classes | 0,842 | 0,867 | 0,868 | 0,501 |
| person (214 objets) | 0,812 | 0,911 | 0,863 | 0,547 |
| helmet (195 objets) | 0,873 | 0,916 | 0,907 | 0,496 |
| vest (129 objets) | 0,840 | 0,775 | 0,833 | 0,460 |

Les valeurs exactes sont dans `outputs/evaluation/metrics.json`. Le mAP@50-95 de test, 0,501, est inférieur à celui de validation, 0,568. La classe `vest` a le rappel le plus bas.

La matrice de confusion du test est `outputs/report_assets/matrice_confusion_test.png`. Les trois classes se retrouvent surtout sur la diagonale, avec peu d'échanges entre `person`, `helmet` et `vest`. La colonne du fond est importante : elle regroupe les détections non appariées à un objet annoté. La courbe précision-rappel, `outputs/report_assets/courbe_precision_rappel_test.png`, reprend les mAP@50 du tableau. Le graphique en barres `outputs/report_assets/performances_par_classe.png` reprend les quatre scores par classe.

Pendant la validation groupée, Ultralytics mesure 0,1 ms de prétraitement, 9,1 ms d'inférence et 0,1 ms de post-traitement par image. Un second chronomètre, image par image après un appel d'échauffement, donne 1,98 s pour les 90 images : moyenne 22,0 ms, médiane 21,7 ms, minimum 21,0 ms, maximum 27,4 ms.

Ces métriques mesurent la détection des trois classes. Elles ne mesurent pas la vérification de conformité.

## 11. Vérification de la conformité

`src/compliance.py` reçoit les boîtes de `src/inference.py`. Il n'ajoute pas de modèle.

La zone de tête est les 30 % supérieurs de la boîte personne. Un casque n'est porté que si son centre tombe dans cette zone. Un casque plus bas, par exemple tenu à la main, n'est pas retenu. La zone de torse va de 30 % à 75 % de la hauteur, avec une marge horizontale de 10 %. Un gilet n'est porté que si son centre tombe dans cette bande. Chaque équipement est attribué à au plus une personne, en gardant la plus forte intersection avec la zone. Si le second score vaut au moins 75 % du premier, l'association est ambiguë et l'équipement n'est pas attribué.

Une zone est jugée assez visible si la personne occupe au moins 12 % de la hauteur de l'image et si le côté utile n'est pas coupé par le bord : le haut pour la tête, le bas pour le torse, et les côtés pour les deux.

| Statut | Condition |
| --- | --- |
| CONFORME | Un casque et un gilet sont associés. |
| NON CONFORME — SUSPECTÉ | Au moins un équipement manque alors que sa zone paraît assez visible. |
| INDÉTERMINÉ | Personne trop petite, coupée par le bord, ou association ambiguë, sans manquement sur une zone clairement visible. |

Neuf tests unitaires, dans `tests/test_compliance.py`, vérifient ces règles sur des boîtes synthétiques : personne conforme, casque tenu bas, équipement non partagé, absence de personne, absence de casque, absence de gilet, personne coupée par le bord, et association ambiguë. Les neuf tests passent. Ils ne mesurent pas le détecteur.

Sur les 90 images de test, au seuil 0,25, le programme a produit 229 décisions de personne : 95 CONFORME, 89 NON CONFORME — SUSPECTÉ et 45 INDÉTERMINÉ. Deux images n'ont aucune personne détectée. Aucune décision réelle n'a eu le motif « association ambiguë ». Ce décompte est une répartition des sorties, pas un taux de bonnes décisions.

Douze images ont été relues visuellement. Le détail est dans `outputs/report_assets/REVUE_CONFORMITE.md`. Les trois statuts existent bien sur des photos :

- `conformite_conforme.jpg` (`ppe_0000`) : casque et gilet portés, statut CONFORME cohérent avec la photo.
- `conformite_suspectee.jpg` (`ppe_0104`) : le gilet orange est porté, mais il n'est pas détecté. Le statut SUSPECTÉ est donc une erreur de conclusion.
- `conformite_indetermine.jpg` (`ppe_0013`) : gros plan coupé. Le casque est associé. Le vêtement haute visibilité est détecté sans entrer dans la zone de torse. Le statut INDÉTERMINÉ suit la règle, et l'association du gilet échoue.

Autres erreurs vues sur ces douze images :

- une casquette rouge associée comme casque (`ppe_0008`) ;
- une personne visiblement équipée laissée indéterminée (`ppe_0004`) ;
- un faux CONFORME dans une scène de classe, hors chantier (`ppe_0133`) ;
- des personnes non détectées, dont l'équipement détecté est alors étiqueté « non porté » (`ppe_0421`, `ppe_0901`) ;
- un groupe équipé dont plusieurs personnes sont suspectées ou indéterminées (`ppe_0720`).

Le cas le plus fréquent parmi les sorties suspectées est un casque associé et un gilet non détecté. Il rejoint le rappel plus faible de `vest`, sans que l'on puisse le convertir en précision de conformité.

## 12. Interface graphique

`src/app.py` est une application Streamlit. Elle charge `models/best.pt` une fois, accepte une image JPG, JPEG ou PNG, ou une image du split test, et expose le seuil de confiance. La valeur initiale est 0,25. L'inférence reste sur CPU à 416 pixels.

L'écran affiche l'image annotée, le temps de l'appel `predict`, le nombre de personnes par statut, et le détail casque / gilet. Le texte rappelle que l'absence de détection ne prouve pas l'absence de l'équipement.

Lancement, depuis la racine du projet :

```bash
source .venv/bin/activate
streamlit run src/app.py
```

Sur l'image de test `ppe_0004`, l'interface a affiché 3 personnes, 2 conformes et 1 indéterminée, soit la même décision que le script. Le premier appel, chargement compris, a pris 730 ms.

Le notebook `notebooks/PPE_Detection.ipynb` relit les fichiers déjà produits. Il ne télécharge pas le dataset et n'appelle pas `src/train.py`. Il a été exécuté dans cet état : les cellules retrouvent les figures, les métriques et les exemples de conformité.

## 13. Limites et perspectives

- Les photos ont été étirées à 640 × 640 avant le projet. Le letterbox 416 ne retrouve pas le cadrage d'origine.
- Les classes négatives ont été retirées. Le réseau ne peut pas apprendre explicitement l'absence d'équipement.
- Vingt epochs laissent les pertes encore en baisse. Un entraînement plus long, ou un arrêt sur un vrai plateau, n'a pas été fait.
- Le mAP de test est inférieur au mAP de validation. L'écart n'a pas été analysé image par image.
- Deux opérations MPS ne sont pas déterministes. Rejouer l'entraînement peut donc produire des poids légèrement différents.
- La conformité est une règle fixe. Elle échoue quand la boîte personne est trop grande, trop coupée, ou quand deux personnes se recouvrent.
- Un vêtement haute visibilité détecté hors de la bande de torse n'est pas compté. Un couvre-chef qui n'est pas un casque peut l'être.
- Le statut suspecté dépend du détecteur. Rater un gilet porté produit une fausse suspicion, comme sur `ppe_0104`.
- Aucune métrique de conformité n'a été calculée. Construire cette métrique demanderait une annotation du port réel, distincte des boîtes YOLO.
- L'association ambiguë est testée sur des boîtes synthétiques. Elle n'est pas apparue sur les 90 images de test au seuil 0,25.

Une suite possible serait d'annoter le port réel sur le test, de mesurer séparément la conformité, puis d'assouplir la zone de torse ou d'utiliser le recouvrement plutôt que le seul centre. Cela resterait une règle lisible, sans second réseau.

## 14. Conclusion

Le projet détecte les personnes, les casques et les gilets avec un YOLOv8n affiné, puis propose un statut par personne à partir de la géométrie des boîtes. Sur le test, le mAP@50-95 de détection est 0,501. Le casque est la classe la mieux détectée au sens du mAP@50 (0,907). Le gilet a le rappel le plus bas (0,775).

La vérification de conformité est volontairement séparée de ces scores. Elle sait dire CONFORME quand le casque et le gilet tombent dans les zones prévues, SUSPECTÉ quand une zone visible reste vide, et INDÉTERMINÉ quand la personne est mal visible. La relecture de douze images montre que ces statuts sont utiles comme alerte, et qu'ils se trompent quand la détection ou la zone géométrique se trompe. Ils ne constituent pas une preuve de port, ni une preuve d'absence.

## 15. Références bibliographiques

1. Glenn Jocher, Ayush Chaurasia et Jing Qiu, *Ultralytics YOLO*, version 8, 2023. <https://github.com/ultralytics/ultralytics>
2. Documentation Ultralytics, *YOLOv8*. <https://docs.ultralytics.com/models/yolov8/>
3. Floriana Ciaglia, Francesco Saverio Zuppichini, Paul Guerrie, Mark McQuade et Jacob Solawetz, *Roboflow 100: A Rich, Multi-Domain Object Detection Benchmark*, arXiv:2211.13523, 2022. <https://arxiv.org/abs/2211.13523>
4. Roboflow 100, dataset Construction Safety, `construction-safety-gsnvb`, export du 27 janvier 2023, licence CC BY 4.0. <https://universe.roboflow.com/roboflow-100/construction-safety-gsnvb/dataset/1>
5. Miroir Hugging Face utilisé pour le téléchargement : `LibreYOLO/construction-safety-gsnvb`. <https://huggingface.co/datasets/LibreYOLO/construction-safety-gsnvb>
6. Poids YOLOv8n officiels utilisés comme initialisation : <https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.pt>
7. Creative Commons, *Attribution 4.0 International (CC BY 4.0)*. <https://creativecommons.org/licenses/by/4.0/>
