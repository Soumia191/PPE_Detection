# Detection of Personal Protective Equipment (PPE)

Projet académique de Computer Vision. L'objectif est de détecter les personnes, les casques et les gilets de sécurité dans des images, puis de vérifier la conformité des équipements de chaque personne.

## Phases

1. **Prétraitement** — redimensionnement des images à 416 × 416 pixels.
2. **Feature Extraction** — extraction des caractéristiques convolutionnelles avec YOLOv8-nano pré-entraîné.
3. **Learning** — fine-tuning sur les trois classes `person`, `helmet`, `vest`.
4. **Recognition** — inférence sur CPU, affichage des bounding boxes et vérification de la conformité.

## Environnement

- macOS Apple Silicon (M4)
- Python 3.11
- Ultralytics YOLOv8n, OpenCV, PyTorch, Streamlit
- Entraînement prévu sur MPS ou Google Colab
- Inférence finale sur CPU

Sur cette machine, `python3` peut pointer vers une version plus récente. L'environnement virtuel doit être créé avec Python 3.11.

## Installation

Python 3.11 est requis. Les versions sont figées dans `requirements.txt`. L'inférence de la démonstration tourne sur CPU, sous macOS comme sous Windows. L'entraînement MPS décrit plus bas est propre à Apple Silicon et n'est pas nécessaire pour lancer l'interface.

### macOS

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run src/app.py
```

### Windows

Dans PowerShell, depuis la racine du projet :

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run src/app.py
```

Si `py -3.11` n'est pas reconnu, installer Python 3.11 depuis [python.org](https://www.python.org/downloads/) en cochant « Add python.exe to PATH ». `pip` installe la variante de `torch==2.15.0` correspondant au système.

### Sans le dataset complet

`models/best.pt` suffit pour la démonstration. L'interface accepte une image JPG, JPEG ou PNG déposée par l'utilisateur. La liste d'images du split test reste vide tant que `data/images/test` n'existe pas. Pour reconstruire le dataset, suivre `RECUPERATION_DATASET.md`.

### Licence des poids

`models/best.pt` est un affinage de YOLOv8n. Le fichier de poids déclare la licence AGPL-3.0, <https://ultralytics.com/license>. Cette licence permet de le redistribuer si l'avis est conservé et si le code correspondant accompagne le fichier. L'entraînement et l'inférence sont dans `src/`. Le dataset Construction Safety, sous CC BY 4.0, n'est pas versionné.

## Dataset

Le dataset suggéré, [Hard Hat Workers](https://universe.roboflow.com/joseph-nelson/hard-hat-workers) (Northeastern University, domaine public), contient les classes `head`, `helmet` et `person`. Il n'a pas de classe gilet. Il n'est donc pas utilisé.

Le dataset retenu est **Construction Safety** (`construction-safety-gsnvb`), version du benchmark Roboflow 100.

- Page d'origine : <https://universe.roboflow.com/roboflow-100/construction-safety-gsnvb/dataset/1>
- Projet amont cité par l'export : <https://universe.roboflow.com/computer-vision/worker-safety>
- Miroir public utilisé, sans authentification : <https://huggingface.co/datasets/LibreYOLO/construction-safety-gsnvb>
- Licence : CC BY 4.0
- Export Roboflow du 27 janvier 2023, 1 206 images, annotations YOLOv8
- Prétraitement déjà appliqué par l'éditeur : orientation automatique et redimensionnement **étiré** à 640 × 640. Le rapport d'aspect des photos d'origine n'est plus récupérable.
- Citation : Floriana Ciaglia, Francesco Saverio Zuppichini, Paul Guerrie, Mark McQuade et Jacob Solawetz, *Roboflow 100: A Rich, Multi-Domain Object Detection Benchmark*, arXiv:2211.13523, 2022.

Classes source : `helmet`, `no-helmet`, `no-vest`, `person`, `vest`. Seules `person`, `helmet` et `vest` sont conservées. Les boîtes `no-helmet` (129) et `no-vest` (892) sont retirées des fichiers de labels. Les images restent dans leur split d'origine.

Identifiants retenus :

| ID | Classe |
| --- | --- |
| 0 | person |
| 1 | helmet |
| 2 | vest |

Effectifs après filtrage, splits d'origine conservés :

| Split | Images | person | helmet | vest |
| --- | ---: | ---: | ---: | ---: |
| train | 997 | 2 362 | 2 116 | 1 073 |
| val | 119 | 241 | 232 | 141 |
| test | 90 | 214 | 195 | 129 |
| total | 1 206 | 2 817 | 2 543 | 1 343 |

La préparation est rejouable avec :

```bash
source .venv/bin/activate
python src/prepare_dataset.py
```

Les images restent en 640 × 640. Le passage à 416 × 416 est fait par `ultralytics.data.augment.LetterBox` au moment de l'entraînement et de l'inférence (`imgsz=416`, `auto=False`, sans étirement). Comme les images sont déjà carrées, ce letterbox est une mise à l'échelle uniforme, sans bande de padding, et les coordonnées normalisées restent valides.

## Feature extraction

Les poids officiels `yolov8n.pt` viennent de `https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.pt`. Le réseau pré-entraîné compte 3 157 200 paramètres.

YOLOv8n est composé de trois parties :

- **Backbone** (couches 0 à 9) : convolutions et blocs C2f, puis SPPF. Il produit les cartes P2, P3, P4 et P5.
- **Neck** (couches 10 à 21) : fusion FPN/PAN par suréchantillonnage, concaténation avec le backbone et blocs C2f.
- **Detection head** (couche 22) : tête `Detect` sur trois échelles, P3/8, P4/16 et P5/32.

Les cartes sont lues par des hooks sur ce même réseau, sur une image de validation passée en letterbox 416 × 416. Aucun extracteur séparé n'est entraîné.

| Couche | Module | Tenseur NCHW |
| --- | --- | --- |
| 1 | Conv | 1 × 32 × 104 × 104 |
| 4 | C2f | 1 × 64 × 52 × 52 |
| 6 | C2f | 1 × 128 × 26 × 26 |
| 9 | SPPF | 1 × 256 × 13 × 13 |

Figure : `outputs/feature_extraction/feature_maps.png`.

```bash
python src/extract_features.py
```

## Fine-tuning

Configuration réellement exécutée sur MPS (Apple M4 Pro) :

| Argument | Valeur |
| --- | --- |
| model | yolov8n.pt |
| data | data/data.yaml |
| imgsz | 416 |
| epochs | 20 |
| batch | 16 |
| device | mps |
| patience | 5 |
| workers | 0 |
| seed | 42 |
| plots | True |
| project | outputs/training |
| name | ppe_yolov8n |

Ultralytics a en plus choisi AdamW avec un learning rate initial de 0.001429 et activé l'AMP. La tête COCO à 80 classes a été remplacée par 3 classes : 3 011 433 paramètres, 8,2 GFLOPs. Une ligne de la tête, correspondant à `person`, a été reprise des poids COCO.

Le test MPS avec un batch de 16 a réussi. Le batch n'a pas été réduit. Les 20 epochs ont toutes été exécutées : la patience de 5 n'a pas arrêté l'entraînement. L'appel `model.train` a duré 275 secondes. Ultralytics enregistre 266 secondes dans `results.csv`.

Le meilleur epoch est l'epoch **18**, celui du mAP@50-95 de validation le plus élevé. Les poids sont dans `models/best.pt`. Ces chiffres sont ceux du split **val**, pas du test.

| Epoch 18, validation | Valeur |
| --- | ---: |
| Precision | 0.925 |
| Recall | 0.859 |
| mAP@50 | 0.932 |
| mAP@50-95 | 0.568 |

```bash
python src/train.py
```

## Évaluation sur le test

Le split test (90 images, 538 objets) n'a pas servi à régler les hyperparamètres. L'évaluation a été faite sur CPU avec `imgsz=416`.

| Métrique | Valeur |
| --- | ---: |
| Precision | 0.842 |
| Recall | 0.867 |
| mAP@50 | 0.868 |
| mAP@50-95 | 0.501 |

| Classe | Images | Objets | Precision | Recall | mAP@50 | mAP@50-95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| person | 88 | 214 | 0.812 | 0.911 | 0.863 | 0.547 |
| helmet | 82 | 195 | 0.873 | 0.916 | 0.907 | 0.496 |
| vest | 57 | 129 | 0.840 | 0.775 | 0.833 | 0.460 |

Pendant la validation groupée par batch de 16, Ultralytics mesure 0,1 ms de prétraitement, 9,1 ms d'inférence et 0,1 ms de post-traitement par image. Le chronométrage image par image, après un appel d'échauffement, donne 1,98 s pour les 90 images, soit 22,0 ms en moyenne (médiane 21,7 ms, minimum 21,0 ms, maximum 27,4 ms).

Les courbes de loss et de métriques sont dans `outputs/training/ppe_yolov8n/results.png`. La matrice de confusion du test et les prédictions sont dans `outputs/evaluation/`.

```bash
python src/evaluate.py
```

## Reconnaissance et conformité

`src/inference.py` charge `models/best.pt` et fait l'inférence sur CPU, avec `imgsz=416` et un seuil de confiance de 0,25. Le temps mesuré est celui de l'appel `predict`.

`src/compliance.py` associe les détections sans second modèle. Le centre du casque doit tomber dans les 30 % supérieurs de la personne : un casque tenu plus bas n'est pas compté comme porté. Le centre du gilet doit tomber entre 30 % et 75 % de la hauteur, dans une bande rétrécie de 10 % sur les côtés. Chaque équipement n'est attribué qu'à une personne ; deux scores proches rendent l'association ambiguë.

Les statuts sont `CONFORME`, `NON CONFORME — SUSPECTÉ` et `INDÉTERMINÉ`. L'absence de détection ne prouve pas l'absence de l'équipement : un manquement n'est suspecté que si la zone correspondante paraît assez grande et non coupée par le bord.

```bash
streamlit run src/app.py
```

## Limites

- Les photos ont été étirées à 640 × 640 par l'éditeur du dataset. Le letterbox 416 conserve ce cadre carré, pas le cadrage d'origine.
- Les classes `no-helmet` et `no-vest` ont été retirées. Le modèle ne prédit pas directement l'absence d'équipement.
- `vest` a le rappel le plus bas des trois classes.
- Vingt epochs suffisent pour une démonstration. Le mAP de validation montait encore à la fin.
- PyTorch signale que deux opérations MPS (`scatter_reduce`, `index_put`) n'ont pas d'implémentation déterministe. L'entraînement s'est tout de même terminé.
- Le mAP@50-95 de test (0,501) est inférieur à celui de validation (0,568).
- La conformité est une association géométrique. Elle ne prouve ni le port ni l'absence d'un équipement.

Le rapport académique est `RAPPORT_PROJET.md`. La revue visuelle de douze images est `outputs/report_assets/REVUE_CONFORMITE.md`. Elle ne convertit pas les statuts en score de conformité. Pour retrouver ou régénérer le dataset sur une autre machine, suivre `RECUPERATION_DATASET.md`.

## Arborescence

```
PPE_Detection/
├── data/data.yaml
├── data/images/{train,val,test}
├── data/labels/{train,val,test}
├── notebooks/PPE_Detection.ipynb
├── tests/test_compliance.py
├── RAPPORT_PROJET.md
├── RECUPERATION_DATASET.md
├── src/prepare_dataset.py
├── src/extract_features.py
├── src/train.py
├── src/evaluate.py
├── src/inference.py
├── src/compliance.py
├── src/app.py
├── models/best.pt
├── outputs/feature_extraction/
├── outputs/training/ppe_yolov8n/
├── outputs/evaluation/
├── outputs/report_assets/
└── yolov8n.pt
```

## Statut

Feature extraction, fine-tuning et évaluation sur le test sont terminés. Les métriques ci-dessus viennent des fichiers produits par ces exécutions. La reconnaissance, la conformité et la démonstration Streamlit s'appuient sur `models/best.pt` sans relancer l'entraînement.
