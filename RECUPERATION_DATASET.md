# Récupération du dataset

Le dataset préparé est celui de **Construction Safety**, identifiant Roboflow 100 `construction-safety-gsnvb`.

- Page d'origine : <https://universe.roboflow.com/roboflow-100/construction-safety-gsnvb/dataset/1>
- Miroir public, sans compte : <https://huggingface.co/datasets/LibreYOLO/construction-safety-gsnvb>
- Licence : CC BY 4.0
- Citation : Floriana Ciaglia, Francesco Saverio Zuppichini, Paul Guerrie, Mark McQuade et Jacob Solawetz, *Roboflow 100: A Rich, Multi-Domain Object Detection Benchmark*, arXiv:2211.13523, 2022.

L'archive du projet contient déjà `data/images` et `data/labels` (997 images d'entraînement, 119 de validation, 90 de test) ainsi que `data/data.yaml`. Ces fichiers suffisent pour l'évaluation, l'inférence et le notebook.

Le dossier brut téléchargé, `data/raw/`, n'est pas dans l'archive. Pour le reconstruire et régénérer les splits :

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/prepare_dataset.py
```

Le script télécharge le miroir Hugging Face `LibreYOLO/construction-safety-gsnvb`, retire les boîtes `no-helmet` et `no-vest`, et réécrit les identifiants `person=0`, `helmet=1`, `vest=2`. Il ne lance pas l'entraînement.

Les chemins du code partent du dossier du projet (`Path(__file__).resolve().parents[1]`). Ils ne contiennent pas de nom d'utilisateur.
