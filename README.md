# Live Object & Finger Detector

Application web interactive construite avec **Streamlit**, **YOLOv11** et **MediaPipe Tasks** pour détecter des objets et compter les doigts levés en temps réel depuis une webcam, optimisée pour une exécution sur **CPU**.

## Fonctionnalités

- **Détection d'objets en direct (YOLOv11)** : identifie les objets devant la caméra avec `yolo11n.pt` et affiche leurs noms en anglais.
- **Comptage des doigts (MediaPipe Tasks)** : détecte jusqu'à 2 mains simultanément (`HandLandmarker`) et compte les doigts levés en mode miroir.
- **Capture par geste** : maintiens **5 doigts levés pendant 1 seconde** pour enregistrer automatiquement une capture annotée dans le dossier `captures/`.
- **Interface Streamlit ajustable** :
  - Curseur pour régler la largeur d'affichage de la webcam en direct (`320 px` à `1000 px`).
  - Réglage du seuil de confiance YOLO et de la taille d'inférence (`imgsz`).
  - Métriques en temps réel dans la barre latérale (doigts levés, FPS, captures enregistrées, objets détectés).
- **Flux webcam optimisé Linux/Fedora** : configuration V4L2 stable en format `YUYV` (`320x240` à `15 fps`).

## Structure du projet

```text
object-detector/
├── captures/                  # Captures générées par le geste 5 doigts (ignoré par Git)
├── hand_landmarker.task       # Modèle MediaPipe Tasks (à télécharger localement)
├── yolo11n.pt                 # Modèle YOLOv11 (téléchargé automatiquement au 1er lancement)
├── pyproject.toml
├── uv.lock
└── src/
    └── object_detector/
        ├── __init__.py
        ├── config.py          # Constantes et réglages (webcam, seuils, chemins)
        ├── camera.py          # Ouverture V4L2 de la webcam et sauvegarde des captures
        ├── detectors.py       # Détection d'objets YOLO et comptage des doigts MediaPipe
        └── app.py             # Interface Streamlit et boucle temps réel
```

## Prérequis

- Python **3.13+**
- [`uv`](https://docs.astral.sh/uv/) installé
- Une webcam fonctionnelle (sous Linux/Fedora, V4L2 est utilisé)

## Installation

1. **Cloner le dépôt** :
   ```bash
   git clone [https://github.com/](https://github.com/)<ton-utilisateur>/object-detector.git
   cd object-detector
   ```

2. **Installer les dépendances avec `uv`** :
   ```bash
   uv sync
   ```

3. **Télécharger le modèle MediaPipe `hand_landmarker.task`** à la racine du projet :
   ```bash
   curl -L -o hand_landmarker.task \
     "[https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task)"
   ```
   *(Le modèle `yolo11n.pt` est téléchargé automatiquement par `ultralytics` au premier lancement.)*

## Utilisation

Lancer l'application depuis la racine du projet :

```bash
uv run streamlit run src/object_detector/app.py
```

Puis dans l'interface :
1. Coche **Start Webcam**.
2. Présente un objet devant la caméra pour voir son nom détecté.
3. Lève les doigts pour les compter, ou garde **5 doigts levés 1 seconde** pour sauvegarder une capture dans `captures/`.
4. Ajuste la taille de la vidéo, le seuil de confiance ou `imgsz` depuis la barre latérale.
