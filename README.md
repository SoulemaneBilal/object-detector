# Computer Vision Playground

Application web interactive construite avec **Streamlit**, **YOLOv11** et **MediaPipe Tasks** pour explorer la vision par ordinateur en temps réel depuis une webcam, optimisée pour une exécution sur **CPU**.

## Modes disponibles

Sélectionne ton activité directement depuis le menu dans la barre latérale :

1. **Object Detection (YOLO)** : détecte les objets devant la caméra en temps réel avec `yolo11n.pt`, avec réglage du seuil de confiance et de la taille d'inférence (`imgsz`).
2. **Finger Counting (MediaPipe)** : détecte jusqu'à 2 mains simultanément (`HandLandmarker`), compte les doigts levés en mode miroir et permet une **capture photo par geste** (maintenir 5 doigts levés pendant 1 seconde).
3. **Air Draw (Index Finger)** : dessine dans l'air avec le bout de ton index, avec choix de la couleur, de l'épaisseur du trait et bouton pour effacer le canevas.
4. **Math Game (Fingers)** : mini-jeu de calcul mental affiché en grand à droite de la caméra. Réponds en levant le bon nombre de doigts (0 à 10) pendant ~0,8 seconde pour marquer des points :
   - **Easy** : additions simples (`+`).
   - **Medium** : additions (`+`) et soustractions (`-`) sans résultat négatif.
   - **Hard** : additions (`+`), soustractions (`-`) et petites multiplications (`×`) dont le résultat ne dépasse pas 10.

## Fonctionnalités communes

- **Curseur de taille d'affichage** : ajuste la largeur de la webcam en direct (`320 px` à `1000 px`).
- **Métriques en temps réel** dans la barre latérale (FPS, score, doigts levés, objets détectés).
- **Flux webcam optimisé Linux/Fedora** : configuration V4L2 stable en format `YUYV` (`320x240` à `15 fps`).

## Structure du projet

```text
object-detector/
├── captures/                  # Captures générées par le geste 5 doigts (ignoré par Git)
├── hand_landmarker.task       # Modèle MediaPipe Tasks (à télécharger localement)
├── yolo11n.pt                 # Modèle YOLOv11 (téléchargé automatiquement au 1er lancement)
├── .python-version            # Version Python fixée pour uv
├── pyproject.toml
├── uv.lock
└── src/
    └── object_detector/
        ├── __init__.py
        ├── config.py          # Constantes et réglages (webcam, seuils, chemins)
        ├── camera.py          # Ouverture V4L2 de la webcam et sauvegarde des captures
        ├── detectors.py       # Logique IA : YOLO et MediaPipe (doigts + bout de l'index)
        ├── modes/
        │   ├── __init__.py
        │   ├── air_draw.py    # Mode dessin dans l'air
        │   └── math_game.py   # Mode jeu de calcul mental (3 niveaux)
        └── app.py             # Menu principal Streamlit et boucle temps réel
```

## Prérequis

- Python **3.13+**
- [`uv`](https://docs.astral.sh/uv/) installé
- Une webcam fonctionnelle (sous Linux/Fedora, V4L2 est utilisé)

## Installation

1. **Cloner le dépôt** :
   ```bash
   git clone [https://github.com/soulemanebilal/object-detector.git](https://github.com/soulemanebilal/object-detector.git)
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
PYTHONPATH=src uv run streamlit run src/object_detector/app.py
```

Puis dans l'interface :
1. Choisis un mode dans la barre latérale.
2. Coche **Start Webcam**.
3. Ajuste la largeur de la vidéo ou les paramètres du mode en direct.
