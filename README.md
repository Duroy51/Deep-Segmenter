# Segmentation Sémantique Avancée avec U-Net

Ce projet met en œuvre l'architecture U-Net pour la segmentation sémantique, une tâche courante en imagerie médicale. Il explore également des concepts avancés tels que les métriques d'évaluation personnalisées, les bonnes pratiques MLOps avec MLflow, et les convolutions 3D pour les données volumétriques.

## Concepts Clés Abordés

-   **Architecture U-Net** : Implémentation de la structure encodeur-décodeur avec des *skip connections* pour une segmentation précise.
-   **Métriques de Segmentation Personnalisées** : Coefficient de Dice et Intersection sur Union (IoU) pour évaluer la performance de la segmentation.
-   **MLOps avec MLflow** : Suivi des paramètres et des métriques du modèle pour la reproductibilité des expériences.
-   **Convolutions 3D** : Un bloc conceptuel pour le traitement de données volumétriques comme les IRM ou les scanners CT.

## Structure du Projet

-   **`unet_segmentation.py`** : Le script principal contenant le modèle U-Net, les métriques personnalisées, le bloc Conv3D et l'intégration MLflow.
-   **`rapport.pdf`** : Le rapport théorique répondant aux questions relatives aux concepts implémentés.

## Prérequis

-   Python 3.8+
-   TensorFlow 2.x
-   NumPy
-   MLflow

## Installation

1.  Clonez le dépôt :
    ```bash
    git clone <url-du-depot>
    cd <nom-du-depot>
    ```

2.  Créez et activez un environnement virtuel :
    ```bash
    python -m venv .venv
    source .venv/bin/activate  # Sur Windows : .venv\Scripts\activate
    ```

3.  Installez les dépendances requises :
    ```bash
    pip install tensorflow numpy mlflow
    ```

## Exécution

1.  Exécutez le script principal. Cela construira le modèle U-Net, lancera une boucle d'entraînement simulée et enregistrera une expérience de test dans MLflow.
    ```bash
    python unet_segmentation.py
    ```

2.  Pour visualiser les résultats du suivi d'expériences, lancez l'interface utilisateur de MLflow depuis votre terminal :
    ```bash
    mlflow ui
    ```
    Puis naviguez vers `http://127.0.0.1:5000` dans votre navigateur web.