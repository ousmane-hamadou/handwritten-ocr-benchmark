# Handwritten OCR Benchmark — GLM-OCR vs TrOCR

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ousmane-hamadou/handwritten-ocr-benchmark/blob/main/notebook.ipynb)

Pipeline OCR de documents manuscrits pour le challenge OCR : transcription des
9 pages manuscrites de `sample.pdf`, évaluation de **deux modèles
open-source** (WER, CER, latence par page), analyse d'erreurs et choix final —
**soumission : GLM-OCR** (`zai-org/GLM-OCR`), comparaison : **TrOCR**
(`microsoft/trocr-base-handwritten`).

| Modèle | WER | CER | Latence médiane | Justesse / 30 | Vitesse / 10 |
| --- | --- | --- | --- | --- | --- |
| **GLM-OCR** (soumission finale) | **8,40 %** | **4,38 %** | **17,3 s/page (T4)** | 24,96 | 8,53 |
| TrOCR (comparaison) | 72,75 % | 62,18 % | 3,8 s/page (T4) | 0,00 | 0,00 |
| TrOCR + Kraken blla1 (variante) | 24,07 % | 13,63 % | 14,8 s/page (T4, GPU) | 15,56 | 9,04 |

Mesures de l'exécution du notebook sur **Google Colab, runtime GPU Tesla T4
(16 Go)** — la classe de la machine d'évaluation du challenge — métriques
calculées avec les fonctions officielles du `starter_kit`. La variante
**TrOCR + Kraken blla1** (segmenteur neuronal de lignes de kraken 7.2, appelé
via l'API moderne `kraken.tasks.SegmentationTaskModel`, `device 'auto'`)
s'exécute **entièrement sur le GPU du même T4** : elle isole l'effet de la
segmentation (WER de TrOCR de 72,75 % à 24,07 % ; lignes détectées 146 → 230).
Son **chronométrage détaillé** sépare, page par page, médiane **5,33 s de
segmentation blla1** et **9,59 s de reconnaissance TrOCR** — la boucle sur
**l'ensemble des lignes** de la page — soit **14,69 s/page** au total
(environ 36 % de segmentation, 65 % de reconnaissance) ; une
**vérification visuelle** trace enfin, sur une page tirée au hasard, les
baselines et polygones de lignes détectés par blla1, le texte des lignes
restant visible. L'**évaluateur officiel** `starter_kit/evaluate.py` est
intégré au notebook (`RUN_OFFICIAL_EVAL`, section 9) : il relance la soumission
dans un **processus séparé** — le notebook libère la mémoire du runtime avant
de l'appeler et affiche systématiquement sa sortie et, le cas échéant, la cause
exacte d'un échec ; sur cette soumission, il s'est déjà exécuté de bout en bout
avec succès (statut ok : WER 8,40 %, CER 4,38 %, 15,76 s/page médiane,
24,96/30 de justesse, 8,85/10 de vitesse). Le
détail complet (tableaux de latence page par page, analyse d'erreurs avec
exemples concrets, choix final argumenté) est dans `notebook.ipynb` et
`report.pdf`.

## Démarrage — sans aucune configuration

### 1. Google Colab (recommandé)

Cliquez sur le badge **Open in Colab** ci-dessus, choisissez un runtime GPU
(`Exécution > Modifier le type d'exécution > T4 GPU`), puis
`Exécution > Tout exécuter`. Le notebook :

1. installe lui-même toutes ses dépendances (une seule cellule `pip install`,
   liste complète visible) ;
2. **télécharge automatiquement les assets manquants depuis la release GitHub
   du projet** (`assets.zip` : `sample/` + `starter_kit/`, et
   `ousmane-hamadou.zip` pour `predict.py` — cellule 4, sans Drive ni
   manipulation de fichiers) ;
3. prépare les données avec le script fourni (`prepare_sample.py`), exécute
   les deux modèles sur les 9 pages, calcule WER/CER/latence, l'analyse
   d'erreurs et l'évaluateur officiel.

Comptez quelques minutes sur un runtime T4 (téléchargement des 2,65 Go de
poids de GLM-OCR au premier `load_model()` compris). Un jeton Hugging Face est
optionnel (secret Colab `HF_TOKEN`) — sans jeton, tout fonctionne en accès
anonyme.

### 2. PC local (cloner et exécuter) — uv par défaut, pip toujours possible

Le projet est géré avec **uv** (`pyproject.toml` + `uv.lock`). **pip reste
utilisable** pour installer les mêmes dépendances :

```bash
git clone https://github.com/ousmane-hamadou/handwritten-ocr-benchmark.git
cd handwritten-ocr-benchmark

# uv — méthode par défaut :
uv sync                                  # installe les dépendances (uv.lock)
uv run jupyter notebook notebook.ipynb   # GPU si disponible, CPU sinon

# pip — toujours possible :
pip install -r requirements.txt               # soumission seule
pip install -r requirements-experiments.txt   # + expériences du notebook (kraken inclus)
jupyter notebook notebook.ipynb
```

Le dépôt cloné contient déjà `sample/` et `starter_kit/` : le notebook ne
télécharge rien, il s'exécute tel quel (GPU recommandé : le CPU fonctionne
mais la latence n'est alors pas représentative). Sans GPU, l'index CPU de
PyTorch évite les roues CUDA volumineuses : `pip install
torch==2.14.0 torchvision==0.29.0 --index-url
https://download.pytorch.org/whl/cpu`. uv absent ? `pip install uv`
l'installe en une commande.

> **Deux piles épinglées, par conception.** `uv sync` (via `uv.lock`) et
> `requirements-experiments.txt` installent la **pile de développement** —
> torch 2.14.0, transformers 5.12.1, kraken 7.2 — avec laquelle la
> soumission (GLM-OCR) **et** la variante Kraken s'exécutent toutes deux
> localement : kraken 7.2 épingle `torch<=2.14` et `safetensors~=0.7`, deux
> contraintes qu'un même environnement pip ne peut pas satisfaire
> simultanément avec transformers 5.24+ (`safetensors>=0.8`).
> `requirements.txt` (la soumission) garde la pile validée sur T4/Colab —
> torch 2.15.0, transformers 5.24.1 — celle que la machine d'évaluation
> installe. Sur Colab, le notebook installe kraken **dans la cellule de la
> variante** puis répare `safetensors` avant l'évaluateur officiel
> (section 9) : les deux piles y cohabitent de bout en bout.

### 3. Archive de la release (sans git)

Téléchargez `assets.zip` sur la
[page des releases](https://github.com/ousmane-hamadou/handwritten-ocr-benchmark/releases),
dézippez-le à côté de `notebook.ipynb` (dossiers `sample/` et `starter_kit`),
et exécutez le notebook avec Jupyter — la cellule 4 détecte les dossiers déjà
présents et ne re-télécharge rien.

> **Identifiant GitHub** : le badge et la cellule 4 du notebook pointent sur
> `ousmane-hamadou/handwritten-ocr-benchmark`. Si votre identifiant GitHub est
> différent, ce sont les deux seules lignes à ajuster (URL du badge ici,
> `GITHUB_REPO` dans la cellule 4 du notebook).

## Contenu du dépôt

| Élément | Rôle |
| --- | --- |
| `notebook.ipynb` | Évaluation complète **avec les sorties enregistrées** de l'exécution Colab T4 : WER/CER/latence par modèle, chronométrage détaillé segmentation/reconnaissance de la variante Kraken (GPU), vérification visuelle des lignes blla1, analyse d'erreurs avec exemples, choix final |
| `predict.py` | Soumission exécutable — interface `load_model()` / `predict()` exigée par le challenge |
| `report.pdf` / `report.docx` | Rapport technique (3 pages, les six sections exigées par la spécification) |
| `requirements.txt` | Versions épinglées des dépendances Python de la soumission (pile T4/Colab) |
| `pyproject.toml` + `uv.lock` | Gestion des dépendances **uv** (méthode par défaut) : `uv sync` reproduit l'environnement complet (pile de développement) |
| `requirements-experiments.txt` | Alternative **pip** : les mêmes dépendances complètes que `uv sync` |
| `sample/` | L'échantillon du challenge (`sample.pdf` + `sample_ground_truth.docx` uniquement) — rien de pré-généré |
| `starter_kit/` | Scripts officiels du challenge (`evaluate.py`, `normalize.py`, `prepare_sample.py`), non modifiés |
| `build_release.py` | Construit les archives de la release (`dist/assets.zip` + `dist/ousmane-hamadou.zip`) |
| `.github/workflows/release.yml` | À chaque push de tag `v*` : construit les deux archives et publie la release GitHub |

La soumission au challenge est le zip **`ousmane-hamadou.zip`** (construit par
`build_release.py` et attaché à chaque release) : il contient **exactement les
cinq fichiers exigés** par la spécification dans le dossier `ousmane-hamadou/`
— `predict.py`, `requirements.txt`, `README.md`, `notebook.ipynb`,
`report.pdf`.

## Conformité à la spécification du challenge

- **Interface imposée** : `load_model()` (une seule fois, hors chronométrage)
  puis `predict(model, image)` — une page `PIL.Image` RGB 200 DPI, retourne le
  texte de la page, lignes séparées par `\n`.
- **Budget matériel** : poids ~2,65 Go (< 5 Go), fp16 sur GPU 16 Go
  (< 120 s/page : 17,3 s de médiane mesurée sur T4), aucune API payante,
  aucune connexion à l'inférence (les poids sont téléchargés dans
  `load_model()`, mécanisme explicitement autorisé).
- **Aucun texte du sample codé en dur** : le prompt `"Text Recognition:"` est
  le prompt documentaire officiel fixe de la carte du modèle.
- **Sorties enregistrées dans le notebook** (exigence « outputs must be saved
  in the notebook ») : exécution réelle Colab T4.
- **Scoring** : WER/CER calculés avec les fonctions du starter kit après
  `normalize.py` officiel ; contrôle pré-soumission
  `python starter_kit/evaluate.py --submission ousmane-hamadou/ --data sample/`
  exécuté de bout en bout dans le notebook (`RUN_OFFICIAL_EVAL`).

## Version de Python et matériel des mesures

- **Cible : Python 3.11** (machine d'évaluation du challenge). Le code
  n'utilise aucune syntaxe spécifique à une version ; il a été exécuté tel
  quel sur le runtime Colab **Python 3.13.16** qui a produit les sorties du
  notebook livré, et s'exécute à l'identique sur 3.11.
- **Matériel des mesures rapportées : Google Colab, runtime GPU Tesla T4
  (16 Go), Python 3.13.16, torch 2.14.1+cu130, transformers 5.24.1** — la
  classe de la machine d'évaluation ; le matériel exact s'affiche en section 3
  du notebook et toutes les latences rapportées (GLM-OCR, TrOCR, et la
  variante Kraken, segmentation sur GPU) viennent de cette même exécution.
- Développement préalable sur CPU (2 vCPU, 4 Go) : WER quasi identique
  (8,36 %), latences non représentatives — d'où l'exécution finale intégrale
  sur T4 ; la variante Kraken y a d'abord été chronométrée sur CPU
  (139,5 s/page) avant que son API moderne (device « auto ») ne la passe sur
  le GPU (14,69 s/page).

## Exécution locale de la soumission

Depuis la racine du dépôt cloné (GPU recommandé) — uv par défaut, pip
toujours possible :

```bash
uv sync    # ou, avec pip : pip install -r requirements.txt

# Générer les images de pages et la vérité terrain (script fourni du challenge) :
python starter_kit/prepare_sample.py --pdf sample/sample.pdf --docx sample/sample_ground_truth.docx --out sample

# Transcription d'une seule page (autotest) :
python predict.py sample/page_01.png

# Scoring officiel de bout en bout (WER, CER, latence, points) :
python starter_kit/evaluate.py --submission . --data sample/ --out results.json
```

Avec uv, préfixez ces commandes de `uv run` (ex. `uv run python predict.py
sample/page_01.png`) — `uv sync` une seule fois suffit ; avec pip,
exécutez-les telles quelles dans l'environnement où les dépendances sont
installées.

Depuis les archives de la release décompressées, la même commande de scoring
pointe sur le dossier de soumission : `--submission ousmane-hamadou/` — c'est
exactement le contrôle pré-soumission recommandé par la spécification, celui
que le notebook exécute aussi via `RUN_OFFICIAL_EVAL` (statut ok obtenu sur
cette soumission sur T4 : WER 8,40 %, CER 4,38 %, 15,76 s/page).

## Releases : construction des archives

Les archives ne sont pas versionnées dans le dépôt : **un push de tag `v*`
construit tout** — la CI (`.github/workflows/release.yml`) exécute
`build_release.py` et attache `assets.zip` et `ousmane-hamadou.zip` à la
release GitHub. En local, la même construction s'obtient par :

```bash
uv run python build_release.py   # ou : python build_release.py
# écrit dist/assets.zip et dist/ousmane-hamadou.zip
```

Le notebook (cellule 4) télécharge ces deux archives depuis la release
`v1.0` lorsqu'il tourne sur une session vierge (Colab sans fichiers) —
quiconque télécharge la release peut donc exécuter le notebook et tout
reproduire, sans configurer quoi que ce soit.

## Crédits

- Usage de GLM-OCR adapté de la carte officielle `zai-org/GLM-OCR` et de la
  documentation `transformers` (module `glm_ocr`) — prompt `"Text Recognition:"`,
  `AutoProcessor` + `GlmOcrForConditionalGeneration`.
- Usage de TrOCR adapté de la carte officielle
  `microsoft/trocr-base-handwritten` et de la documentation `transformers`
  (module `trocr`).
- Segmentation de lignes pour TrOCR : technique standard profil de projection
  + seuil d'Otsu (NumPy pur) ; et pour la variante, le segmenteur neuronal
  blla1 du paquet **Kraken 7.2** (segmenteur par défaut, `blla.mlmodel`
  embarqué), via l'API moderne `kraken.tasks.SegmentationTaskModel`
  (device « auto »).
- Scripts de scoring, normalisation et préparation des données : fichiers du
  `starter_kit/` du challenge, non modifiés.
