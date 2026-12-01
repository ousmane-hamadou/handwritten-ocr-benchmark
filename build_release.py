#!/usr/bin/env python3
"""Construit les archives de la release GitHub du projet.

Produit, dans dist/ :
  - assets.zip           : les assets du challenge (sample/ + starter_kit/),
                           structure identique à celle reçue du challenge ;
  - ousmane-hamadou.zip  : la soumission — exactement les cinq fichiers exigés
                           par la spécification, dans le dossier ousmane-hamadou/.

Le notebook (cellule 4) télécharge ces deux archives depuis la release v1.0
lorsqu'il s'exécute sur une session vierge : quiconque télécharge la release
peut tout reproduire sans rien configurer.

Exécution, depuis la racine du dépôt :

    python build_release.py

La CI (.github/workflows/release.yml) fait la même chose à chaque push de
tag v*, puis attache les deux archives à la release GitHub.
"""
from pathlib import Path
import zipfile

RACINE = Path(__file__).resolve().parent
DIST = RACINE / "dist"

# Les cinq fichiers exigés par la spécification, pris à la racine du dépôt.
SOUMISSION = ["predict.py", "requirements.txt", "README.md", "notebook.ipynb", "report.pdf"]

# Les assets du challenge : sample/ (uniquement pdf + docx — le notebook
# exécute lui-même prepare_sample.py) et starter_kit/ complet, non modifié.
ASSETS = [
    ("sample", ["sample.pdf", "sample_ground_truth.docx"]),
    ("starter_kit", ["README.md", "evaluate.py", "normalize.py",
                     "predict.py", "prepare_sample.py", "requirements.txt"]),
]


def ajouter(zf: zipfile.ZipFile, source: Path, nom_archive: str) -> None:
    if not source.is_file():
        raise SystemExit(f"absent : {source}")
    zf.write(source, nom_archive)


DIST.mkdir(exist_ok=True)

with zipfile.ZipFile(DIST / "assets.zip", "w", zipfile.ZIP_DEFLATED) as zf:
    for dossier, fichiers in ASSETS:
        for nom in fichiers:
            ajouter(zf, RACINE / dossier / nom, f"{dossier}/{nom}")
print(f"assets.zip           {(DIST / 'assets.zip').stat().st_size / 1e6:6.2f} Mo — 8 fichiers")

with zipfile.ZipFile(DIST / "ousmane-hamadou.zip", "w", zipfile.ZIP_DEFLATED) as zf:
    for nom in SOUMISSION:
        ajouter(zf, RACINE / nom, f"ousmane-hamadou/{nom}")
print(f"ousmane-hamadou.zip  {(DIST / 'ousmane-hamadou.zip').stat().st_size / 1e6:6.2f} Mo — 5 fichiers")
print("archives écrites dans", DIST)
