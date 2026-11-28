# 🧠 Machine à Shorts — Cerveau Curieux

Tu donnes **les images** → la machine fait **voix, calage, montage, sous-titres, badge** → tu récupères le **MP4 9:16**.

## Pour chaque Short

1. Claude crée le dossier `shorts/AAAA-MM-JJ-sujet/` avec `script.txt` et `prompts.txt`.
2. Tu colles les prompts dans Flow (Flow Runner) et tu télécharges les images.
3. Sur GitHub, ouvre ce dossier → **Add file → Upload files** → glisse toutes les images → **Commit changes**.
4. Environ 5 à 8 min plus tard : onglet **Releases** (à droite sur la page du dépôt) → télécharge le MP4.

Les noms des images n'ont pas d'importance : la machine les remet dans l'ordre (nom + analyse de l'image).
Pour forcer l'ordre : nomme-les `01.jpg`, `02.jpg`…

## Options

- **Ta propre voix** : glisse `voix.wav` (ou `.mp3`) dans le dossier, elle remplace la voix automatique.
- **Musique de fond** : mets un `.mp3` libre de droits dans `assets/musique/`.
- **Relancer un montage** : onglet **Actions → Fabriquer un Short → Run workflow** → nom du dossier.
- Réglages (taille des sous-titres, zoom, voix…) : `config.json`.

## Clé de la voix automatique

Settings → Secrets and variables → Actions → New repository secret → nom `GEMINI_API_KEY`.
