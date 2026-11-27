# RAZANADRAKOTO VATOSOA SEDERA 7028
## Compresseur multimodal (TEXTE / IMAGE / AUDIO / VIDÉO)

Un seul programme teste plusieurs codecs pour chaque type de fichier, recherche
automatiquement les meilleurs paramètres, vérifie les contraintes de qualité et
exporte le résultat dans un conteneur `.bin` auto-descriptif.

**Objectifs** : taille finale ≤ **30 %** de l'original, **PSNR ≥ 35 dB**,
**SSIM ≥ 0,95**. Le texte reste **sans perte** (vérification SHA-256).

---

## 1. Installation

### Python

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Les dépendances obligatoires sont : `numpy`, `scipy`, `scikit-image`,
`opencv-python`, `Pillow`, `brotli` et **FFmpeg**. Les autres lignes de
`requirements.txt` sont optionnelles : le programme les détecte et utilise
automatiquement un repli (CLI `7z`, `ffmpeg`/`libjxl`, OpenCV/AVIF…).

### FFmpeg (obligatoire)

```bash
# Debian / Ubuntu
sudo apt update && sudo apt install ffmpeg p7zip-full

# Fedora
sudo dnf install ffmpeg ffmpeg-free p7zip

# Arch
sudo pacman -S ffmpeg p7zip

# macOS
brew install ffmpeg p7zip

# Windows : https://www.gyan.dev/ffmpeg/builds/ puis ajouter ffmpeg/bin au PATH
```

Vérifier :

```bash
ffmpeg -version
ffprobe -version
7z i | head
```

L'application affiche un avertissement clair au démarrage si `ffmpeg` ou
`ffprobe` est absent. Les encodeurs utilisés (`libx265`, `libvpx-vp9`,
`libvpx`, `libopus`, `ac3`, `dca`, `wmav2`, `libopencore_amrnb`,
`libvo_amrwbenc`, `libjxl`, `libaom-av1`) sont détectés individuellement ;
ceux qui manquent sont ignorés avec une note dans le journal.

---

## 2. Lancement

```bash
python3 main.py
```

Interface :

1. **Choisir un fichier** : détection par extension + signature (magic bytes).
2. **Mode** : `Rapide` (4 itérations de dichotomie) ou `Max compression`
   (6 itérations + pré-traitements : resize/denoise/scale).
3. **Compresser** : exécution dans un thread ; barre de progression, étape en
   cours, temps écoulé/estimé et bouton **Annuler**.
4. Résultats : tailles, ratio, gain, PSNR/SSIM colorés, codec retenu, tableau
   comparatif de **tous** les codecs testés (le meilleur est surligné), aperçu
   avant/après.
5. **Obtenir le fichier .bin**, **Décompresser un .bin**, **Exporter le rapport**
   (JSON ou CSV).

---

## 3. Stratégie

| Type | Codecs testés | Mesure |
|---|---|---|
| Texte | xz (9e), bzip2 (9), Brotli (11/lgwin 24), 7-Zip PPMd & LZMA2, LZ4 HC, BWT+MTF+BZip2 | restitution octet pour octet (SHA-256) |
| Image | AVIF (OpenCV + ffmpeg/aom), JPEG XL (ffmpeg/libjxl), PNG-8, DjVu (si DjVuLibre) | PSNR/SSIM scikit-image |
| Audio | Opus, AC-3, DTS, WMA v2, AMR-NB, AMR-WB | SNR waveform alignée + SSIM spectrogramme |
| Vidéo | H.265 (libx265), VP9, VP8 + audio Opus (repli Vorbis) muxé | PSNR/SSIM filtres ffmpeg (sur l'image) |

> **Audio des vidéos** : la piste audio n'est plus supprimée. Quand la source en
> contient une, elle est réencodée en Opus (Vorbis si Opus est absent) avec des
> trames de 60 ms puis muxée dans le même payload que la vidéo. Son bitrate est
> calculé d'après le budget restant après la vidéo pour respecter les 30 % ;
> si nécessaire, le CRF final est augmenté tant que PSNR/SSIM restent au-dessus
> des seuils. Les paramètres `has_audio`, `audio_codec` et `audio_bitrate` sont
> enregistrés dans l'en-tête `.bin` et servent à restaurer le son à la
> décompression. Si aucun encodeur audio n'est disponible, l'audio est signalé
> comme non conservé dans le journal.

Optimisations :

- échantillon de 8 s (audio/vidéo) ou miniature 512 px (image) pour le réglage ;
- recherche dichotomique du plus petit bitrate/CRF/qualité satisfaisant les seuils ;
- **un seul encodage complet** avec le paramètre retenu ;
- candidats évalués en parallèle (`ThreadPoolExecutor`) ;
- arrêt anticipé si un codec dépasse déjà la taille du meilleur courant ;
- lecture/écriture par blocs de 1 MiB, tableaux `numpy` vectorisés ;
- annulation réelle des sous-processus (`Popen.terminate`) ;
- fichiers temporaires supprimés automatiquement (`tempfile`).

---

## 4. Format du conteneur `.bin`

```
magic "MCM1" | version | type | algo checksum | flags | tailles champs
| taille orig. (u64) | SHA-256 original (32 o) | codec | extension | nom
| paramètres JSON | CRC32 en-tête | taille payload (u64) | payload
```

`flags` bit 0 = flux sans perte (checksum vérifié à la décompression),
bit 1 = image/vidéo redimensionnée. Les paramètres JSON contiennent le codec,
la qualité/CRF/bitrate, les dimensions et le format cible. La décompression
lit l'en-tête, choisit le décodeur correspondant et restaure le nom d'origine.

---

## 5. Tests

```bash
python3 -m unittest discover -s tests -v
```

Les tests génèrent quatre médias synthétiques et vérifient pour chacun :
`compression → .bin → décompression`, le checksum (texte), les seuils PSNR/SSIM
(image/audio/vidéo) et la détection d'un en-tête corrompu.

Exemples de résultats obtenus sur les médias de test de cette machine
(les valeurs dépendent de la version de FFmpeg) :

| Média | Original | Meilleur codec | Compressé | Ratio | PSNR | SSIM |
|---|---|---|---|---|---|---|
| Texte répétitif (228 Ko) | 228 Ko | Brotli 11 | 169 o | 0,07 % | — (sans perte) | — |
| Image dégradé 512² (198 Ko) | 198 Ko | AVIF q=20 | 1,0 Ko | 0,5 % | 37,6 dB | 0,956 |
| Audio 8 s 44,1 kHz stéréo (1,35 Mo) | 1,35 Mo | Opus 38 kb/s | 63 Ko | 4,5 % | 42,2 dB | 1,000 |
| Vidéo 6 s 320×240 (223 Ko) | 223 Ko | VP9 CRF 48 | 59 Ko | 25,7 % | 37,0 dB | 0,982 |

> Note sur les seuils : PSNR ≥ 35 dB sur la **forme d'onde** est une contrainte
> très stricte pour l'audio. Un signal contenant beaucoup de bruit peut ne pas
> l'atteindre, même à bitrate élevé ; l'application renvoie alors le meilleur
> compromis et l'explique dans le journal (`NON ATTEINT`). Le SSIM du
> spectrogramme reste généralement proche de 1.

---

## 6. Structure

```
main.py        gui.py        requirements.txt        README.md
core/
  config.py     utils.py      detect.py     metrics.py
  container.py  search.py     result.py
  text_codecs.py  image_codecs.py  audio_codecs.py  video_codecs.py
tests/
  test_detect.py  test_pipeline.py
```
