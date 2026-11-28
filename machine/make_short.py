#!/usr/bin/env python3
"""Cerveau Curieux — machine à Shorts.

Usage : python machine/make_short.py shorts/<dossier>

Le dossier contient :
  script.txt   une phrase (un « moment ») par ligne, dans l'ordre. Lignes vides et # ignorées.
  prompts.txt  (optionnel) les prompts Flow, dans le même ordre : sert à remettre les images dans l'ordre.
  *.jpg/*.png  les images Flow (dans le dossier ou dans images/).
  voix.wav/mp3 (optionnel) ta voix. Sinon la voix est générée avec l'API Gemini (clé GEMINI_API_KEY).
Sortie : sortie/<dossier>.mp4
"""
import base64, difflib, glob, json, os, re, subprocess, sys, unicodedata, wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CFG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
W, H, FPS = 1080, 1920, 30
IMG_EXT = (".jpg", ".jpeg", ".png", ".webp")
AUDIO_EXT = (".wav", ".mp3", ".m4a", ".ogg", ".flac")


def log(*a):
    print("▶", *a, flush=True)


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stderr[-3000:])
        raise SystemExit(f"Échec : {' '.join(cmd[:4])}…")
    return r.stdout


def duration(path):
    return float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)]).strip())


# ---------------------------------------------------------------- texte
def clean_line(s):
    s = re.sub(r"<[^>]*>|\[[^\]]*\]", " ", s)          # balises <short pause>, [pause]
    s = re.sub(r"^\s*\d{1,3}[.)]\s+", "", s)           # « 01. » en début de ligne
    return re.sub(r"\s+", " ", s).strip()


def read_beats(folder):
    lines = (folder / "script.txt").read_text(encoding="utf-8").splitlines()
    beats = [clean_line(l) for l in lines if l.strip() and not l.lstrip().startswith("#")]
    beats = [b for b in beats if b]
    if not beats:
        raise SystemExit("script.txt est vide.")
    return beats


def norm(word):
    w = unicodedata.normalize("NFD", word.lower())
    w = "".join(c for c in w if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9]", "", w)


def words_of(text):
    # garde la ponctuation collée au mot pour l'affichage
    return [w for w in re.split(r"\s+", text.replace("« ", "«").replace(" »", "»")) if w]


# ---------------------------------------------------------------- images
def tokens(s):
    s = re.sub(r"_[0-9a-f]{6,}$", "", s)
    return {norm(t) for t in re.split(r"[\s_\-…,.;:()]+", s) if len(norm(t)) > 2}


def read_scenes(folder, n):
    p = folder / "prompts.txt"
    if not p.exists():
        return None
    blocks = [b for b in re.split(r"\n\s*\n", p.read_text(encoding="utf-8")) if "story beat" in b]
    scenes = []
    for b in blocks:
        m = re.search(r"Suggested scene:(.*?)(Translate the idea|$)", b, re.S)
        scenes.append(m.group(1) if m else b)
    return scenes if len(scenes) == n else None


def clip_scores(files, scenes):
    """Similarité image ↔ description de scène (modèle CLIP, gratuit, sur CPU)."""
    try:
        from sentence_transformers import SentenceTransformer
        from PIL import Image
        import numpy as np
        model = SentenceTransformer("clip-ViT-B-32")
        texts = [" ".join(s.split()[:40]) for s in scenes]
        ti = model.encode([Image.open(f).convert("RGB") for f in files], normalize_embeddings=True)
        tt = model.encode(texts, normalize_embeddings=True)
        sim = ti @ tt.T
        # normalisation par image : on garde l'écart relatif
        sim = (sim - sim.mean(axis=1, keepdims=True)) / (sim.std(axis=1, keepdims=True) + 1e-6)
        return np.asarray(sim)
    except Exception as e:
        log("CLIP indisponible :", str(e)[:120])
        return None


def order_images(folder, beats):
    files = [p for p in folder.iterdir() if p.suffix.lower() in IMG_EXT]
    if (folder / "images").is_dir():
        files += [p for p in (folder / "images").iterdir() if p.suffix.lower() in IMG_EXT]
    files = [f for f in files if not f.name.startswith("_")]
    if not files:
        return []
    if all(re.match(r"^\d+", f.name) for f in files):
        log("Images numérotées : ordre par numéro.")
        return sorted(files, key=lambda f: int(re.match(r"^\d+", f.name).group()))
    scenes = read_scenes(folder, len(beats))
    if not scenes:
        log("Pas de prompts.txt utilisable : ordre alphabétique.")
        return sorted(files, key=lambda f: f.name.lower())
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    st = [tokens(s) for s in scenes]
    ft = [tokens(f.stem) for f in files]
    score = np.zeros((len(files), len(scenes)))
    for i, a in enumerate(ft):
        for j, b in enumerate(st):
            stems_b = {x[:5] for x in b}
            score[i, j] = sum(1 for x in a if x in b or x[:5] in stems_b) / (len(a) or 1)
    clip = clip_scores(files, scenes)
    if clip is not None:
        score = score * 0.5 + clip          # l'image elle-même compte plus que son nom
        log("Ordre des images vérifié par analyse visuelle (CLIP).")
    rows, cols = linear_sum_assignment(-score)
    slot = {c: files[r] for r, c in zip(rows, cols)}
    log(f"Images remises dans l'ordre grâce aux prompts ({len(slot)}/{len(scenes)}).")
    return [slot.get(j) for j in range(len(scenes))]


# ---------------------------------------------------------------- voix
def find_voice(folder):
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() in AUDIO_EXT and not p.name.startswith("_"):
            return p
    return None


def tts(text, out):
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise SystemExit("Pas de voix dans le dossier et pas de clé GEMINI_API_KEY.")
    import requests
    last = ""
    for model in CFG["voix"]["modeles"]:
        for voice in CFG["voix"]["voix"]:
            body = {"contents": [{"parts": [{"text": text}]}],
                    "generationConfig": {"responseModalities": ["AUDIO"],
                                         "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}}}}
            r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                              headers={"x-goog-api-key": key}, json=body, timeout=300)
            if r.ok:
                try:
                    data = base64.b64decode(r.json()["candidates"][0]["content"]["parts"][0]["inlineData"]["data"])
                except Exception:
                    last = r.text[:300]
                    continue
                with wave.open(str(out), "wb") as wf:
                    wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(24000); wf.writeframes(data)
                log(f"Voix générée : {model} / {voice}")
                return
            last = f"{model}/{voice} → {r.status_code} {r.text[:200]}"
            log("Essai voix échoué :", last)
    raise SystemExit("Impossible de générer la voix : " + last)


# ---------------------------------------------------------------- calage
def whisper_words(audio):
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        return None
    model = WhisperModel(CFG["calage"]["modele_whisper"], device="cpu", compute_type="int8")
    segs, _ = model.transcribe(str(audio), language="fr", word_timestamps=True, vad_filter=False)
    return [(w.word.strip(), w.start, w.end) for s in segs for w in s.words]


def align(beats, audio):
    """Renvoie la liste des mots du script avec (texte, début, fin, index_du_moment)."""
    script = [(w, bi) for bi, b in enumerate(beats) for w in words_of(b)]
    total = duration(audio)
    hw = whisper_words(audio)
    times = [None] * len(script)
    if hw:
        a = [norm(w) for w, _ in script]
        b = [norm(w) for w, _, _ in hw]
        sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
        for blk in sm.get_matching_blocks():
            for k in range(blk.size):
                times[blk.a + k] = (hw[blk.b + k][1], hw[blk.b + k][2])
        log(f"Calage Whisper : {sum(t is not None for t in times)}/{len(script)} mots reconnus.")
        start0, end0 = hw[0][1], hw[-1][2]
    else:
        log("Whisper indisponible : calage proportionnel.")
        start0, end0 = 0.15, total - 0.3
    # interpolation des mots non reconnus, au prorata du nombre de lettres
    weights = [max(len(norm(w)), 1) + 2 for w, _ in script]
    known = [i for i, t in enumerate(times) if t]
    edges = [-1] + known + [len(script)]
    for i0, i1 in zip(edges, edges[1:]):
        if i1 - i0 <= 1:
            continue
        t0 = times[i0][1] if i0 >= 0 else start0
        t1 = times[i1][0] if i1 < len(script) else end0
        if t1 < t0:
            t1 = t0 + 0.05 * (i1 - i0)
        tot = sum(weights[i0 + 1:i1]) or 1
        acc = 0
        for k in range(i0 + 1, i1):
            s = t0 + (t1 - t0) * acc / tot
            acc += weights[k]
            times[k] = (s, t0 + (t1 - t0) * acc / tot)
    out = []
    for i, (w, bi) in enumerate(script):
        s, e = times[i]
        out.append([w, max(0.0, s), max(s + 0.05, e), bi])
    for i in range(len(out) - 1):          # pas de chevauchement
        out[i][2] = min(out[i][2], out[i + 1][1]) if out[i + 1][1] > out[i][1] else out[i][2]
    return out, total


# ---------------------------------------------------------------- sous-titres
def ass_time(t):
    t = max(0, t); h = int(t // 3600); m = int(t % 3600 // 60); s = t % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def ass_escape(s):
    return s.replace("{", "(").replace("}", ")")


def make_ass(words, path, end_total):
    st = CFG["sous_titres"]
    groups, cur = [], []
    for w in words:
        if cur and (len(cur) >= st["mots_max"] or w[3] != cur[-1][3]):
            groups.append(cur); cur = []
        cur.append(w)
        if re.search(r"[.!?…:]$", w[0]):
            groups.append(cur); cur = []
    if cur:
        groups.append(cur)
    hl, base = st["couleur_mot"], st["couleur"]
    lines = [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {H}", "WrapStyle: 0", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Main,{st['police']},{st['taille']},{base},{base},&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,{st['contour']},2,2,70,70,{st['marge_bas']},1",
        "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    for gi, g in enumerate(groups):
        g_end = groups[gi + 1][0][1] if gi + 1 < len(groups) else min(end_total, g[-1][2] + 0.6)
        g_end = min(g_end, g[-1][2] + 0.6)
        for k, w in enumerate(g):
            s = w[1]
            e = g[k + 1][1] if k + 1 < len(g) else g_end
            if e <= s:
                continue
            txt = " ".join(
                (f"{{\\c{hl}\\fscx108\\fscy108}}{ass_escape(x[0])}{{\\c{base}\\fscx100\\fscy100}}" if j == k else ass_escape(x[0]))
                for j, x in enumerate(g))
            pop = "{\\fad(40,0)}" if k == 0 else ""
            lines.append(f"Dialogue: 0,{ass_time(s)},{ass_time(e)},Main,,0,0,0,,{pop}{txt}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- montage
def prep_image(src, dst):
    from PIL import Image
    im = Image.open(src).convert("RGB")
    tw, th = W * 2, H * 2
    r = max(tw / im.width, th / im.height)
    im = im.resize((round(im.width * r), round(im.height * r)), Image.LANCZOS)
    l, t = (im.width - tw) // 2, (im.height - th) // 2
    im.crop((l, t, l + tw, t + th)).save(dst, quality=95)


def render_segment(img, dur, idx, out):
    z = CFG["montage"]["zoom"]
    a, b = (1.0, 1.0 + z) if idx % 2 == 0 else (1.0 + z, 1.0)
    zexpr = f"({a}+({b}-{a})*min(t/{dur:.3f},1))"
    vf = (f"scale=w='trunc({W*2}*{zexpr}/2)*2':h='trunc({H*2}*{zexpr}/2)*2':eval=frame,"
          f"crop={W*2}:{H*2},scale={W}:{H}:flags=lanczos,setsar=1,fps={FPS},format=yuv420p")
    run(["ffmpeg", "-y", "-v", "error", "-loop", "1", "-framerate", str(FPS), "-i", str(img), "-t", f"{dur:.3f}",
         "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-an", str(out)])


def main(folder):
    folder = Path(folder).resolve()
    name = folder.name
    work = ROOT / "_travail" / name
    work.mkdir(parents=True, exist_ok=True)
    outdir = ROOT / "sortie"; outdir.mkdir(exist_ok=True)

    beats = read_beats(folder)
    log(f"{len(beats)} moments dans le script.")
    imgs = order_images(folder, beats)
    if not [i for i in imgs if i]:
        log("Pas encore d'images dans ce dossier : rien à monter pour l'instant.")
        return None
    n = len(beats)
    if len(imgs) < n:
        log(f"Attention : {len(imgs)} images pour {n} moments. Les moments sans image gardent l'image précédente.")
    imgs = (imgs + [None] * n)[:n]
    for i in range(n):
        if imgs[i] is None:
            imgs[i] = next((imgs[j] for j in range(i - 1, -1, -1) if imgs[j]), None) or next(x for x in imgs if x)

    voice = find_voice(folder)
    if not voice:
        voice = folder / "_voix_auto.wav"
        if not voice.exists():
            tts(" ".join(beats), voice)
    log("Voix :", voice.name)

    words, total = align(beats, voice)
    starts = [0.0] + [next(w[1] for w in words if w[3] == bi) for bi in range(1, n)]
    for i in range(1, n):
        starts[i] = max(starts[i], starts[i - 1] + 0.4)
    end = total + CFG["montage"]["fin_silence"]
    bounds = starts + [end]
    (work / "calage.json").write_text(json.dumps(
        [{"moment": i + 1, "debut": round(bounds[i], 2), "image": imgs[i].name, "texte": beats[i]} for i in range(n)],
        ensure_ascii=False, indent=1), encoding="utf-8")

    segs = []
    for i in range(n):
        d = bounds[i + 1] - bounds[i]
        p = work / f"img_{i:03d}.jpg"; prep_image(imgs[i], p)
        s = work / f"seg_{i:03d}.mp4"; render_segment(p, d, i, s)
        segs.append(s)
        log(f"Plan {i + 1}/{n} ({d:.1f}s) : {imgs[i].name}")
    (work / "liste.txt").write_text("".join(f"file '{s.name}'\n" for s in segs))
    run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(work / "liste.txt"), "-c", "copy", str(work / "video.mp4")])

    make_ass(words, work / "st.ass", end)
    fonts = ROOT / "assets" / "fonts"
    badge = ROOT / "assets" / "badge_abonne.png"
    music = sorted(glob.glob(str(ROOT / "assets" / "musique" / "*.mp3")))
    b_start = bounds[n - 1] if re.search(r"abonne", beats[-1], re.I) else max(0, end - 2.5)
    bw = CFG["montage"]["badge_largeur"]

    inputs = ["-i", str(work / "video.mp4"), "-i", str(voice), "-loop", "1", "-i", str(badge)]
    sub = str(work / "st.ass").replace("\\", "/").replace(":", "\\:")
    fc = (f"[2:v]scale={bw}:-1,format=rgba,fade=in:st={b_start:.2f}:d=0.25:alpha=1[bd];"
          f"[0:v][bd]overlay=(W-w)/2:{CFG['montage']['badge_y']}:enable='gte(t,{b_start:.2f})':shortest=1[v1];"
          f"[v1]subtitles='{sub}':fontsdir='{str(fonts)}'[v];"
          f"[1:a]apad=pad_dur={CFG['montage']['fin_silence']},loudnorm=I=-14:TP=-1.5:LRA=11[voice]")
    amap = "[voice]"
    if music:
        inputs += ["-stream_loop", "-1", "-i", music[0]]
        fc += f";[3:a]volume={CFG['montage']['volume_musique']}[m];[voice][m]amix=inputs=2:duration=first:normalize=0[mix]"
        amap = "[mix]"
    out = outdir / f"{name}.mp4"
    run(["ffmpeg", "-y", "-v", "error", *inputs, "-filter_complex", fc, "-map", "[v]", "-map", amap,
         "-t", f"{end:.2f}", "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart", str(out)])
    notes = [f"**Short prêt : {end:.1f} s, {n} plans.**", "",
             "Si une image n'est pas au bon endroit : renomme les images 01.jpg, 02.jpg… et ré-envoie-les.", "",
             "| # | Début | Image | Phrase |", "|---|---|---|---|"]
    notes += [f"| {i + 1} | {bounds[i]:.1f}s | {imgs[i].name[:45]} | {beats[i][:70]} |" for i in range(n)]
    (outdir / f"{name}.md").write_text("\n".join(notes) + "\n", encoding="utf-8")
    log(f"✅ Short prêt : {out} ({end:.1f}s)")
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for f in sys.argv[1:]:
        main(f)
