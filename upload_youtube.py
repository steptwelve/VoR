#!/usr/bin/env python3
"""
upload_youtube.py - Upload today's meditation video to YouTube.

Usage:
    python3 upload_youtube.py               # uploads today's date
    python3 upload_youtube.py 03-10 2026    # uploads specific date
    python3 upload_youtube.py 03-10 2026 es # uploads Spanish version

Reads credentials from youtube_token.json and youtube_client_secrets.json.

VOR_FORMAT=short uploads the vertical Short. VOR_BRAND=scisaa uploads the
SCISAA-branded Short (MM-DD-SCISAA-SHORT.mp4) to the SCISAA channel, using
its own token (youtube_token_scisaa.json / YT_TOKEN_JSON_SCISAA) — never the
@StepTwelveSAA one.
"""

import sys
import os
import json
from pathlib import Path
from datetime import datetime

# ── Date / Language args ──────────────────────────────────────
MMDD   = sys.argv[1] if len(sys.argv) > 1 else datetime.now().strftime("%m-%d")
YEAR   = sys.argv[2] if len(sys.argv) > 2 else str(datetime.now().year)
# VOR_LANG env var is the canonical way to set language (matches build-video.sh).
# sys.argv[3] is supported for manual invocation.
LANG   = sys.argv[3] if len(sys.argv) > 3 else os.environ.get("VOR_LANG", "en")

DAILY_DIR  = Path(__file__).parent
OUTPUT_DIR = DAILY_DIR / "output"

# VOR_FORMAT=short uploads the vertical Short built by build_short.py
IS_SHORT = os.environ.get("VOR_FORMAT", "") == "short"
LANG_SUFFIX = "-es" if LANG == "es" else ""

# VOR_BRAND=scisaa: SCISAA-branded Short to the SCISAA channel
BRAND = os.environ.get("VOR_BRAND", "vor")
if BRAND not in ("vor", "scisaa"):
    print(f"❌ Unknown VOR_BRAND: {BRAND}")
    sys.exit(1)
if BRAND == "scisaa" and not IS_SHORT:
    print("❌ VOR_BRAND=scisaa is only supported with VOR_FORMAT=short")
    sys.exit(1)
BRAND_TAG = "-SCISAA" if BRAND == "scisaa" else ""

# File paths
if IS_SHORT:
    VIDEO_FILE     = OUTPUT_DIR / f"{MMDD}{LANG_SUFFIX}{BRAND_TAG}-SHORT.mp4"
    THUMBNAIL_FILE = None   # the API can't set custom thumbnails on Shorts
elif LANG == "es":
    VIDEO_FILE     = OUTPUT_DIR / f"{MMDD}-es-FINAL.mp4"
    THUMBNAIL_FILE = OUTPUT_DIR / f"{MMDD}-es-titlecard.png"
else:
    VIDEO_FILE     = OUTPUT_DIR / f"{MMDD}-FINAL.mp4"
    THUMBNAIL_FILE = OUTPUT_DIR / f"{MMDD}-titlecard.png"

TOKEN_FILE          = DAILY_DIR / ("youtube_token_scisaa.json" if BRAND == "scisaa"
                                   else "youtube_token.json")
TOKEN_ENV           = "YT_TOKEN_JSON_SCISAA" if BRAND == "scisaa" else "YT_TOKEN_JSON"
CLIENT_SECRETS_FILE = DAILY_DIR / "youtube_client_secrets.json"

# ── Validate files exist ──────────────────────────────────────
if not VIDEO_FILE.exists():
    print(f"❌ Video not found: {VIDEO_FILE}")
    sys.exit(1)
if THUMBNAIL_FILE and not THUMBNAIL_FILE.exists():
    print(f"⚠️  Thumbnail not found: {THUMBNAIL_FILE} (uploading without thumbnail)")
    THUMBNAIL_FILE = None

# ── Build title and description ───────────────────────────────
# Parse date for display
try:
    date_obj   = datetime.strptime(f"{MMDD}-{YEAR}", "%m-%d-%Y")
    date_str   = date_obj.strftime("%B %-d, %Y")   # e.g. "March 10, 2026"
    month_year = date_obj.strftime("%B %Y")
except Exception:
    date_str   = f"{MMDD}-{YEAR}"
    month_year = YEAR

if LANG == "es":
    title       = f"Voces de Recuperación — {date_str}"
    description = f"""Meditación Diaria de Voces de Recuperación para el {date_str}.

Voces de Recuperación es un lector diario para personas en recuperación de la adicción sexual, publicado por Adictos Sexuales Anónimos® (ASA).

📖 Lectura de hoy: https://saa-recovery.org/daily-meditation-from-voices-of-recovery/

Adictos Sexuales Anónimos (ASA) es una confraternidad de personas que comparten su experiencia, fortaleza y esperanza con el objetivo de superar su adicción sexual.

🌐 Más información: https://saa-recovery.org
🤝 Encuentra una reunión: https://saa-meetings.org

#recuperacion #adiccion #SAA #ASA #meditacion #VocesDeRecuperacion"""
    tags        = ["recuperación", "adicción sexual", "SAA", "meditación diaria",
                   "Adictos Sexuales Anónimos", "ASA", "voces de recuperación", "espiritualidad"]
    playlist_id = os.environ.get("YT_PLAYLIST_ID_ES", "")
else:
    title       = f"Voices of Recovery — {date_str}"
    description = f"""Daily Meditation from Voices of Recovery for {date_str}.

Voices of Recovery is a daily reader for people in recovery from sex addiction, published by Sex Addicts Anonymous® (SAA).

📖 Today's reading: https://saa-recovery.org/daily-meditation-from-voices-of-recovery/

Sex Addicts Anonymous (SAA) is a fellowship of individuals who share their experience, strength, and hope with each other so they may overcome their sexual addiction and help others recover from sexual addiction or dependency.

🌐 Learn more: https://saa-recovery.org
🤝 Find a meeting: https://saa-meetings.org

#recovery #sobriety #addiction #SAA #dailymeditation #VoicesOfRecovery #sexaddict"""
    tags        = ["recovery", "sex addiction", "SAA", "daily meditation",
                   "Sex Addicts Anonymous", "voices of recovery", "sobriety",
                   "spirituality", "12 step"]
    playlist_id = os.environ.get("YT_PLAYLIST_ID_EN",
                                 "PL8OsToLnGRr_XtJlzH-Md6QmFkkcpuMSl")

# ── Short-specific metadata ───────────────────────────────────
# Same text as the landscape video, plus #Shorts in the title, and its own
# (optional) playlist so Shorts don't mix into the daily-video playlist.
if IS_SHORT:
    title = f"{title} #Shorts"
    description = "#Shorts\n" + description
    playlist_id = os.environ.get(
        "YT_PLAYLIST_ID_SHORTS_ES" if LANG == "es" else "YT_PLAYLIST_ID_SHORTS", "")

# ── SCISAA channel metadata ───────────────────────────────────
# scisaa.org links carry UTM tags so Google Analytics on scisaa.org (Site Kit)
# shows visits that came from these videos (Acquisition → Traffic acquisition,
# campaign "daily_meditation").
if BRAND == "scisaa":
    SCISAA_URL = ("https://scisaa.org/?utm_source=youtube&utm_medium=shorts"
                  f"&utm_campaign=daily_meditation&utm_content={'es' if LANG == 'es' else 'en'}")
    if LANG == "es":
        MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
                 "agosto", "septiembre", "octubre", "noviembre", "diciembre"]
        try:
            fecha = f"{date_obj.day} de {MESES[date_obj.month - 1]} de {date_obj.year}"
        except Exception:
            fecha = date_str
        title = f"Voces de Recuperación — {fecha} #Shorts"
        description = f"""#Shorts
Meditación Diaria de Voces de Recuperación para el {fecha}, compartida por el Intergrupo del Sur de California de Adictos Sexuales Anónimos (SCISAA).

Voces de Recuperación es un lector diario publicado por Adictos Sexuales Anónimos® (ASA).

🤝 Reuniones en español y en línea, en todo el mundo: https://www.saa-meetings.org/meetings
📍 Reuniones en el Sur de California: {SCISAA_URL}
🌐 SAA en todo el mundo: https://saa-recovery.org

El contenido de este canal no ha sido aprobado por la ISO de SAA, Inc., y puede no reflejar sus opiniones ni sus políticas.

#recuperacion #SAA #ASA #meditacion #VocesDeRecuperacion #SurDeCalifornia"""
        tags = tags + ["SCISAA", "Sur de California", "Los Ángeles"]
        playlist_id = os.environ.get("YT_PLAYLIST_ID_SCISAA_ES", "")
    else:
        description = f"""#Shorts
Daily Meditation from Voices of Recovery for {date_str}, shared by the Southern California Intergroup of Sex Addicts Anonymous (SCISAA).

Voices of Recovery is a daily reader published by Sex Addicts Anonymous® (SAA).

📍 SAA meetings in Southern California: {SCISAA_URL}
🌐 SAA worldwide: https://saa-recovery.org
🤝 Find a meeting anywhere: https://saa-meetings.org

The content of this channel has not been approved by, and may not reflect the opinions or policies of, the ISO of SAA, Inc.

#recovery #SAA #dailymeditation #VoicesOfRecovery #SouthernCalifornia #LosAngeles"""
        tags = tags + ["SCISAA", "Southern California", "Los Angeles"]
        playlist_id = os.environ.get("YT_PLAYLIST_ID_SCISAA", "")

PRIVACY = os.environ.get("YT_PRIVACY_SHORTS", "public") if IS_SHORT else "public"

# ── Google API auth ───────────────────────────────────────────
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from googleapiclient.errors import HttpError

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.force-ssl",
    "https://www.googleapis.com/auth/youtube",
]

def get_credentials():
    """Load credentials from token file, refreshing if needed."""
    creds = None

    # Try token file first
    if TOKEN_FILE.exists():
        creds = Credentials.from_authorized_user_file(str(TOKEN_FILE), SCOPES)

    # Try env var (GitHub Actions)
    if not creds and os.environ.get(TOKEN_ENV):
        token_data = json.loads(os.environ[TOKEN_ENV])
        with open(TOKEN_FILE, "w") as f:
            json.dump(token_data, f)
        creds = Credentials.from_authorized_user_file(str(TOKEN_FILE), SCOPES)

    if not creds:
        print(f"❌ No YouTube credentials found ({TOKEN_FILE.name} / {TOKEN_ENV}).")
        print("   Run: python3 get_youtube_token.py")
        sys.exit(1)

    # Refresh if expired
    if creds.expired and creds.refresh_token:
        print("🔄 Refreshing YouTube token...")
        creds.refresh(Request())
        TOKEN_FILE.write_text(creds.to_json())

    return creds

# ── Upload ────────────────────────────────────────────────────
print(f"📤 Uploading: {VIDEO_FILE.name}" + ("  → SCISAA channel" if BRAND == "scisaa" else ""))
print(f"   Title:     {title}")
print(f"   Playlist:  {playlist_id or '(none)'}")
print()

creds   = get_credentials()
youtube = build("youtube", "v3", credentials=creds)

# Upload video
body = {
    "snippet": {
        "title":       title,
        "description": description,
        "tags":        tags,
        "categoryId":  "22",  # People & Blogs
        # Tell YouTube the language so auto-captions use the right model
        # instead of guessing from the audio.
        "defaultLanguage":      LANG,   # "en" or "es"
        "defaultAudioLanguage": LANG,
    },
    "status": {
        "privacyStatus":           PRIVACY,
        "selfDeclaredMadeForKids": False,
    },
}

media = MediaFileUpload(str(VIDEO_FILE), mimetype="video/mp4",
                        resumable=True, chunksize=1024*1024*10)

print("⬆️  Uploading video (this may take a minute)...")
request  = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
response = None
while response is None:
    status, response = request.next_chunk()
    if status:
        pct = int(status.progress() * 100)
        print(f"   {pct}%...", end="\r")

video_id = response["id"]
print(f"\n✅ Uploaded: https://www.youtube.com/watch?v={video_id}")

# Upload thumbnail
if THUMBNAIL_FILE:
    print("🖼️  Uploading thumbnail...")
    # Compress thumbnail if needed (YouTube max 2MB)
    thumb_path = str(THUMBNAIL_FILE)
    thumb_size = THUMBNAIL_FILE.stat().st_size
    if thumb_size > 1.9 * 1024 * 1024:
        from PIL import Image
        import tempfile
        img = Image.open(THUMBNAIL_FILE).convert("RGB")
        img = img.resize((1280, 720), Image.LANCZOS)
        tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
        img.save(tmp.name, "JPEG", quality=85)
        thumb_path = tmp.name
        print(f"   (Compressed from {thumb_size//1024}KB)")

    # A thumbnail failure must not stop the playlist step or fail the run:
    # the video is already live. Channels without YouTube phone
    # verification get 403 "doesn't have permissions to upload and set
    # custom video thumbnails" (fix: verify at youtube.com/verify).
    try:
        youtube.thumbnails().set(
            videoId=video_id,
            media_body=MediaFileUpload(thumb_path, mimetype="image/jpeg")
        ).execute()
        print("   ✅ Thumbnail set")
    except HttpError as e:
        reason = getattr(e, "reason", None) or str(e)
        print(f"   ⚠️  Thumbnail not set ({e.resp.status}): {reason}")
        print(f"::warning title=YouTube thumbnail not set::{reason} "
              "— video uploaded; if 403, verify the channel at youtube.com/verify")

# Add to playlist
if playlist_id:
    print(f"📋 Adding to playlist {playlist_id}...")
    youtube.playlistItems().insert(
        part="snippet",
        body={
            "snippet": {
                "playlistId": playlist_id,
                "resourceId": {
                    "kind":    "youtube#video",
                    "videoId": video_id,
                },
            }
        }
    ).execute()
    print("   ✅ Added to playlist")

print()
print(f"🎉 Done! Watch at: https://www.youtube.com/watch?v={video_id}")
