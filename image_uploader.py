"""
image_uploader.py — Background image uploader
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
- Monitors outputs/ folder for pending images
- Uploads oldest date folder first, then newer
- Renames uploaded images with _send suffix
- Deletes date folders older than 7 days
- Retries automatically when internet is back

FIX:
- socket.close() ab properly call hoti hai (with block se)
  Pehle har 5s mein ek socket leak hoti thi → file descriptor exhaust
"""

import os
import time
import shutil
import socket
import logging
import requests
from datetime import datetime, timedelta
from pathlib import Path

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
OUTPUT_FOLDER     = "outputs"
API_URL           = "http://192.168.60.220:9092/api/image/upload"
SEND_SUFFIX       = "_send"
IMAGE_EXTENSIONS  = {".jpg", ".jpeg", ".png", ".bmp"}
DELETE_AFTER_DAYS = 7
SCAN_INTERVAL     = 5       # seconds between scans
RETRY_DELAY       = 10      # seconds to wait when no internet

# ─────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s · %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("ImageUploader")


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def is_internet_available() -> bool:
    """
    Internet check karo.

    FIX: with block use karo taaki socket automatically close ho.
    Pehle: socket.socket(...).connect(...)  → close() kabhi nahi hoti thi
    Ab:    with socket.socket(...) as s:    → context manager auto-close karta hai

    Yeh important hai kyunki:
    - Har 5 second mein yeh function call hoti hai
    - OS har socket ke liye ek file descriptor allocate karta hai
    - Linux default limit: 1024 FD per process
    - Bina close ke: ~85 minutes mein FD exhaust, process crash
    """
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(3)
            s.connect(("8.8.8.8", 53))
        return True
    except Exception:
        return False


def is_pending(filepath: Path) -> bool:
    return (
        filepath.suffix.lower() in IMAGE_EXTENSIONS
        and not filepath.stem.endswith(SEND_SUFFIX)
    )


def mark_as_sent(filepath: Path):
    new_path = filepath.with_name(filepath.stem + SEND_SUFFIX + filepath.suffix)
    filepath.rename(new_path)


def upload_image(filepath: Path) -> bool:
    try:
        with open(filepath, "rb") as f:
            response = requests.post(
                API_URL,
                files={"files": (filepath.name, f, "image/jpeg")},
                timeout=15,
            )
        if response.status_code in (200, 201):
            return True
        log.warning(f"Upload failed [{response.status_code}]: {filepath.name}")
        return False
    except requests.exceptions.ConnectionError:
        log.warning(f"Connection error: {filepath.name}")
        return False
    except requests.exceptions.Timeout:
        log.warning(f"Timeout: {filepath.name}")
        return False
    except Exception as e:
        log.error(f"Error uploading {filepath.name}: {e}")
        return False


# ─────────────────────────────────────────────
# DATE FOLDER HELPERS
# ─────────────────────────────────────────────
def get_date_folders_sorted(base: Path) -> list:
    """Return date folders sorted oldest → newest."""
    folders = []
    for folder in base.iterdir():
        if not folder.is_dir():
            continue
        try:
            datetime.strptime(folder.name, "%Y-%m-%d")
            folders.append(folder)
        except ValueError:
            continue
    return sorted(folders)   # lexicographic = date order (YYYY-MM-DD)


def delete_old_folders(base: Path):
    cutoff = datetime.now().date() - timedelta(days=DELETE_AFTER_DAYS)
    for folder in get_date_folders_sorted(base):
        try:
            folder_date = datetime.strptime(folder.name, "%Y-%m-%d").date()
        except ValueError:
            continue
        if folder_date < cutoff:
            shutil.rmtree(folder)
            log.info(f"🗑️  Deleted old folder: {folder.name}")


# ─────────────────────────────────────────────
# CORE UPLOAD LOGIC
# ─────────────────────────────────────────────
def process_folders(base: Path):
    """Process oldest folder first, then newer ones."""
    date_folders = get_date_folders_sorted(base)
    if not date_folders:
        return

    total_pending = sum(
        len([f for f in folder.iterdir() if f.is_file() and is_pending(f)])
        for folder in date_folders
    )

    if total_pending == 0:
        return

    log.info(f"📂 {total_pending} pending image(s) across {len(date_folders)} folder(s)")

    uploaded = 0
    failed   = 0

    for folder in date_folders:
        pending = sorted([f for f in folder.iterdir() if f.is_file() and is_pending(f)])
        if not pending:
            continue

        log.info(f"  → [{folder.name}] {len(pending)} pending")

        for filepath in pending:
            if not is_internet_available():
                log.warning("⚠️  Internet lost mid-upload — pausing...")
                return

            success = upload_image(filepath)
            if success:
                mark_as_sent(filepath)
                uploaded += 1
                log.info(f"     ✅ {filepath.name}")
            else:
                failed += 1

    if uploaded or failed:
        log.info(f"  Done → Uploaded: {uploaded} | Failed: {failed}")


# ─────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────
def main():
    base = Path(OUTPUT_FOLDER)
    base.mkdir(exist_ok=True)

    log.info("🚀 Image Uploader started")
    log.info(f"   Monitoring  : {base.resolve()}")
    log.info(f"   API         : {API_URL}")
    log.info(f"   Scan every  : {SCAN_INTERVAL}s")
    log.info(f"   Auto-delete : folders older than {DELETE_AFTER_DAYS} days")
    log.info(f"   Folder order: oldest first → newest last")

    while True:
        try:
            if not is_internet_available():
                log.warning(f"⚠️  No internet — retrying in {RETRY_DELAY}s...")
                time.sleep(RETRY_DELAY)
                continue

            delete_old_folders(base)
            process_folders(base)

        except Exception as e:
            log.error(f"Unexpected error: {e}")

        time.sleep(SCAN_INTERVAL)


if __name__ == "__main__":
    main()
