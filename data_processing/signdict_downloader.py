import requests
import json
import os
import subprocess
import tempfile

from tqdm import tqdm

GRAPHQL_ENDPOINT = "https://signdict.org/graphql-api"

QUERY_BY_ID = """
query GetEntryById($id: ID!) {
  entry(id: $id) {
    id
    text
    type
    currentVideo {
      videoUrl
      license
      copyright
      originalHref
      user {
        name
      }
    }
  }
}
"""

if __name__ == "__main__":
    processed_words = []
    TRAIN_DIR = "./dictionary/train"
    TEST_DIR = "./dictionary/test"
    try:
        os.makedirs(TRAIN_DIR)
        os.makedirs(TEST_DIR)
    except FileExistsError:
        pass

    processed_words = []
    for i in tqdm(range(10000)):
        id = f"{i:04d}"
        """
        Sucht einen Eintrag anhand seiner ID, lädt das Video herunter und
        bettet Lizenz-/Copyright-Informationen in die Metadaten ein.
        """
        payload = {
            "query": QUERY_BY_ID,
            "variables": {"id": id},
        }
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        try:
            response = requests.post(
                GRAPHQL_ENDPOINT, json=payload, headers=headers, timeout=20
            )
            response.raise_for_status()
        except requests.exceptions.RequestException:
            continue

        try:
            data = response.json()
        except json.JSONDecodeError:
            continue

        if "errors" in data:
            continue

        entry = data.get("data", {}).get("entry")
        if not entry:
            continue

        video_info = entry.get("currentVideo")
        if not video_info or not video_info.get("videoUrl"):
            continue

        entry_text = entry.get("text", id)
        video_url = video_info["videoUrl"]

        license_type = video_info.get("license") or "unbekannt"
        copyright_holder = video_info.get("copyright") or "unbekannt"
        original_href = video_info.get("originalHref") or ""
        author = (video_info.get("user") or {}).get("name") or "unbekannt"

        # Dateiname vorbereiten
        file_extension = os.path.splitext(video_url.split("?")[0])[1] or ".mp4"
        safe_filename = (
            "".join(c for c in entry_text if c.isalnum() or c in " _-").rstrip().lower()
        )
        filename = f"{safe_filename}_{entry['id']}{file_extension}"
        if safe_filename in processed_words:
            filepath = os.path.join(TEST_DIR, filename)
        else:
            filepath = os.path.join(TRAIN_DIR, filename)
        processed_words.append(safe_filename)

        # 1. Video in temporäre Datei laden
        tmp_fd, tmp_path = tempfile.mkstemp(suffix=file_extension)
        os.close(tmp_fd)

        try:
            with requests.get(video_url, stream=True, timeout=30) as r:
                r.raise_for_status()
                with open(tmp_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=8192):
                        f.write(chunk)
        except requests.exceptions.RequestException:
            os.remove(tmp_path)
            continue

        # Zusammengefasste Quellenangabe für das Kommentarfeld
        comment_parts = [
            f"License: {license_type}",
            f"Copyright: {copyright_holder}",
            f"Author: {author}",
        ]
        if original_href:
            comment_parts.append(f"Source: {original_href}")
        comment_parts.append("Source database: https://signdict.org")
        comment = " | ".join(comment_parts)

        ffmpeg_cmd = [
            "ffmpeg",
            "-y",
            "-i",
            tmp_path,
            "-c",
            "copy",
            "-metadata",
            f"title={entry_text}",
            "-metadata",
            f"artist={author}",
            "-metadata",
            f"copyright={copyright_holder}",
            "-metadata",
            f"license={license_type}",
            "-metadata",
            f"comment={comment}",
            filepath,
        ]

        try:
            subprocess.run(
                ffmpeg_cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                check=True,
            )
        except subprocess.CalledProcessError:
            os.replace(tmp_path, filepath)
        else:
            os.remove(tmp_path)
