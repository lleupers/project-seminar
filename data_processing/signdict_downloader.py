"""
Downloads all videos on signdict.org
if there are multiple videos per entry, one is saved in the testing directory.
The rest is saved in the training directory. Used for KNN-Classifier
AI-generated
"""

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
    videos {
      id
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
    TRAIN_DIR = "./dictionary/train"
    TEST_DIR = "./dictionary/test"
    try:
        os.makedirs(TRAIN_DIR)
        os.makedirs(TEST_DIR)
    except FileExistsError:
        pass

    for i in tqdm(range(10000)):
        id = f"{i:04d}"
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

        video_list = entry.get("videos")
        if not video_list:
            continue

        entry_text = entry.get("text", id)
        safe_filename = (
            "".join(c for c in entry_text if c.isalnum() or c in " _-").rstrip().lower()
        )

        # Entscheide, ob es sich um einen Eintrag mit mehreren Videos handelt
        multiple_videos = len(video_list) > 1

        for idx, video_info in enumerate(video_list):
            video_url = video_info.get("videoUrl")
            if not video_url:
                continue

            license_type = video_info.get("license") or "unbekannt"
            copyright_holder = video_info.get("copyright") or "unbekannt"
            original_href = video_info.get("originalHref") or ""
            author = (video_info.get("user") or {}).get("name") or "unbekannt"
            video_id = video_info.get("id", "unknown")

            # Dateiname vorbereiten (mit Video-ID zur Eindeutigkeit)
            file_extension = os.path.splitext(video_url.split("?")[0])[1] or ".mp4"
            filename = f"{safe_filename}_{entry['id']}_{video_id}{file_extension}"

            # Zuweisung zu TRAIN oder TEST
            if multiple_videos and idx == 0:
                # Erstes Video bei mehreren -> TEST
                filepath = os.path.join(TEST_DIR, filename)
            else:
                # Einzelvideo oder weitere Videos -> TRAIN
                filepath = os.path.join(TRAIN_DIR, filename)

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
