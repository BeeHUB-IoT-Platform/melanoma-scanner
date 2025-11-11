
"""ISIC Archive fetcher.
Implements a minimal client for the ISIC API (v2/v3 depending on endpoint) to search and
download images + metadata. Authentication is optional for public datasets.
"""
from __future__ import annotations
import os, time, math, hashlib
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import requests
from tenacity import retry, wait_exponential, stop_after_attempt
from ..utils.logging import log

ISIC_API = "https://api.isic-archive.com/api/v2"  # documented public endpoints

def _safe_filename(text: str) -> str:
    h = hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]
    return f"{h}.jpg"

@retry(wait=wait_exponential(multiplier=1, min=1, max=10), stop=stop_after_attempt(5))
def _get(url: str, params=None, headers=None):
    r = requests.get(url, params=params, headers=headers, timeout=60)
    r.raise_for_status()
    return r

def search_images(query: str, limit: int = 100, diagnosis_in: Optional[List[str]] = None) -> List[Dict]:
    """Search ISIC for images. `diagnosis_in` can include e.g., ['melanoma', 'nevus']"""
    results = []
    page_size = 100
    pages = math.ceil(limit / page_size)
    for page in range(pages):
        params = {"limit": page_size, "offset": page * page_size}
        if query:
            params["query"] = query
        if diagnosis_in:
            params["diagnosis"] = ",".join(diagnosis_in)
        r = _get(f"{ISIC_API}/images/search/", params=params)
        items = r.json().get("results", [])
        results.extend(items)
        if len(results) >= limit or not items:
            break
    return results[:limit]

def download_images(items: List[Dict], out_dir: str) -> None:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    meta = []
    for it in items:
        image_id = it.get("id") or it.get("_id") or it.get("imageId")
        if not image_id:
            continue
        # JPG endpoint (public)
        img_url = f"{ISIC_API}/images/{image_id}/download"
        try:
            r = _get(img_url)
            fname = _safe_filename(image_id)
            fout = out / fname
            with open(fout, "wb") as f:
                f.write(r.content)
            # store simplified metadata
            meta.append({
                "image_id": image_id,
                "file": str(fout.name),
                "diagnosis": it.get("meta", {}).get("clinical", {}).get("diagnosis", None)
            })
            log.info(f"Downloaded {fout.name}")
        except Exception as e:
            log.warning(f"Failed {image_id}: {e}")
    # write metadata
    import json
    with open(out / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    log.info(f"Saved metadata for {len(meta)} images to {out/'metadata.json'}")
