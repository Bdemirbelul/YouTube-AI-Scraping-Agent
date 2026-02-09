import os
import re
import json
import urllib.parse
from typing import List, Optional, Dict, Any, Tuple

from dotenv import load_dotenv
from apify_client import ApifyClient
from pydantic import BaseModel, Field
from openai import OpenAI

load_dotenv()

APIFY_TOKEN = os.getenv("APIFY_TOKEN")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not APIFY_TOKEN:
    raise RuntimeError("Missing APIFY_TOKEN")
if not OPENAI_API_KEY:
    raise RuntimeError("Missing OPENAI_API_KEY")


class Track(BaseModel):
    title: str
    genius_url: Optional[str] = None


class AlbumTracks(BaseModel):
    artist: str
    album: str
    year: Optional[int] = None
    tracks: List[Track] = Field(default_factory=list)


def clean_artist_name(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\s*-\s*Topic\s*$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*\(.*?\)\s*$", "", s).strip()
    return s


def guess_artist_from_title(title: str) -> Optional[str]:
    seps = [" - ", " — ", " – "]
    for sep in seps:
        if sep in title:
            left, _ = title.split(sep, 1)
            cand = clean_artist_name(left)
            if cand and len(cand) <= 60:
                return cand
    return None


def normalize_genius_url(url: str) -> str:
    u = url.strip()
    u = u.split("?")[0]
    return u


def genius_search_url(artist: str, track: str) -> str:
    q = f"{artist} {track}"
    return "https://genius.com/search?" + urllib.parse.urlencode({"q": q})


def safe_json_extract(text: str) -> Dict[str, Any]:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        raise RuntimeError("LLM did not return JSON")
    return json.loads(text[start:end+1])


def apify_get_artist_from_youtube(youtube_url: str, apify: ApifyClient) -> Tuple[str, Dict[str, Any]]:
    run_input = {"startUrls": [{"url": youtube_url}], "maxResults": 1}
    run = apify.actor("streamers/youtube-scraper").call(run_input)

    items = list(apify.dataset(run["defaultDatasetId"]).iterate_items())
    if not items:
        raise RuntimeError("YouTube scraper returned no items")

    it = items[0]
    channel = (it.get("channelName") or it.get("channelTitle") or it.get("author") or "").strip()
    title = (it.get("title") or "").strip()

    artist = clean_artist_name(channel) if channel else ""
    if not artist or len(artist) < 2:
        guessed = guess_artist_from_title(title)
        if guessed:
            artist = guessed

    if not artist:
        raise RuntimeError(f"Could not derive artist from YouTube data. title={title}, channel={channel}")

    return artist, {"youtube_item": it, "derived_artist": artist}


def llm_first_album_tracks(artist: str) -> AlbumTracks:
    client = OpenAI(api_key=OPENAI_API_KEY)

    system = "Return ONLY valid JSON."
    user = {
        "task": "Find the artist's FIRST studio album and list all tracks.",
        "artist": artist,
        "schema": {
            "artist": "string",
            "album": "string",
            "year": "number|null",
            "tracks": [{"title": "string", "genius_url": "string|null"}]
        }
    }

    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.1,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(user)},
        ],
    )

    data = safe_json_extract(resp.choices[0].message.content)
    return AlbumTracks(**data)


def apify_get_genius_song_url_via_search(search_url: str, apify: ApifyClient) -> str:
    page_function = r"""
    async function pageFunction(context) {
      const { page, request } = context;
      const first = await page.$('a[href*="/lyrics"]');
      if (!first) return { firstResult: null };
      const href = await first.evaluate(el => el.getAttribute('href'));
      return { firstResult: href };
    }
    """

    run_input = {
        "startUrls": [{"url": search_url}],
        "pageFunction": page_function,
        "maxRequestsPerCrawl": 3,
    }

    run = apify.actor("apify/web-scraper").call(run_input)
    items = list(apify.dataset(run["defaultDatasetId"]).iterate_items())

    for it in items:
        if it.get("firstResult"):
            return normalize_genius_url(it["firstResult"])

    raise RuntimeError("No Genius result found")


def apify_scrape_lyrics(genius_url: str, apify: ApifyClient) -> str:
    page_function = r"""
    async function pageFunction(context) {
      const { page } = context;
      const nodes = await page.$$('[data-lyrics-container="true"]');
      let text = "";
      for (const n of nodes) text += await n.evaluate(el => el.innerText + "\n");
      return { lyrics: text };
    }
    """

    run_input = {
        "startUrls": [{"url": genius_url}],
        "pageFunction": page_function,
        "maxRequestsPerCrawl": 3,
    }

    run = apify.actor("apify/web-scraper").call(run_input)
    items = list(apify.dataset(run["defaultDatasetId"]).iterate_items())

    if not items or not items[0].get("lyrics"):
        raise RuntimeError("Lyrics scrape failed")

    return items[0]["lyrics"].strip()


def extract_raw_lyrics_text(lyric: str) -> str:
    lines = [ln.rstrip() for ln in lyric.splitlines()]
    out = []
    blank = 0
    for ln in lines:
        if ln.strip() == "":
            blank += 1
            if blank <= 1:
                out.append("")
        else:
            blank = 0
            out.append(ln)
    return "\n".join(out).strip()


def run_agent(youtube_url: str) -> Dict[str, Any]:
    apify = ApifyClient(APIFY_TOKEN)

    artist, yt_debug = apify_get_artist_from_youtube(youtube_url, apify)
    album_tracks = llm_first_album_tracks(artist)

    results = {
        "input_youtube_url": youtube_url,
        "artist": album_tracks.artist,
        "album": album_tracks.album,
        "year": album_tracks.year,
        "tracks": [],
        "debug": {"youtube": yt_debug},
    }

    for tr in album_tracks.tracks:
        title = tr.title.strip()
        genius_url = tr.genius_url

        if not genius_url:
            s_url = genius_search_url(album_tracks.artist, title)
            genius_url = apify_get_genius_song_url_via_search(s_url, apify)

        lyrics = apify_scrape_lyrics(genius_url, apify)
        raw = extract_raw_lyrics_text(lyrics)

        results["tracks"].append(
            {"title": title, "genius_url": genius_url, "lyrics_raw": raw}
        )

    return results


if __name__ == "__main__":
    url = "https://www.youtube.com/watch?v=rSaC-YbSDpo"
    data = run_agent(url)
    print(json.dumps(data, ensure_ascii=False, indent=2))
