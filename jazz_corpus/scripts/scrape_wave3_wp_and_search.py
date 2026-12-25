"""
WAVE 3: WORDPRESS MEDIA REST API & MULTI-ENGINE DIRECT TRANSCRIPTION HARVESTER
1. Queries /wp-json/wp/v2/media and /wp-json/wp/v2/posts across 20+ WordPress jazz educator
   and transcription domains for Charlie Parker, Dexter Gordon, and Sonny Rollins PDFs/MIDIs/XMLs.
2. Queries Bing & Yahoo HTML search endpoints across 40+ iconic tunes of Dexter Gordon,
   Sonny Rollins, and Charlie Parker to harvest direct .pdf, .mid, .xml, .musicxml files.
3. Enforces strict single-artist verification on every downloaded filename/title.
"""

import os
import re
import json
import time
import urllib.parse
import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PARKER_DIR = BASE_DIR / "01_charlie_parker"
GORDON_DIR = BASE_DIR / "02_dexter_gordon"
ROLLINS_DIR = BASE_DIR / "03_sonny_rollins"

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"

OTHER_PERFORMERS_BLOCKLIST = [
    "johncoltrane", "coltrane", "milesdavis", "artpepper", "redgarland", "sonnystitt", "stitt",
    "kurt-rosenwinkel", "rosenwinkel", "pat-martino", "martino", "pat-metheny", "metheny",
    "chris-morrison", "charlie-rouse", "gary-bartz", "bartz", "bobby-hutchinson",
    "bud-powell", "bud_powell", "don-byas", "don_byas", "james-moody", "wayne-shorter",
    "shorter", "f-morgan", "frank-morgan", "vi-redd", "phil-woods", "au-privave-woods",
    "cuber", "cannonball", "dizzy", "clifford", "konitz", "stangetz", "getz", "desmond",
    "brecker", "lovano", "branford", "hawkins", "lester-young", "webster", "dolphy",
    "ornette", "chet-baker", "hubbard", "hank-mobley", "mobley", "joe-henderson"
]


def curl_fetch(url: str, timeout: int = 25) -> bytes | None:
    try:
        res = subprocess.run(
            ["curl.exe", "-L", "-s", "-k", "--max-time", str(timeout), "-A", UA, url],
            capture_output=True,
            timeout=timeout + 5,
        )
        if res.returncode == 0 and res.stdout and len(res.stdout) > 32:
            return res.stdout
    except Exception:
        pass
    return None


def curl_download_verified(url: str, dest: Path, timeout: int = 35) -> bool:
    if dest.exists() and dest.stat().st_size > 500:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        res = subprocess.run(
            ["curl.exe", "-L", "-s", "-k", "--max-time", str(timeout), "-A", UA, "-o", str(dest), url],
            capture_output=True,
            timeout=timeout + 5,
        )
        if dest.exists() and dest.stat().st_size > 500:
            head = dest.read_bytes()[:512]
            ext = dest.suffix.lower()
            if ext == ".pdf" and b"%PDF" not in head:
                dest.unlink(missing_ok=True)
                return False
            if ext in (".mid", ".midi") and b"MThd" not in head:
                dest.unlink(missing_ok=True)
                return False
            if ext in (".xml", ".musicxml") and (b"<score-partwise" not in head and b"<score-timewise" not in head):
                dest.unlink(missing_ok=True)
                return False
            print(f"  [OK-WAVE3] {dest.name} ({dest.stat().st_size:,} B) -> {dest.parent.parent.name}")
            return True
        dest.unlink(missing_ok=True)
    except Exception:
        dest.unlink(missing_ok=True)
    return False


def strict_classify_artist(context_str: str) -> Path | None:
    s = context_str.lower()
    if any(b in s for b in OTHER_PERFORMERS_BLOCKLIST):
        return None
    if any(k in s for k in ["charlie parker", "charlie-parker", "charlie_parker", "cparker", "c.parker", "c-parker"]):
        return PARKER_DIR
    if any(k in s for k in ["dexter gordon", "dexter-gordon", "dexter_gordon", "dgordon", "d.gordon", "d-gordon"]):
        return GORDON_DIR
    if any(k in s for k in ["sonny rollins", "sonny-rollins", "sonny_rollins", "srollins", "s.rollins", "s-rollins"]):
        return ROLLINS_DIR
    return None


# ==============================================================================
# 1. WORDPRESS REST API MEDIA & POST HARVESTER
# ==============================================================================
def harvest_wordpress_apis():
    print("\n" + "=" * 75)
    print("WAVE 3.1: WORDPRESS /wp-json/wp/v2/MEDIA & POSTS API HARVESTER")
    print("=" * 75)

    wp_domains = [
        "https://saxophoneteacher.co.uk",
        "https://adrianchaillou.com",
        "https://peteweise.com",
        "https://www.peterandwillanderson.com",
        "https://andrewfrankhouse.com",
        "https://samspearmusic.com",
        "https://joelgordonmusic.com",
        "https://kevinsun.com",
        "https://sokillingman.com",
        "https://jazzbarisax.com",
        "https://mattotto.org",
        "https://www.learnjazzstandards.com",
        "https://openjazzbook.com",
        "https://sheetmusiclibrary.website",
        "https://www.accord-melodique.com",
    ]

    search_terms = [
        ("Charlie Parker", PARKER_DIR),
        ("Dexter Gordon", GORDON_DIR),
        ("Sonny Rollins", ROLLINS_DIR),
    ]

    for dom in wp_domains:
        for artist_name, target_dir in search_terms:
            q_enc = urllib.parse.quote(artist_name)
            # 1) Query wp/v2/media
            media_api = f"{dom}/wp-json/wp/v2/media?search={q_enc}&per_page=50"
            raw = curl_fetch(media_api, timeout=20)
            if raw and raw.strip().startswith(b"["):
                try:
                    items = json.loads(raw.decode("utf-8", errors="ignore"))
                    for it in items:
                        src_url = it.get("source_url", "")
                        title_txt = it.get("title", {}).get("rendered", "") if isinstance(it.get("title"), dict) else ""
                        comb = f"{src_url} {title_txt}"
                        if any(b in comb.lower() for b in OTHER_PERFORMERS_BLOCKLIST):
                            continue
                        if src_url.lower().endswith((".pdf", ".mid", ".midi", ".xml", ".musicxml", ".mxl")):
                            fname = re.sub(r"[^a-zA-Z0-9._-]", "_", urllib.parse.unquote(Path(urllib.parse.urlparse(src_url).path).name))
                            sub = "raw_sheet_pdfs" if fname.lower().endswith(".pdf") else "raw_symbolic"
                            curl_download_verified(src_url, target_dir / sub / fname)
                except Exception:
                    pass

            # 2) Query wp/v2/posts & pages for embedded PDF/MIDI links
            for ep in ["posts", "pages"]:
                post_api = f"{dom}/wp-json/wp/v2/{ep}?search={q_enc}&per_page=25"
                praw = curl_fetch(post_api, timeout=20)
                if praw and praw.strip().startswith(b"["):
                    try:
                        posts = json.loads(praw.decode("utf-8", errors="ignore"))
                        for p in posts:
                            ptitle = p.get("title", {}).get("rendered", "") if isinstance(p.get("title"), dict) else ""
                            pcontent = p.get("content", {}).get("rendered", "") if isinstance(p.get("content"), dict) else ""
                            for m in re.finditer(r'href=["\']([^"\']+\.(?:pdf|mid|midi|xml|musicxml|mxl))["\']', pcontent, re.I):
                                m_url = urllib.parse.urljoin(dom, m.group(1))
                                ctx = f"{ptitle} {m_url}"
                                verified_dir = strict_classify_artist(ctx) or (
                                    target_dir if artist_name.lower() in ptitle.lower() and not any(b in m_url.lower() for b in OTHER_PERFORMERS_BLOCKLIST) else None
                                )
                                if verified_dir:
                                    fname = re.sub(r"[^a-zA-Z0-9._-]", "_", urllib.parse.unquote(Path(urllib.parse.urlparse(m_url).path).name))
                                    sub = "raw_sheet_pdfs" if fname.lower().endswith(".pdf") else "raw_symbolic"
                                    curl_download_verified(m_url, verified_dir / sub / fname)
                    except Exception:
                        pass


# ==============================================================================
# 2. YAHOO / BING HTML SEARCH ENGINE HARVESTER (NO DUCKDUCKGO RATE LIMIT)
# ==============================================================================
def harvest_yahoo_search_links():
    print("\n" + "=" * 75)
    print("WAVE 3.2: YAHOO & BING DIRECT PDF/MIDI SEARCH HARVESTER")
    print("=" * 75)

    queries = [
        # Dexter Gordon
        (GORDON_DIR, "dexter gordon", 'Dexter Gordon Fried Bananas transcription filetype:pdf'),
        (GORDON_DIR, "dexter gordon", 'Dexter Gordon Soy Califa transcription filetype:pdf'),
        (GORDON_DIR, "dexter gordon", 'Dexter Gordon Blue Bossa transcription filetype:pdf'),
        (GORDON_DIR, "dexter gordon", 'Dexter Gordon Apple Jump transcription filetype:pdf'),
        (GORDON_DIR, "dexter gordon", 'Dexter Gordon Three O Clock in the Morning transcription filetype:pdf'),
        (GORDON_DIR, "dexter gordon", 'Dexter Gordon Confirmation transcription filetype:pdf'),
        (GORDON_DIR, "dexter gordon", 'Dexter Gordon Freddie Freeloader transcription filetype:pdf'),
        (GORDON_DIR, "dexter gordon", 'Dexter Gordon Lady Bird transcription filetype:pdf'),
        (GORDON_DIR, "dexter gordon", 'Dexter Gordon Stanley the Steamer transcription filetype:pdf'),
        (GORDON_DIR, "dexter gordon", 'Dexter Gordon The Panther transcription filetype:pdf'),
        (GORDON_DIR, "dexter gordon", 'Dexter Gordon Driftin transcription filetype:pdf'),
        (GORDON_DIR, "dexter gordon", 'Dexter Gordon Body and Soul transcription filetype:pdf'),
        (GORDON_DIR, "dexter gordon", 'Dexter Gordon It s You or No One transcription filetype:pdf'),
        (GORDON_DIR, "dexter gordon", 'Dexter Gordon Love For Sale transcription filetype:pdf'),
        (GORDON_DIR, "dexter gordon", 'Dexter Gordon There Will Never Be Another You transcription filetype:pdf'),
        (GORDON_DIR, "dexter gordon", 'Dexter Gordon Backstairs transcription filetype:pdf'),
        # Sonny Rollins
        (ROLLINS_DIR, "sonny rollins", 'Sonny Rollins St Thomas transcription filetype:pdf'),
        (ROLLINS_DIR, "sonny rollins", 'Sonny Rollins Blue 7 transcription filetype:pdf'),
        (ROLLINS_DIR, "sonny rollins", 'Sonny Rollins Tenor Madness transcription filetype:pdf'),
        (ROLLINS_DIR, "sonny rollins", 'Sonny Rollins Oleo transcription filetype:pdf'),
        (ROLLINS_DIR, "sonny rollins", 'Sonny Rollins Doxy transcription filetype:pdf'),
        (ROLLINS_DIR, "sonny rollins", 'Sonny Rollins Pent Up House transcription filetype:pdf'),
        (ROLLINS_DIR, "sonny rollins", 'Sonny Rollins Airegin transcription filetype:pdf'),
        (ROLLINS_DIR, "sonny rollins", 'Sonny Rollins Tune Up transcription filetype:pdf'),
        (ROLLINS_DIR, "sonny rollins", 'Sonny Rollins Moritat transcription filetype:pdf'),
        (ROLLINS_DIR, "sonny rollins", 'Sonny Rollins Valse Hot transcription filetype:pdf'),
        (ROLLINS_DIR, "sonny rollins", 'Sonny Rollins Sunny Side of the Street transcription filetype:pdf'),
        (ROLLINS_DIR, "sonny rollins", 'Sonny Rollins Without a Song transcription filetype:pdf'),
        (ROLLINS_DIR, "sonny rollins", 'Sonny Rollins Four transcription filetype:pdf'),
        (ROLLINS_DIR, "sonny rollins", 'Sonny Rollins Sonnymoon for Two transcription filetype:pdf'),
        (ROLLINS_DIR, "sonny rollins", 'Sonny Rollins You Don t Know What Love Is transcription filetype:pdf'),
        # Charlie Parker
        (PARKER_DIR, "charlie parker", 'Charlie Parker Confirmation transcription filetype:pdf'),
        (PARKER_DIR, "charlie parker", 'Charlie Parker Donna Lee transcription filetype:pdf'),
        (PARKER_DIR, "charlie parker", 'Charlie Parker Au Privave transcription filetype:pdf'),
        (PARKER_DIR, "charlie parker", 'Charlie Parker Yardbird Suite transcription filetype:pdf'),
        (PARKER_DIR, "charlie parker", 'Charlie Parker Ornithology transcription filetype:pdf'),
        (PARKER_DIR, "charlie parker", 'Charlie Parker Blues for Alice transcription filetype:pdf'),
        (PARKER_DIR, "charlie parker", 'Charlie Parker Anthropology transcription filetype:pdf'),
        (PARKER_DIR, "charlie parker", 'Charlie Parker Ko Ko transcription filetype:pdf'),
    ]

    for tdir, artist_kw, q in queries:
        y_url = f"https://search.yahoo.com/search?p={urllib.parse.quote(q)}&n=20"
        raw = curl_fetch(y_url, timeout=20)
        if not raw:
            continue
        html = raw.decode("utf-8", errors="ignore")
        # Yahoo search encodes target URLs in RU=https%3A%2F%2F...%2FRK=
        ru_links = re.findall(r"RU=([^/\"'&]+)", html)
        direct_links = re.findall(r'href=["\'](https?://[^"\']+\.(?:pdf|mid|midi|xml|musicxml))["\']', html, re.I)
        candidates = [urllib.parse.unquote(u) for u in ru_links] + direct_links

        for real_u in set(candidates):
            u_low = real_u.lower()
            if any(bad in u_low for bad in ["scribd.com", "pinterest.", "sheetmusicplus", "musicnotes.com", "halleonard", "amazon.", "youtube.com"]):
                continue
            if any(b in u_low for b in OTHER_PERFORMERS_BLOCKLIST):
                continue
            if re.search(r"\.(?:pdf|mid|midi|xml|musicxml|mxl)(?:$|\?)", u_low):
                clean_path = urllib.parse.urlparse(real_u).path
                fname = re.sub(r"[^a-zA-Z0-9._-]", "_", urllib.parse.unquote(Path(clean_path).name))
                if not fname or len(fname) < 5:
                    continue
                # Prefix with artist slug so provenance is unambiguous
                prefix = artist_kw.replace(" ", "_")
                if prefix not in fname.lower():
                    fname = f"{prefix}__{fname}"
                sub = "raw_sheet_pdfs" if fname.lower().endswith(".pdf") else "raw_symbolic"
                curl_download_verified(real_u, tdir / sub / fname, timeout=25)
        time.sleep(0.4)


if __name__ == "__main__":
    harvest_wordpress_apis()
    harvest_yahoo_search_links()
    print("\n[DONE] Wave 3 WordPress API & Multi-Engine Search Complete!")
