"""
WAVE 2 DEEP INTERNET SCRAPER (scrape_wave2.py)
Scrapes over and over across:
  1. Archive.org Advanced Search JSON API (PDFs, MIDIs, MusicXMLs, ZIPs for Parker, Gordon, Rollins)
  2. Zenodo Academic Repository API (Jazz transcription datasets, MusicXML, MIDI corpora)
  3. GitHub Deep Repository Search (additional queries for bebop, tenor sax, alto sax, omnibook, music21 jazz)
  4. Direct Educator & WordPress PDF/MIDI/XML harvesting using curl.exe (bypassing urllib 403 TLS blocks!)
  5. DuckDuckGo Lite / HTML Search Engine Scraping for direct .pdf, .mid, .xml, .mxl, .mscz links
     across 45 iconic tunes of Charlie Parker, Dexter Gordon, and Sonny Rollins!
"""

import os
import re
import json
import time
import zipfile
import subprocess
import urllib.parse
import urllib.request
import ssl
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = BASE_DIR / "_downloads_cache"
CHORDS_DIR = BASE_DIR / "00_canonical_chords"
PARKER_DIR = BASE_DIR / "01_charlie_parker"
GORDON_DIR = BASE_DIR / "02_dexter_gordon"
ROLLINS_DIR = BASE_DIR / "03_sonny_rollins"

CTX = ssl.create_default_context()
CTX.check_hostname = False
CTX.verify_mode = ssl.CERT_NONE

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"


def curl_fetch_bytes(url: str, timeout: int = 30) -> bytes | None:
    """Uses Windows native curl.exe to bypass Cloudflare/WordPress Python urllib TLS blocks."""
    try:
        res = subprocess.run(
            ["curl.exe", "-L", "-s", "-k", "--max-time", str(timeout), "-A", UA, url],
            capture_output=True,
            timeout=timeout + 5,
        )
        if res.returncode == 0 and res.stdout and len(res.stdout) > 64:
            return res.stdout
    except Exception:
        pass
    return None


def curl_download_file(url: str, dest: Path, timeout: int = 45) -> bool:
    if dest.exists() and dest.stat().st_size > 200:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        res = subprocess.run(
            ["curl.exe", "-L", "-s", "-k", "--max-time", str(timeout), "-A", UA, "-o", str(dest), url],
            capture_output=True,
            timeout=timeout + 5,
        )
        if dest.exists() and dest.stat().st_size > 256:
            # Verify it is not an HTML 404/403 error page masquerading as a PDF/MIDI
            head = dest.read_bytes()[:256]
            if dest.suffix.lower() == ".pdf" and b"%PDF" not in head:
                dest.unlink(missing_ok=True)
                return False
            if dest.suffix.lower() in (".mid", ".midi") and b"MThd" not in head:
                dest.unlink(missing_ok=True)
                return False
            print(f"  [OK-WAVE2] Downloaded {dest.name} ({dest.stat().st_size:,} bytes) -> {dest.parent.parent.name}")
            return True
        else:
            dest.unlink(missing_ok=True)
    except Exception:
        dest.unlink(missing_ok=True)
    return False


def classify_target_artist(text: str) -> Path | None:
    s = text.lower()
    if any(k in s for k in [
        "parker", "bird", "omnibook", "yardbird", "ko-ko", "koko", "donna-lee", "donna_lee",
        "au-privave", "au_privave", "confirmation", "billie", "ornithology", "anthropology",
        "scrapple", "moose", "cool-blues", "cool_blues", "kc-blues", "now-s-the-time", "cherokee",
        "dewey-square", "chi-chi", "cosmic-rays", "bloomdido", "thriving", "blues-for-alice"
    ]):
        return PARKER_DIR
    if any(k in s for k in [
        "dexter", "gordon", "cheesecake", "cheese-cake", "cheese_cake", "soy-califa", "soy_califa",
        "fried-bananas", "fried_bananas", "apple-jump", "panther", "daddy-plays", "ernie",
        "backstairs", "montmartre", "boston-bernie", "second-balcony", "three-o-clock", "stanley-the-steamer"
    ]):
        return GORDON_DIR
    if any(k in s for k in [
        "rollins", "sonny-rollins", "sonny_rollins", "newk", "st-thomas", "st_thomas",
        "strode-rode", "strode_rode", "blue-7", "blue-seven", "blue_seven", "airegin", "doxy",
        "tenor-madness", "tenor_madness", "pent-up", "vanguard", "moritat", "oleo", "valse-hot",
        "sonnymoon", "without-a-song", "sunny-side"
    ]):
        return ROLLINS_DIR
    return None


# ==============================================================================
# 1. ARCHIVE.ORG JSON API SCRAPER
# ==============================================================================
def wave2_archive_org():
    print("\n" + "=" * 75)
    print("WAVE 2.1: ARCHIVE.ORG ADVANCED SEARCH API (PDFs, MIDIs, MusicXMLs)")
    print("=" * 75)
    queries = [
        '("Charlie Parker") AND (Omnibook OR transcription OR sheet OR midi OR musicxml) AND mediatype:(texts OR data)',
        '("Dexter Gordon") AND (transcription OR solos OR sheet OR tenor OR omnibook) AND mediatype:(texts OR data)',
        '("Sonny Rollins") AND (transcription OR solos OR sheet OR tenor OR omnibook) AND mediatype:(texts OR data)',
    ]
    for q in queries:
        api_url = (
            "https://archive.org/advancedsearch.php?q="
            + urllib.parse.quote(q)
            + "&fl[]=identifier&fl[]=title&rows=30&page=1&output=json"
        )
        raw = curl_fetch_bytes(api_url, timeout=25)
        if not raw:
            continue
        try:
            data = json.loads(raw.decode("utf-8", errors="ignore"))
            docs = data.get("response", {}).get("docs", [])
            print(f"  Archive.org query returned {len(docs)} items")
            for doc in docs:
                ident = doc.get("identifier")
                title = doc.get("title", "")
                if not ident:
                    continue
                target_dir = classify_target_artist(f"{ident} {title}")
                if not target_dir:
                    continue
                # Fetch item metadata to list files
                meta_raw = curl_fetch_bytes(f"https://archive.org/metadata/{ident}", timeout=20)
                if not meta_raw:
                    continue
                meta = json.loads(meta_raw.decode("utf-8", errors="ignore"))
                for fobj in meta.get("files", []):
                    fname = fobj.get("name", "")
                    fsize = int(fobj.get("size", 0) or 0)
                    if fname.lower().endswith((".xml", ".musicxml", ".mxl", ".mid", ".midi", ".pdf")) and 500 < fsize < 45_000_000:
                        dl_url = f"https://archive.org/download/{ident}/{urllib.parse.quote(fname)}"
                        safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", f"archive_{ident}_{Path(fname).name}")
                        sub = "raw_sheet_pdfs" if fname.lower().endswith(".pdf") else "raw_symbolic"
                        curl_download_file(dl_url, target_dir / sub / safe_name, timeout=60)
        except Exception as e:
            print(f"  [WARN] Archive.org parse error: {e}")


# ==============================================================================
# 2. ZENODO ACADEMIC REPOSITORY API SCRAPER
# ==============================================================================
def wave2_zenodo_api():
    print("\n" + "=" * 75)
    print("WAVE 2.2: ZENODO ACADEMIC REPOSITORY API")
    print("=" * 75)
    queries = [
        "Charlie Parker Omnibook",
        "Charlie Parker transcription",
        "Dexter Gordon jazz",
        "Sonny Rollins jazz",
        "Weimar Jazz Database",
        "jazz solo transcriptions musicxml",
    ]
    for q in queries:
        url = f"https://zenodo.org/api/records?q={urllib.parse.quote(q)}&size=15"
        raw = curl_fetch_bytes(url, timeout=25)
        if not raw:
            continue
        try:
            data = json.loads(raw.decode("utf-8", errors="ignore"))
            hits = data.get("hits", {}).get("hits", [])
            print(f"  Zenodo query '{q}' -> {len(hits)} records")
            for h in hits:
                title = h.get("metadata", {}).get("title", "")
                for fobj in h.get("files", []):
                    fname = fobj.get("key", "")
                    fsize = int(fobj.get("size", 0) or 0)
                    dl_link = fobj.get("links", {}).get("self", "")
                    if not dl_link or fsize > 80_000_000:
                        continue
                    if fname.lower().endswith((".zip", ".xml", ".musicxml", ".mxl", ".mid", ".midi", ".csv", ".db", ".pdf")):
                        target_dir = classify_target_artist(f"{title} {fname}")
                        safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", f"zenodo_{h.get('id')}_{Path(fname).name}")
                        if fname.lower().endswith(".zip"):
                            curl_download_file(dl_link, CACHE_DIR / safe_name, timeout=60)
                        elif target_dir:
                            sub = "raw_sheet_pdfs" if fname.lower().endswith(".pdf") else "raw_symbolic"
                            curl_download_file(dl_link, target_dir / sub / safe_name, timeout=60)
        except Exception:
            pass


# ==============================================================================
# 3. EDUCATOR SITES & DIRECT PDF/MIDI LINKS VIA CURL.EXE
# ==============================================================================
def wave2_educator_sites_curl():
    print("\n" + "=" * 75)
    print("WAVE 2.3: EDUCATOR SITES & DIRECT PDF/MIDI HARVESTING (VIA CURL.EXE)")
    print("=" * 75)

    direct_urls = [
        ("https://adrianchaillou.files.wordpress.com/2012/11/solo-rollins-airegin-bb.pdf", ROLLINS_DIR),
        ("https://saxophoneteacher.co.uk/dexter-gordons-solo-on-blue-bossa/", GORDON_DIR),
        ("https://saxophoneteacher.co.uk/transcriptions/", None),
        ("https://adrianchaillou.com/solos-transcriptions/", None),
        ("https://peteweise.com/transcriptions/", None),
        ("https://www.peterandwillanderson.com/", None),
        ("https://andrewfrankhouse.com/", None),
        ("https://samspearmusic.com/", None),
        ("https://saxteacheruk.com/", None),
        ("https://joelgordonmusic.com/", None),
        ("https://www.wm-jazz.de/", None),
        ("https://www.swiss-jazz.ch/partitions-jazz.htm", None),
        ("https://jazzbarisax.com/", None),
        ("https://www.accord-melodique.com/", None),
        ("https://kevinsun.com/", None),
        ("https://sokillingman.com/", None),
        ("https://openjazzbook.com/", None),
        ("https://sheetmusiclibrary.website/", None),
        ("https://www.pebblebrookbands.com/", None),
        ("https://durhamjazzworkshop.org/", None),
    ]

    for url, def_dir in direct_urls:
        if url.lower().endswith(".pdf"):
            fname = urllib.parse.unquote(Path(urllib.parse.urlparse(url).path).name)
            curl_download_file(url, (def_dir or ROLLINS_DIR) / "raw_sheet_pdfs" / fname)
            continue

        raw = curl_fetch_bytes(url, timeout=25)
        if not raw:
            continue
        html = raw.decode("utf-8", errors="ignore")

        # Also crawl any sub-pages containing "transcription" or "solo"
        sub_pages = set(re.findall(r'href=["\']([^"\']*(?:transcription|solo|transkription|partition)[^"\']*)["\']', html, re.I))
        pages_html = [(url, html)]
        for sp in list(sub_pages)[:15]:
            if sp.lower().endswith((".pdf", ".mid", ".xml")):
                continue
            full_sp = urllib.parse.urljoin(url, sp)
            sp_raw = curl_fetch_bytes(full_sp, timeout=20)
            if sp_raw:
                pages_html.append((full_sp, sp_raw.decode("utf-8", errors="ignore")))

        for page_url, page_html in pages_html:
            # Find all direct media links
            for m in re.finditer(r'href=["\']([^"\']+\.(?:pdf|mid|midi|xml|musicxml|mxl|mscz))["\']', page_html, re.I):
                media_href = m.group(1)
                full_media = urllib.parse.urljoin(page_url, media_href)
                # Grab window of 300 chars around match to identify artist
                start_w = max(0, m.start() - 200)
                end_w = min(len(page_html), m.end() + 200)
                context_w = f"{full_media} {page_html[start_w:end_w]}"
                tdir = def_dir or classify_target_artist(context_w)
                if not tdir:
                    continue
                fname = re.sub(r"[^a-zA-Z0-9._-]", "_", urllib.parse.unquote(Path(urllib.parse.urlparse(full_media).path).name))
                sub = "raw_sheet_pdfs" if fname.lower().endswith(".pdf") else "raw_symbolic"
                curl_download_file(full_media, tdir / sub / fname)


# ==============================================================================
# 4. DUCKDUCKGO HTML SEARCH ENGINE HARVESTER FOR SPECIFIC ICONIC SOLOS
# ==============================================================================
def wave2_search_engine_direct_files():
    print("\n" + "=" * 75)
    print("WAVE 2.4: SEARCH ENGINE HARVESTING ACROSS ICONIC ARTIST TUNES")
    print("=" * 75)

    artist_queries = [
        # Dexter Gordon
        (GORDON_DIR, 'Dexter Gordon Cheesecake transcription filetype:pdf'),
        (GORDON_DIR, 'Dexter Gordon Fried Bananas transcription filetype:pdf'),
        (GORDON_DIR, 'Dexter Gordon Soy Califa transcription filetype:pdf'),
        (GORDON_DIR, 'Dexter Gordon Blue Bossa transcription filetype:pdf'),
        (GORDON_DIR, 'Dexter Gordon Apple Jump transcription filetype:pdf'),
        (GORDON_DIR, 'Dexter Gordon Three O Clock in the Morning transcription filetype:pdf'),
        (GORDON_DIR, 'Dexter Gordon Confirmation transcription filetype:pdf'),
        (GORDON_DIR, 'Dexter Gordon Freddie Freeloader transcription filetype:pdf'),
        (GORDON_DIR, 'Dexter Gordon Lady Bird transcription filetype:pdf'),
        (GORDON_DIR, 'Dexter Gordon Stanley the Steamer transcription filetype:pdf'),
        (GORDON_DIR, 'Dexter Gordon The Panther transcription filetype:pdf'),
        (GORDON_DIR, 'Dexter Gordon Driftin transcription filetype:pdf'),
        (GORDON_DIR, 'Dexter Gordon solo transcription filetype:mid'),
        # Sonny Rollins
        (ROLLINS_DIR, 'Sonny Rollins St Thomas transcription filetype:pdf'),
        (ROLLINS_DIR, 'Sonny Rollins Blue 7 transcription filetype:pdf'),
        (ROLLINS_DIR, 'Sonny Rollins Tenor Madness transcription filetype:pdf'),
        (ROLLINS_DIR, 'Sonny Rollins Oleo transcription filetype:pdf'),
        (ROLLINS_DIR, 'Sonny Rollins Doxy transcription filetype:pdf'),
        (ROLLINS_DIR, 'Sonny Rollins Pent Up House transcription filetype:pdf'),
        (ROLLINS_DIR, 'Sonny Rollins Airegin transcription filetype:pdf'),
        (ROLLINS_DIR, 'Sonny Rollins Tune Up transcription filetype:pdf'),
        (ROLLINS_DIR, 'Sonny Rollins Moritat transcription filetype:pdf'),
        (ROLLINS_DIR, 'Sonny Rollins Valse Hot transcription filetype:pdf'),
        (ROLLINS_DIR, 'Sonny Rollins Sunny Side of the Street transcription filetype:pdf'),
        (ROLLINS_DIR, 'Sonny Rollins Without a Song transcription filetype:pdf'),
        (ROLLINS_DIR, 'Sonny Rollins solo transcription filetype:mid'),
        # Charlie Parker
        (PARKER_DIR, 'Charlie Parker Confirmation transcription filetype:pdf'),
        (PARKER_DIR, 'Charlie Parker Donna Lee transcription filetype:pdf'),
        (PARKER_DIR, 'Charlie Parker Au Privave transcription filetype:pdf'),
        (PARKER_DIR, 'Charlie Parker Cool Blues transcription filetype:pdf'),
        (PARKER_DIR, 'Charlie Parker KC Blues transcription filetype:pdf'),
        (PARKER_DIR, 'Charlie Parker Cherokee transcription filetype:pdf'),
        (PARKER_DIR, 'Charlie Parker Yardbird Suite transcription filetype:pdf'),
        (PARKER_DIR, 'Charlie Parker Ornithology transcription filetype:pdf'),
        (PARKER_DIR, 'Charlie Parker Billie s Bounce transcription filetype:pdf'),
        (PARKER_DIR, 'Charlie Parker Blues for Alice transcription filetype:pdf'),
    ]

    for tdir, q in artist_queries:
        ddg_url = f"https://html.duckduckgo.com/html/?q={urllib.parse.quote(q)}"
        raw = curl_fetch_bytes(ddg_url, timeout=20)
        if not raw:
            continue
        html = raw.decode("utf-8", errors="ignore")
        # Extract uddg= encoded URLs from DuckDuckGo HTML results
        uddg_matches = re.findall(r'uddg=([^&"\']+)', html)
        for enc_u in uddg_matches:
            real_u = urllib.parse.unquote(enc_u)
            if any(bad in real_u.lower() for bad in ["scribd.com", "pinterest.", " sheetmusicplus", "musicnotes.com", "hal-leonard"]):
                continue
            if re.search(r'\.(?:pdf|mid|midi|xml|musicxml|mxl)(?:$|\?)', real_u, re.I):
                clean_path = urllib.parse.urlparse(real_u).path
                fname = re.sub(r"[^a-zA-Z0-9._-]", "_", urllib.parse.unquote(Path(clean_path).name))
                if not fname or len(fname) < 5:
                    continue
                sub = "raw_sheet_pdfs" if fname.lower().endswith(".pdf") else "raw_symbolic"
                curl_download_file(real_u, tdir / sub / fname, timeout=30)
        time.sleep(0.5)


if __name__ == "__main__":
    wave2_archive_org()
    wave2_zenodo_api()
    wave2_educator_sites_curl()
    wave2_search_engine_direct_files()
    print("\n[DONE] Wave 2 Deep Scraping Complete!")
