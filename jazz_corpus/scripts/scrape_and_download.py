"""
Exhaustive Multi-Pass Jazz Transcription Scraper & Corpus Downloader
Targets:
  00_canonical_chords/ (iReal Pro 1,400+ standards, Jazz Harmony Treebank, Real Book lead sheets)
  01_charlie_parker/   (Weimar Jazz DB, LORIA Omnibook 50 MusicXMLs, GitHub repos, MIDI/PDF archives)
  02_dexter_gordon/    (Weimar Jazz DB, GitHub repos, Educator PDF/MIDI/XML transcription archives)
  03_sonny_rollins/    (Weimar Jazz DB, GitHub repos, Educator PDF/MIDI/XML transcription archives)
"""

import os
import re
import sys
import json
import time
import zipfile
import sqlite3
import urllib.request
import urllib.parse
import urllib.error
import ssl
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
CHORDS_DIR = BASE_DIR / "00_canonical_chords"
PARKER_DIR = BASE_DIR / "01_charlie_parker"
GORDON_DIR = BASE_DIR / "02_dexter_gordon"
ROLLINS_DIR = BASE_DIR / "03_sonny_rollins"
CACHE_DIR = BASE_DIR / "_downloads_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

CTX = ssl.create_default_context()
CTX.check_hostname = False
CTX.verify_mode = ssl.CERT_NONE

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
}


def fetch_bytes(url: str, timeout: int = 30) -> bytes | None:
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=timeout, context=CTX) as resp:
            return resp.read()
    except Exception as e:
        print(f"  [WARN] Failed to fetch {url}: {e}")
        return None


def download_file(url: str, dest: Path, timeout: int = 45) -> bool:
    if dest.exists() and dest.stat().st_size > 100:
        print(f"  [SKIP] Already exists: {dest.name} ({dest.stat().st_size} bytes)")
        return True
    data = fetch_bytes(url, timeout=timeout)
    if data and len(data) > 64:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        print(f"  [OK] Downloaded {dest.name} ({len(data):,} bytes)")
        return True
    return False


# ==============================================================================
# PASS 1: WEIMAR JAZZ DATABASE (wjazzd.db + MIDI & CSV Archives)
# ==============================================================================
def pass1_weimar_jazz_database():
    print("\n" + "=" * 75)
    print("PASS 1: WEIMAR JAZZ DATABASE (WJazzD SQLite + Unquantized MIDIs + CSVs)")
    print("=" * 75)
    db_path = CACHE_DIR / "wjazzd.db"
    db_urls = [
        "https://jazzomat.hfm-weimar.de/download/downloads/wjazzd.db",
        "http://jazzomat.hfm-weimar.de/download/downloads/wjazzd.db",
    ]
    for u in db_urls:
        if download_file(u, db_path, timeout=90):
            break

    # Scrape jazzomat download page for any additional zip files (MIDIs, CSVs, Sonic Visualiser)
    dl_html = fetch_bytes("https://jazzomat.hfm-weimar.de/download/download.html")
    if dl_html:
        text = dl_html.decode("utf-8", errors="ignore")
        links = re.findall(r'href=["\']([^"\']+\.(?:zip|db|csv|mid))["\']', text, re.I)
        for link in set(links):
            full_url = urllib.parse.urljoin("https://jazzomat.hfm-weimar.de/download/download.html", link)
            fname = Path(urllib.parse.urlparse(full_url).path).name
            download_file(full_url, CACHE_DIR / f"weimar_{fname}", timeout=90)


# ==============================================================================
# PASS 2: LORIA CHARLIE PARKER OMNIBOOK MUSICXML COLLECTION (50+ Solos)
# ==============================================================================
def pass2_loria_omnibook():
    print("\n" + "=" * 75)
    print("PASS 2: LORIA CHARLIE PARKER OMNIBOOK MUSICXML ARCHIVE")
    print("=" * 75)
    base_urls = [
        "https://homepages.loria.fr/evincent/omnibook/",
        "http://homepages.loria.fr/evincent/omnibook/",
    ]
    index_bytes = None
    active_base = base_urls[0]
    for b in base_urls:
        index_bytes = fetch_bytes(b)
        if index_bytes:
            active_base = b
            break

    if not index_bytes:
        print("  [WARN] Could not reach LORIA omnibook index directly.")
        return

    html = index_bytes.decode("utf-8", errors="ignore")
    links = re.findall(r'href=["\']([^"\']+\.(?:xml|musicxml|mxl|mid|zip|txt))["\']', html, re.I)
    print(f"  Found {len(links)} files on LORIA Omnibook server.")
    for link in sorted(set(links)):
        full_url = urllib.parse.urljoin(active_base, link)
        fname = urllib.parse.unquote(Path(urllib.parse.urlparse(full_url).path).name)
        dest = PARKER_DIR / "raw_symbolic" / f"loria_omnibook_{fname}"
        download_file(full_url, dest)


# ==============================================================================
# PASS 3: CANONICAL CHORD PROGRESSIONS (iReal Pro 1,400+ Standards & Treebanks)
# ==============================================================================
def pass3_canonical_chord_progressions():
    print("\n" + "=" * 75)
    print("PASS 3: CANONICAL CHORD PROGRESSIONS (iReal Pro & Jazz Harmony Treebank)")
    print("=" * 75)
    repos = [
        ("mikeoliphant", "JazzStandards", "master", CHORDS_DIR / "irealpro_jazz_standards" / "mikeoliphant_JazzStandards.zip"),
        ("DCMLab", "JazzHarmonyTreebank", "master", CHORDS_DIR / "realbook_leadsheets" / "DCMLab_JazzHarmonyTreebank.zip"),
        ("infojunkie", "ireal-musicxml", "main", CHORDS_DIR / "irealpro_jazz_standards" / "infojunkie_ireal_musicxml.zip"),
        ("00sapo", "OpenEWLD", "master", CHORDS_DIR / "realbook_leadsheets" / "00sapo_OpenEWLD.zip"),
    ]
    for owner, repo, branch, dest_zip in repos:
        for br in [branch, "main", "master"]:
            url = f"https://codeload.github.com/{owner}/{repo}/zip/refs/heads/{br}"
            if download_file(url, dest_zip, timeout=90):
                try:
                    extract_dir = dest_zip.parent / f"{owner}_{repo}"
                    with zipfile.ZipFile(dest_zip, "r") as zf:
                        zf.extractall(extract_dir)
                    print(f"  [EXTRACTED] {owner}/{repo} -> {extract_dir.name}")
                except Exception as e:
                    print(f"  [WARN] Zip extract error on {dest_zip}: {e}")
                break


# ==============================================================================
# PASS 4: GITHUB JAZZ & ARTIST REPOSITORIES
# ==============================================================================
def pass4_github_jazz_repos():
    print("\n" + "=" * 75)
    print("PASS 4: GITHUB JAZZ TRANSCRIPTION & SYMBOLIC REPOSITORIES")
    print("=" * 75)
    known_repos = [
        ("code91", "parker-timeseries"),
        ("albertojulian", "gen-jazz-rhythm"),
        ("jazzomat", "raw_data"),
        ("xavriley", "hf_midi_transcription"),
        ("aim-qmul", "SaxTranscriptionPipeline"),
        ("slSeanWU", "jazz_transformer"),
        ("mtc20", "Charlie-Parker-Markov-Chain"),
    ]

    # Query GitHub Search API for additional repositories
    search_queries = [
        "charlie parker omnibook",
        "charlie parker midi",
        "charlie parker musicxml",
        "dexter gordon",
        "sonny rollins",
        "weimar jazz database",
        "jazz solo transcriptions",
        "jazz transcriptions musicxml",
        "bebop midi",
    ]

    discovered_repos = list(known_repos)
    for q in search_queries:
        api_url = f"https://api.github.com/search/repositories?q={urllib.parse.quote(q)}&per_page=15"
        raw = fetch_bytes(api_url, timeout=20)
        if raw:
            try:
                data = json.loads(raw.decode("utf-8", errors="ignore"))
                for item in data.get("items", []):
                    full_name = item.get("full_name", "")
                    size_kb = int(item.get("size", 0) or 0)
                    # Skip giant >250MB audio repos so we only pull symbolic/sheet repos fast
                    if "/" in full_name and size_kb < 250000:
                        owner, repo = full_name.split("/", 1)
                        if (owner, repo) not in discovered_repos:
                            discovered_repos.append((owner, repo))
            except Exception:
                pass
        time.sleep(0.8)

    print(f"  Total GitHub repositories queued for download: {len(discovered_repos)}")
    gh_cache = CACHE_DIR / "github_repos"
    gh_cache.mkdir(parents=True, exist_ok=True)

    for owner, repo in discovered_repos:
        dest_zip = gh_cache / f"{owner}__{repo}.zip"
        if not dest_zip.exists():
            for br in ["main", "master"]:
                url = f"https://codeload.github.com/{owner}/{repo}/zip/refs/heads/{br}"
                if download_file(url, dest_zip, timeout=60):
                    break


# ==============================================================================
# PASS 5: EDUCATOR SITES, BUSHGRAFTS MIDI, & DIRECT WEB PDF/MIDI/XML HARVESTING
# ==============================================================================
def classify_artist_from_url_or_text(s: str) -> Path | None:
    s_low = s.lower()
    if any(k in s_low for k in [
        "parker", "bird", "omnibook", "yardbird", "ko-ko", "koko", "donna-lee", "donna_lee",
        "au-privave", "au_privave", "confirmation", "billie", "ornithology", "anthropology",
        "scrapple", "moose", "cool-blues", "cool_blues", "kc-blues", "now-s-the-time", "cherokee",
        "dewey-square", "chi-chi", "cosmic-rays", "kim", "segment", "bloomdido", "thriving"
    ]):
        return PARKER_DIR
    if any(k in s_low for k in [
        "dexter", "gordon", "cheesecake", "cheese-cake", "cheese_cake", "soy-califa", "soy_califa",
        "fried-bananas", "fried_bananas", "apple-jump", "ltd", "panther", "daddy-plays", "ernie",
        "backstairs", "montmartre", "blue-bossa-dexter", "dexter-gordon"
    ]):
        return GORDON_DIR
    if any(k in s_low for k in [
        "rollins", "sonny-rollins", "sonny_rollins", "newk", "st-thomas", "st_thomas",
        "strode-rode", "strode_rode", "blue-7", "blue-seven", "blue_seven", "airegin", "doxy",
        "tenor-madness", "tenor_madness", "pent-up", "vanguard", "moritat", "oler", "oleo", "playin-in-the-yard"
    ]):
        return ROLLINS_DIR
    return None


def pass5_web_transcription_sites():
    print("\n" + "=" * 75)
    print("PASS 5: EDUCATOR SITES & WEB PDF / MIDI / XML HARVESTING")
    print("=" * 75)

    pages_to_crawl = [
        ("https://saxophoneteacher.co.uk/dexter-gordons-solo-on-blue-bossa/", GORDON_DIR),
        ("https://saxophoneteacher.co.uk/transcriptions/", None),
        ("https://adrianchaillou.com/solos-transcriptions/", None),
        ("https://adrianchaillou.files.wordpress.com/2012/11/solo-rollins-airegin-bb.pdf", ROLLINS_DIR),
        ("https://peteweise.com/transcription-strode-rode-sonny-rollins/", ROLLINS_DIR),
        ("https://peteweise.com/transcriptions/", None),
        ("https://www.peterandwillanderson.com/transcriptions/", None),
        ("https://andrewfrankhouse.com/transcriptions/", None),
        ("https://samspearmusic.com/transcriptions/", None),
        ("https://saxteacheruk.com/free-transcriptions", None),
        ("https://saxteacheruk.com/", None),
        ("http://www.bushgrafts.com/jazz/midi.htm", None),
        ("https://joelgordonmusic.com/transcriptions/", None),
        ("https://claymoore.com/transcriptions.html", None),
        ("https://www.wm-jazz.de/transkriptionen/", None),
        ("https://www.swiss-jazz.ch/partitions-jazz.htm", None),
        ("https://jazzbarisax.com/free-transcriptions/", None),
        ("https://www.accord-melodique.com/transcriptions/", None),
    ]

    for url, default_artist_dir in pages_to_crawl:
        if url.lower().endswith(".pdf"):
            target_dir = default_artist_dir or classify_artist_from_url_or_text(url)
            if target_dir:
                fname = urllib.parse.unquote(Path(urllib.parse.urlparse(url).path).name)
                download_file(url, target_dir / "raw_sheet_pdfs" / fname)
            continue

        raw = fetch_bytes(url, timeout=25)
        if not raw:
            continue
        html = raw.decode("utf-8", errors="ignore")
        # Extract anchor tags with surrounding text context so we can identify artist names even if filename is generic
        for anchor in re.finditer(r'<a\s+[^>]*href=["\']([^"\']+\.(?:pdf|mid|midi|xml|musicxml|mxl|mscz))["\'][^>]*>(.*?)</a>', html, re.I | re.S):
            href, anchor_text = anchor.group(1), re.sub(r"<[^>]+>", " ", anchor.group(2))
            full_url = urllib.parse.urljoin(url, href)
            context_str = f"{full_url} {anchor_text}"
            target_dir = default_artist_dir or classify_artist_from_url_or_text(context_str)
            if not target_dir:
                continue
            fname = re.sub(r'[^a-zA-Z0-9._-]', '_', urllib.parse.unquote(Path(urllib.parse.urlparse(full_url).path).name))
            ext = Path(fname).suffix.lower()
            sub = "raw_sheet_pdfs" if ext == ".pdf" else "raw_symbolic"
            download_file(full_url, target_dir / sub / fname)


if __name__ == "__main__":
    pass1_weimar_jazz_database()
    pass2_loria_omnibook()
    pass3_canonical_chord_progressions()
    pass4_github_jazz_repos()
    pass5_web_transcription_sites()
    print("\n[DONE] Multi-pass download phase complete.")
