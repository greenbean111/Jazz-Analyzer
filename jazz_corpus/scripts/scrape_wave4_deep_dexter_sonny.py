"""
Deep Scrape Wave 4C — MindForMusic, Swiss-Jazz, WM-Jazz & Grounding Redirects
(scrape_wave4_deep_dexter_sonny.py)
"""

import re
import json
import urllib.parse
import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PARKER_DIR = BASE_DIR / "01_charlie_parker"
GORDON_DIR = BASE_DIR / "02_dexter_gordon"
ROLLINS_DIR = BASE_DIR / "03_sonny_rollins"

NEW_TARGETS = [
    # MindForMusic Dexter Gordon, Sonny Rollins, Charlie Parker
    (GORDON_DIR, "Dexter_Gordon_Boston_Bernie_MFM1.pdf", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHL3eNR1TUcg4PfSkg6iRZAGLdLaPMZak4SOTSATRaUrPQKMzdOqQq0E4AwTRbPvzglBKm1SWbeyoUorbUxaIyJ71nMWPPHMD4HnT690NiqseUl9scEzcANrwTAV5XIiMFSlGk_8lAYKmQHfDDs0SMgmxLKB2CniUm-BUZm7OiEl1H-b_2K0kAVQP10wJFrxqPDUNH-yiSxdBd-FdTrvDZpUo3yEArdP-5A_YY="),
    (GORDON_DIR, "Dexter_Gordon_Boston_Bernie_MFM2.pdf", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHYEu8z-rpNoIDjbtRuWfOPuzX-OwKNuXpb7ogDpos_rezTdnx7xc7IPQQmHLD50-wjL9rJJdsEIZLV2KEcLNR4qmj7T8BSq5Uj5GzWgjjHvl1-mvMXkaFlvWKBM9sVvl_fYSIyKeo="),
    (GORDON_DIR, "Dexter_Gordon_Driftin_MFM.pdf", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGB3wJG-df7Bwnbh_cBqZKt0jdredZb9rwpCqfmmN1DEy9SkLti2AC084xQsImnfe8jcquvcoKcRFYZkWfYMod9GoRKsUIb3d-NGKh4MVVEkzF_c6BUEacLLx5WcBHBjlnIotdJp2CoQUsPh6D19oeHHPsRnmbpShsc5RoD6TaljHPZagLcUyZEDdhpU2TG"),
    (GORDON_DIR, "Dexter_Gordon_The_Jumping_Blues_MFM.pdf", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFqKQ98f52RPb85DwFRbNL8jyj52JVzB6rnYdFyFZC3CvGIeaCrQKsMO1lyjSbVNOHdAN_IEmUCBpfE8k1eNBhie9qNSvSdvb_WhtwFCggQ6putjnYl7BcuiYVBV9onAjrt6muYGBkznZ_l"),
    (GORDON_DIR, "Dexter_Gordon_I_Want_More_MFM.pdf", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGP6ZKrysyQTVeGulMzHKOrusxeRgsFKmGPmTY6q4oBzEYgIPc2Ym9igz2Ss6NcU9TqYtjgfn6KwbXPi9LEF9-QFTDQoyVB1XL8DA1Whzw-lxVSAxN64WmdhNwz58gAZRWKJoIZ"),
    (GORDON_DIR, "Dexter_Gordon_Artist_Index_MFM.pdf", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQESv4cGwyYPdwB4fvmJj9e-cYV4vt2LOlo-kC69aAIKYeoToMTqv6_dS1d5OaFjKj3WshAyF57g-ZTbN2-nMl2jkzQf0KUKs9KE04RQI9fZQz1AjAeJtZbf"),
    (ROLLINS_DIR, "Sonny_Rollins_Oleo_MFM.pdf", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHZB8e2jyK-YGatf39gwCWeNWsyYekDOXe-XfHyaWJFUXyiXOyI2Y4Yrq1CE1c0bU6yEFvPFoWqTQXpdcNkbjpcdXXfL_P6mD-tToxsEKdgaFBaNHrMI0MBd1pLe4NG"),
    (ROLLINS_DIR, "Sonny_Rollins_Way_You_Look_Tonight_MFM.pdf", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQEA0AEkmexoxhZjdqkVCykTdS9BcqZqnwiRwMfFSS1QIBLvyw7U2RSjUdldEMO49evSRcYtiOAbweUhMxcKyKoGa76W0lgTuykrAgqb8Z9VWysTdQec7fHKw-uZsidPbC_WqZK6dnpWoLyh1zBM61qRDw=="),
    (PARKER_DIR, "Charlie_Parker_Au_Privave_MFM.pdf", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFAwlYeFDSMGVAmQT6omgRQEmsd7bdCmxFwCJyVsIelfKjKLZMMqpnSE3wV0AlSJrIL0gR9HFRS8tD25Jflvc-Z1_-oiIxfgvG-ByYpQj-YEqZCiRYxa5vRl3hPWCw="),
    (PARKER_DIR, "Charlie_Parker_Dizzy_Atmosphere_MFM.pdf", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFijSnV-sPoLni55LuZYMOhvmEA4X02qoHaU7_R6ljF-aiu03jS7RAZlW4gtt4sbf47FFRrvE13QkRJ6dh_rmuqIvh6q-JEjxPvMeW4vWV0O8WPg7A9EO5aH-LCSph9fiIK7vOIxlkWP4GVYSIRSlmQ51sDx0_zzp5hj01uUAwHUeCShhHPyo0XS-XINy3yujcOqSJen05309wq_uy1"),
    # Swiss-Jazz & WM-Jazz
    (ROLLINS_DIR, "Sonny_Rollins_Airegin_SwissJazz.pdf", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGamuY_iDUNuwg_QGOFxkdObPefrj8DiUbdeKKp1JHJL5IisReooaJ9fubO6JjajbcS_9IgWsigJucyMS7RM5QV1wlxx-ocNLixsp2pnMo060WhT86drZWbTe094fHDDXB1LUHCzr9vPTrf2F2XZN13SjUgc6G71Q57EXRqDn7eVGRQ"),
    (ROLLINS_DIR, "Sonny_Rollins_Dont_Stop_The_Carnival_SwissJazz.pdf", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHEALjTqXfXJREO2fpBE_7KNIy1EocuigUv_esGLSyNOOj-tLVhYz2nCUjLUTHzUHN9F7vcsSeccDjCJ5vIwYBFXKtmUbYSjBHLHjhhOAz54lQzlSFeaezaNICTmRLFitjv9Rr7K-pEdmXv"),
    (ROLLINS_DIR, "Sonny_Rollins_Alfies_Theme_SwissJazz.pdf", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGDkvTgYr_Uk2oPLKTNAXMQD8bygYk-Bw0u6770QJIPudzbFLVzrANZ7-gNP1AtEJ3SHWdpl5zk0HtqZ8gJq4D2nKbc2wrQCOSahZfr-wLuaVxmYho9Lj6K8oe6oyjsSpx-Pj4zEIOOxJbuRslNUeXIJFI="),
    (ROLLINS_DIR, "Sonny_Rollins_Mambo_Bounce_WMJazz.pdf", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQG0Il0fRHUQD3UcxLZEiq_agNk_TBCb0-9L3rZvIJzi1BO1RBBSZK971CMbBgspZuaR8fheE7vw0yabxoZW_pAZn6BfOw8-oxzxiWJWjSahLBNkpEnGaegw1n1d_THrt_vlpC-Jt4aAtqHvq2vCw3tBFbwaK9Yk_QkVRfY-AhImVV2xcY26uXi2rDE4imYMsOj8"),
    (PARKER_DIR, "Charlie_Parker_Blues_For_Alice_SwissJazz.pdf", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHGS95mvXZPAzABn5zhCJ_t5XTL3E1ZdLzv8twFnQBEAzL7_3IygCNG5KXucnaKLn1CyhBeGdduCdLi5VLiT6Fcb32sMtISyNw5Q7o0c5m-OGt5WhoA7FChfcV9LuU3PuEtKTnnKpstLawuIQUw"),
    (PARKER_DIR, "Charlie_Parker_Billies_Bounce_SwissJazz.pdf", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHIv_A6YUG4XC7DSRIHeDYKPPRXAF0_AFa1eOvx1nDh9EmFvtlteOm_lSkiy6OduOz34nf_PjAWthiUtn_t-5LF3wyIBsuoeLL-fCjMHZF_6HWGnbM2MnDq1XSsPmtS7hHCf2M-gOoTAUBLIPkkFwc="),
    (PARKER_DIR, "Charlie_Parker_Nows_The_Time_SwissJazz.pdf", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGVp_F9SaJJR778C4qEzHnDA8QpmshgTHCzX5Kf8JU2s8j2hdJ-pkHAKEeJJYeY_vUCUVtW-ZlS1r1y1OoZUDH7eL3OmB8GEYnYcUtPZZEmF9CrXf1QcdfMacAMdXKwnNcJ3BjsR8A1U7r_VlzB"),
    (PARKER_DIR, "Charlie_Parker_Anthropology_SwissJazz.pdf", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFNSOk0q7hq28qmvEt8S5lTi8Ihld9qvg_3_KJ5OAVRA6rl7i83DbDUAjzab6zk3-heNDEukHte4dRcRYrvTf3uqNAn5isjiExUXGg3fVmwVj_AkeYH5TH7uiw="),
    (PARKER_DIR, "Charlie_Parker_Bird_Of_Paradise_A_WMJazz.pdf", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQG11lsACmGjy-2TgvTV8xS3FvUeOluRcHlVHeCG7j9ZgSqWwBUUcabzj_uRORJf36e87oAcJ06eXWni0HZ1k4D27_lnpwuh1VaOf1eYZySVh1y3qfg3VkI-OJ5md04O0rgF6H0f6AXqqJ6_rlij77za3VqMVzHRiNUdFPNCziTc-2MuWyos1TTvlMK9LmDtbM2w_gd0WMwjU6x5XeOpfXkRidPj_Mn8LshY0nNN_w=="),
    (PARKER_DIR, "Charlie_Parker_Bird_Of_Paradise_C_WMJazz.pdf", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQEUmVZD-gbm0rJVU_Y0e9V5ziPvYYHpVjTWSt7BA0LyK9k5kLS_oE7nIST8yH2zOyUVDxX7vOU2erd9Oytd7iZQSfNZ619xiJnen_-XGqosUG7Y8iL4eHH1DywkiPfUwMWGd2_IIx6UF2EC5YVSnSeVt1UoJSTH7JEjZHOS08OUpjTt4iKdajCZyg0R2OPZT6ixlkb4sE02wnPj8u__RqzJQkiHsPj5LNRAjbKpCQ=="),
    (PARKER_DIR, "Charlie_Parker_Cool_Blues_WMJazz.pdf", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFBQqdu5_RKqDBfIXFk2nP-8v9kK42RUNEET2sw9Naa-cbGoxl7bvembIPHulc3zRp_CDhEQY6cNg9eedy0BP3AOqn1XPVWvSW2NxsY0AiBKKJtfNYt5ECT060iZfyBMRjdqiAIKG1gMgID1B-3u1w3n5B6jnwHvDBP_q2iyl4f9lejyKdwivpeMkm-CWEO6iB6liEqp8wsrA=="),
    (PARKER_DIR, "Charlie_Parker_What_Is_This_Thing_WMJazz.pdf", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQEHw7RJpmiVjnqFxOTGCfkGKIffdtb5yCONDlyZJwbLFaCDUtr58SorUqOijGw5Wu0Gni-cefTWRHGXOCdNYRTAjpBImAMY6a8S4CPIaa2H_AeL4Fh3FlgBz4r_8e_MPZDzHhHBEKAwy21jd754IKSyTGuKTFw-DGZOPsXQdvcQmbmtbNMPHxpygM-siRbjUCWEWtCou1SAVZzH44CpJVN8aOx5JeZP85HrHPtp3sOq5K0xvvBVwFuEMx2KJpUOsGjKKzru"),
]


def download_or_scrape_redirect(adir: Path, fname: str, url: str) -> int:
    dest = adir / "raw_sheet_pdfs" / fname
    tmp = dest.with_suffix(".tmp")
    saved = 0
    try:
        res = subprocess.run(
            ["curl.exe", "-L", "-s", "-k", "--max-time", "30", "-A", "Mozilla/5.0", "-w", "\nFINAL_URL:%{url_effective}", "-o", str(tmp), url],
            capture_output=True,
            text=True,
            timeout=35,
        )
        eff_url = ""
        for line in res.stdout.splitlines():
            if line.startswith("FINAL_URL:"):
                eff_url = line.replace("FINAL_URL:", "").strip()
        if tmp.exists() and tmp.stat().st_size > 1500:
            raw = tmp.read_bytes()
            if b"%PDF" in raw[:1024]:
                tmp.replace(dest)
                print(f"  + [DirectPDF->{adir.name}] {dest.name} ({dest.stat().st_size//1024} KB)")
                return 1
            else:
                html = raw.decode("utf-8", errors="ignore")
                tmp.unlink(missing_ok=True)
                pdf_links = set(re.findall(r'href=["\']([^"\']+\.pdf(?:\?[^"\']*)?)["\']', html, re.I))
                for pl in pdf_links:
                    full_pl = urllib.parse.urljoin(eff_url or url, pl)
                    sub_name = re.sub(r"[^a-zA-Z0-9._-]", "_", urllib.parse.unquote(full_pl.split("/")[-1].split("?")[0]))[:80]
                    sub_dest = adir / "raw_sheet_pdfs" / sub_name
                    if not sub_dest.exists():
                        subprocess.run(
                            ["curl.exe", "-L", "-s", "-k", "--max-time", "25", "-A", "Mozilla/5.0", "-o", str(sub_dest), full_pl],
                            capture_output=True,
                            timeout=30,
                        )
                        if sub_dest.exists() and sub_dest.stat().st_size > 2000 and b"%PDF" in sub_dest.read_bytes()[:1024]:
                            saved += 1
                            print(f"  + [PagePDF->{adir.name}] {sub_dest.name} ({sub_dest.stat().st_size//1024} KB)")
                        else:
                            sub_dest.unlink(missing_ok=True)
        else:
            tmp.unlink(missing_ok=True)
    except Exception:
        tmp.unlink(missing_ok=True)
    return saved


def query_mindformusic_wp_api() -> int:
    saved = 0
    queries = [
        ("Dexter", GORDON_DIR),
        ("Gordon", GORDON_DIR),
        ("Rollins", ROLLINS_DIR),
        ("Sonny", ROLLINS_DIR),
        ("Parker", PARKER_DIR),
    ]
    for q, adir in queries:
        api = f"https://mindformusic.com/wp-json/wp/v2/media?search={q}&per_page=100"
        try:
            res = subprocess.run(
                ["curl.exe", "-L", "-s", "-k", "--max-time", "20", "-A", "Mozilla/5.0", api],
                capture_output=True,
                timeout=25,
            )
            if not res.stdout.strip().startswith(b"["):
                continue
            items = json.loads(res.stdout.decode("utf-8", errors="ignore"))
            for item in items:
                src_url = item.get("source_url", "")
                if not src_url.lower().endswith(".pdf"):
                    continue
                fn = re.sub(r"[^a-zA-Z0-9._-]", "_", urllib.parse.unquote(src_url.split("/")[-1]))[:80]
                dest = adir / "raw_sheet_pdfs" / f"mfm_{fn}"
                if not dest.exists():
                    subprocess.run(
                        ["curl.exe", "-L", "-s", "-k", "--max-time", "25", "-A", "Mozilla/5.0", "-o", str(dest), src_url],
                        capture_output=True,
                        timeout=30,
                    )
                    if dest.exists() and dest.stat().st_size > 2000 and b"%PDF" in dest.read_bytes()[:1024]:
                        saved += 1
                        print(f"  + [MFM-API->{adir.name}] {dest.name} ({dest.stat().st_size//1024} KB)")
                    else:
                        dest.unlink(missing_ok=True)
        except Exception:
            pass
    return saved


if __name__ == "__main__":
    tot = 0
    for adir, fname, url in NEW_TARGETS:
        tot += download_or_scrape_redirect(adir, fname, url)
    tot += query_mindformusic_wp_api()
    print(f"Total Wave 4C PDFs downloaded: {tot}")
