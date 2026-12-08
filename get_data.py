"""Build data.txt from Thai and English Wikipedia (CC BY-SA). Usage: python get_data.py"""
import json
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

TITLES = {
    "en": ["Thailand", "Bangkok", "Artificial intelligence", "Machine learning", "Computer",
           "Internet", "Economics", "Business", "Mathematics", "Physics", "Biology",
           "History", "Geography", "Music", "Education"],
    "th": ["ประเทศไทย", "กรุงเทพมหานคร", "ปัญญาประดิษฐ์", "การเรียนรู้ของเครื่อง", "คอมพิวเตอร์",
           "อินเทอร์เน็ต", "เศรษฐศาสตร์", "ธุรกิจ", "คณิตศาสตร์", "ฟิสิกส์", "ชีววิทยา",
           "ประวัติศาสตร์", "ภูมิศาสตร์", "ดนตรี", "การศึกษา"],
}

CACHE = Path("cache")
CACHE.mkdir(exist_ok=True)

paragraphs, sources = [], []
for lang, titles in TITLES.items():
    for title in titles:
        query = urllib.parse.urlencode({"action": "query", "prop": "extracts", "explaintext": 1,
                                        "redirects": 1, "format": "json", "titles": title})
        url = f"https://{lang}.wikipedia.org/w/api.php?{query}"
        request = urllib.request.Request(url, headers={"User-Agent": "tiny-gpt-student-project/1.0"})
        cached = CACHE / f"{lang}_{title}.txt"
        if cached.exists():
            text = cached.read_text(encoding="utf-8")
        else:
            text = ""
            for attempt in range(5):
                try:
                    with urllib.request.urlopen(request, timeout=30) as response:
                        pages = json.load(response)["query"]["pages"]
                    text = next(iter(pages.values())).get("extract", "")
                    break
                except urllib.error.HTTPError as e:
                    if e.code != 429:
                        print("failed:", title, e)
                        break
                    retry_after = e.headers.get("Retry-After", "")
                    wait = int(retry_after) if retry_after.isdigit() else 30 * (attempt + 1)
                    print(f"rate limited, waiting {wait}s")
                    time.sleep(wait)
                except Exception as e:
                    print("failed:", title, e)
                    break
            time.sleep(5)  # be polite to the server
            if text:
                cached.write_text(text, encoding="utf-8")
        if not text:
            print("skipped:", title)
            continue
        paragraphs += [p.strip() for p in text.split("\n") if len(p.strip()) > 50]
        sources.append(url)
        print(lang, title, len(text), "characters")

if not paragraphs:
    raise SystemExit("Nothing downloaded. Check the errors above.")

random.seed(42)
random.shuffle(paragraphs)  # mixes Thai and English in both train and validation
data = "\n".join(paragraphs)
with open("data.txt", "w", encoding="utf-8") as f:
    f.write(data)
with open("SOURCES.txt", "w", encoding="utf-8") as f:
    f.write("Wikipedia text, CC BY-SA\n" + "\n".join(sources))
print(f"Saved data.txt: {len(data.encode('utf-8')) / 1e6:.2f} MB")