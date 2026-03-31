import requests
import json
import re

BASE = ""//website link
all_data = []

def clean(html):
    text = re.sub(r'<[^>]+>', ' ', html)
    text = re.sub(r'&nbsp;', ' ', text)
    text = re.sub(r'&amp;', '&', text)
    text = re.sub(r'&lt;', '<', text)
    text = re.sub(r'&gt;', '>', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def fetch_all(endpoint):
    page = 1
    results = []
    while True:
        url = f"{BASE}/{endpoint}?per_page=100&page={page}"
        print(f"  Fetching {endpoint} page {page}...")
        try:
            r = requests.get(url, timeout=15, verify=False)
            if r.status_code == 400:
                break
            data = r.json()
            if not data:
                break
            results.extend(data)
            page += 1
        except Exception as e:
            print(f"  Error: {e}")
            break
    return results

import urllib3
urllib3.disable_warnings()

print("Fetching all pages...")
pages = fetch_all("pages")
print(f"Found {len(pages)} pages")

for p in pages:
    title   = clean(p.get("title", {}).get("rendered", ""))
    content = clean(p.get("content", {}).get("rendered", ""))
    link    = p.get("link", "")
    if content and len(content) > 50:
        all_data.append({
            "url":  link,
            "text": f"{title}. {content}"
        })
        print(f"  Got: {title[:60]} ({len(content)} chars)")

print("\nFetching all posts...")
posts = fetch_all("posts")
print(f"Found {len(posts)} posts")

for p in posts:
    title   = clean(p.get("title", {}).get("rendered", ""))
    content = clean(p.get("content", {}).get("rendered", ""))
    link    = p.get("link", "")
    if content and len(content) > 50:
        all_data.append({
            "url":  link,
            "text": f"{title}. {content}"
        })
        print(f"  Got: {title[:60]} ({len(content)} chars)")

print(f"\nTotal documents collected: {len(all_data)}")

with open("/home/gk22888pi/college_data.json", "w") as f:
    json.dump(all_data, f, indent=2)

print("Saved to college_data.json")

# Quick preview
for d in all_data[:3]:
    print(f"\nURL: {d['url']}")
    print(f"TEXT: {d['text'][:300]}")
    print("---")
