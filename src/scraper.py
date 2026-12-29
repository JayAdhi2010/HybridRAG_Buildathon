from pathlib import Path
import requests
from bs4 import BeautifulSoup

URL = "https://agritech.tnau.ac.in/expert_system/paddy/Schemes.html"
OUT_PATH = Path("data/tn_paddy_schemes.md")


def scrape_schemes(url: str = URL, out_path: Path = OUT_PATH) -> Path:
    resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    resp.raise_for_status()
    resp.encoding = resp.apparent_encoding or "utf-8"

    soup = BeautifulSoup(resp.text, "html.parser")
    lines: list[str] = [
        "# Tamil Nadu Paddy Schemes (TNAU Agritech Portal)",
        f"Source: {url}\n",
    ]

    for idx, table in enumerate(soup.find_all("table"), start=1):
        rows = []
        for tr in table.find_all("tr"):
            cells = [" ".join(td.get_text(" ", strip=True).split()) for td in tr.find_all(["th", "td"])]
            if any(cells):
                rows.append(cells)
        if not rows:
            continue

        lines.append(f"## Scheme Table {idx}\n")
        header = rows[0]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("| " + " | ".join("---" for _ in header) + " |")
        for r in rows[1:]:
            padded = r + [""] * max(0, len(header) - len(r))
            lines.append("| " + " | ".join(padded[: len(header)]) + " |")
        lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


if __name__ == "__main__":
    path = scrape_schemes()
    print(f"Saved {path}")
