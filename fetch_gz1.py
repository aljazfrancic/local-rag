"""Fetch the Gradbeni zakon (GZ-1) from PISRS into docs/.

PISRS serves each act in three formats — PDF, Word and HTML. We take the HTML:
it is the only one that carries the structure as markup (`<p class="clen">`,
`class="del"`, `class="poglavje"`), so articles can be recovered exactly instead
of being guessed from PDF line breaks.

The act is fetched as its newest *neuradno prečiščeno besedilo* (NPB) — the
consolidated text with every amendment already merged in. Citing an article of
the consolidated text is what a lawyer would do; citing the 2021 original would
quote provisions that no longer apply.

Usage: python fetch_gz1.py [--id ZAKO8244] [--out docs/]
"""

import argparse
import json
import re
import urllib.request
from pathlib import Path

from rich.console import Console

# PISRS is an Angular app; these are the JSON endpoints its own front-end calls.
# They are not a documented public API — if PISRS changes them, this script is
# the only file that needs fixing (docs/ stays valid, it is committed).
API = "https://pisrs.si/api"
METADATA_URL = f"{API}/rezultat/zbirka/id/{{act_id}}"
FILE_URL = f"{API}/datoteke/integracije/{{file_id}}"

GZ1_ID = "ZAKO8244"
USER_AGENT = "local-rag/1.0 (+https://github.com/) python-urllib"
TIMEOUT = 60

console = Console()


def _get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        return response.read()


def _npb_rank(name: str) -> tuple[int, int]:
    """Sort key over NPB version names: 'Osnovni' < 'NPB 1' < ... < 'NPB 12'."""
    match = re.search(r"(\d+)", name or "")
    return (1, int(match.group(1))) if match else (0, 0)


def pick_html_file(files: list[dict]) -> tuple[dict, str]:
    """Return (file record, NPB version name) for the newest consolidated HTML."""
    versions = sorted(files, key=lambda f: _npb_rank(f["npbVerzija"]["naziv"]))
    if not versions:
        raise SystemExit("PISRS returned no document versions")
    newest = versions[-1]
    for file in newest["datoteke"]:
        if file["tip"] == "HTML_DOCUMENT":
            return file, newest["npbVerzija"]["naziv"]
    raise SystemExit(f"no HTML_DOCUMENT in version {newest['npbVerzija']['naziv']}")


def act_metadata(record: dict, npb_version: str) -> dict:
    """The bibliographic data every citation is built from.

    `citat` arrives as HTML (each amendment links to its Uradni list issue);
    the plain-text version is what belongs in a citation line.
    """
    citation = re.sub(r"<[^>]+>", "", record["citat"] or "")
    return {
        "act_id": record["zunanjiID"],
        "title": record["naslov"],
        "short": record["kratica"],
        "citation": " ".join(citation.split()),
        "npb": npb_version,
        "published": record["objavljeno"],
        "in_force_since": record["veljaOd"],
        "applies_since": record["uporabljaOd"],
        "adopted_by": record["organSprejetja"],
        "url": f"https://pisrs.si/pregledPredpisa?id={record['zunanjiID']}",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Download an act from PISRS as HTML.")
    parser.add_argument("--id", default=GZ1_ID, help="PISRS act id (default: GZ-1)")
    parser.add_argument("--out", type=Path, default=Path("docs"), help="output folder")
    args = parser.parse_args()

    console.print(f"fetching metadata for [bold]{args.id}[/] …")
    record = json.loads(_get(METADATA_URL.format(act_id=args.id)))["data"]

    html_file, npb_version = pick_html_file(record["datoteke"])
    meta = act_metadata(record["evidencniPodatki"], npb_version)
    console.print(f"[bold]{meta['title']}[/] — {npb_version}, {meta['citation']}")

    html = _get(FILE_URL.format(file_id=html_file["id"]))

    args.out.mkdir(parents=True, exist_ok=True)
    stem = meta["short"].lower()
    html_path = args.out / f"{stem}.html"
    meta_path = args.out / f"{stem}.meta.json"
    html_path.write_bytes(html)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")

    console.print(f"[green]saved:[/] {html_path} ({len(html) / 1024:.0f} KB) "
                  f"and {meta_path}")


if __name__ == "__main__":
    main()
