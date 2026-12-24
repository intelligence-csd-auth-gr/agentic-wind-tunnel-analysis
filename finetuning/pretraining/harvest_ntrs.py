"""Collect NASA NTRS report texts for continued pre-training.

NTRS already serves extracted text for almost every report, so this downloads
that text instead of the much larger PDFs.

Example:
    uv run python -m finetuning.pretraining.harvest_ntrs metadata
    uv run python -m finetuning.pretraining.harvest_ntrs download --limit 300
"""

import argparse
import json
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

BASE_URL = "https://ntrs.nasa.gov"
SEARCH_PATH = "/api/citations/search"
USER_AGENT = "ntrs-text-harvester/0.1"
PAGE_SIZE = 100
MAX_RESULTS = 10_000
# NTRS allows 500 requests per 15 minutes, which is one every 1.8 s.
REQUEST_INTERVAL_S = 1.9
REQUEST_TIMEOUT_S = 120
MAX_ATTEMPTS = 6
RETRY_WAIT_S = 30
RATE_LIMITED = 429
SERVER_ERROR = 500
MISSING_TEXT_CODES = frozenset({403, 404})

SUBJECTS = (
    "Aerodynamics",
    "Aeronautics (General)",
    "Aircraft Design, Testing and Performance",
    "Aircraft Propulsion and Power",
    "Aircraft Stability and Control",
    "Fluid Mechanics and Thermodynamics",
)
# GOV_PERMITTED is left out because it only covers use by the US government.
ALLOWED_RIGHTS = frozenset({"GOV_PUBLIC_USE_PERMITTED", "PUBLIC_USE_PERMITTED"})
# These are slides, media or stubs with little running prose. "OTHER" must stay:
# it holds the classic NACA reports and NASA Technical Notes.
EXCLUDED_TYPES = frozenset(
    {"ABSTRACT", "EXTENDED_ABSTRACT", "POSTER", "PRESENTATION", "VIDEO"}
)
# The evaluation data comes from Ohio State wind tunnel tests, so reports linked
# to them must not reach the training corpus.
HELD_OUT_TERMS = ("ohio state",)
# The subject categories also cover engines, spacecraft and avionics, so reports
# must mention wing, airfoil or wind tunnel aerodynamics as well.
RELEVANT_PATTERN = re.compile(
    r"\b(?:airfoil|aerofoil|wing|stall|lift(?!-?off)|wind[ -]tunnel|boundary[ -]layer"
    r"|pressure (?:distribution|coefficient)|angles? of attack"
    r"|flow separation|separated flow)",
    re.IGNORECASE,
)

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "ntrs"
METADATA_FILE = "metadata.jsonl"
MANIFEST_FILE = "manifest.jsonl"
PARAMS_FILE = "download_params.json"
TEXT_DIR = "text"
DEFAULT_SEED = 42
PROGRESS_EVERY = 50


@dataclass(frozen=True)
class Citation:
    """The parts of an NTRS record needed to select and download a report.

    Attributes:
        id: NTRS document ID.
        title: Report title.
        abstract: Report abstract, empty if there is none.
        sti_type: NTRS document type, such as ``TECHNICAL_MEMORANDUM``.
        subjects: NTRS subject categories.
        rights: NTRS copyright determination.
        has_third_party_material: Whether NTRS flags content owned by others.
        organizations: Author affiliations.
        published: Publication date, empty if unknown.
        text_path: URL path of the extracted text, or None if there is none.
    """

    id: str
    title: str
    abstract: str
    sti_type: str
    subjects: list[str]
    rights: str
    has_third_party_material: bool
    organizations: list[str]
    published: str
    text_path: str | None


def parse_citation(record: dict[str, Any]) -> Citation:
    """Convert a raw NTRS API record into a citation.

    Args:
        record: One entry of the ``results`` list of a search response.

    Returns:
        The parsed citation.
    """
    organizations = {
        affiliation.get("meta", {}).get("organization", {}).get("name", "")
        for affiliation in record.get("authorAffiliations") or []
    }
    text_paths = [
        download["links"]["fulltext"]
        for download in record.get("downloads") or []
        if not download.get("draft") and (download.get("links") or {}).get("fulltext")
    ]
    publications = record.get("publications") or [{}]
    rights = record.get("copyright") or {}
    return Citation(
        id=str(record["id"]),
        title=record.get("title") or "",
        abstract=record.get("abstract") or "",
        sti_type=record.get("stiType") or "UNKNOWN",
        subjects=record.get("subjectCategories") or [],
        rights=rights.get("determinationType") or "UNKNOWN",
        has_third_party_material=bool(rights.get("containsThirdPartyMaterial")),
        organizations=sorted(organizations - {""}),
        published=publications[0].get("publicationDate") or "",
        text_path=text_paths[0] if text_paths else None,
    )


def subject_spellings(subject: str) -> list[str]:
    """Return the spellings under which NTRS files a subject category.

    NTRS matches categories exactly but stores both "X and Y" and "X And Y",
    with different records under each.

    Args:
        subject: Category name with a lowercase "and".

    Returns:
        The distinct spellings to query.
    """
    return list(dict.fromkeys([subject, subject.replace(" and ", " And ")]))


def is_selected(citation: Citation) -> bool:
    """Decide whether a report belongs in the training corpus.

    Args:
        citation: The report to check.

    Returns:
        True if its text is available, freely usable, prose, relevant and not
        held out.
    """
    content = f"{citation.title} {citation.abstract}"
    searchable = " ".join([content, *citation.organizations]).lower()
    return (
        citation.text_path is not None
        and citation.rights in ALLOWED_RIGHTS
        and not citation.has_third_party_material
        and citation.sti_type not in EXCLUDED_TYPES
        and RELEVANT_PATTERN.search(content) is not None
        and not any(term in searchable for term in HELD_OUT_TERMS)
    )


def fetch(path: str) -> bytes:
    """Download an NTRS resource, respecting the rate limit.

    Args:
        path: URL path, including any query string.

    Returns:
        The response body.

    Raises:
        urllib.error.HTTPError: If NTRS rejects the request or keeps failing.
        OSError: If the network keeps failing.
    """
    request = urllib.request.Request(
        BASE_URL + path, headers={"User-Agent": USER_AGENT}
    )
    for attempt in range(1, MAX_ATTEMPTS + 1):
        time.sleep(REQUEST_INTERVAL_S)
        try:
            with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:
                return response.read()
        except OSError as error:
            rejected = (
                isinstance(error, urllib.error.HTTPError)
                and error.code != RATE_LIMITED
                and error.code < SERVER_ERROR
            )
            if rejected or attempt == MAX_ATTEMPTS:
                raise
            print(f"  {error}; retrying in {RETRY_WAIT_S * attempt} s")
            time.sleep(RETRY_WAIT_S * attempt)
    raise AssertionError("unreachable")


def search_subject(subject: str) -> dict[str, Citation]:
    """Find every citation with a document in one subject category.

    NTRS only serves the first ``MAX_RESULTS`` results of a query, so larger
    categories are read from both ends of the creation date order. The second
    pass also recovers records that moved between pages during the first one.

    Args:
        subject: Exact NTRS spelling of the category.

    Returns:
        The citations by ID.

    Raises:
        RuntimeError: If the citations found do not match the total of NTRS.
    """
    citations: dict[str, Citation] = {}
    total = 0
    for order in ("asc", "desc"):
        for offset in range(0, MAX_RESULTS, PAGE_SIZE):
            query = urllib.parse.urlencode(
                {
                    "subjectCategory": subject,
                    "disseminated": "DOCUMENT_AND_METADATA",
                    "sort.field": "created",
                    "sort.order": order,
                    "page.size": PAGE_SIZE,
                    "page.from": offset,
                }
            )
            page = json.loads(fetch(f"{SEARCH_PATH}?{query}"))
            total = page["stats"]["total"]
            for citation in map(parse_citation, page["results"]):
                citations[citation.id] = citation
            if len(citations) >= total or not page["results"]:
                break
        if len(citations) >= total:
            break
    if len(citations) != total:
        raise RuntimeError(f"{subject}: found {len(citations)} of {total} records")
    return citations


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSON Lines file.

    Args:
        path: File to read.

    Returns:
        The parsed lines.
    """
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def harvest_metadata(data_dir: Path) -> None:
    """Download the citations of all subjects and print what they contain.

    Args:
        data_dir: Directory to write the metadata file to.
    """
    citations: dict[str, Citation] = {}
    for subject in SUBJECTS:
        for spelling in subject_spellings(subject):
            found = search_subject(spelling)
            citations.update(found)
            print(f"{spelling}: {len(found):,} (total {len(citations):,})", flush=True)

    data_dir.mkdir(parents=True, exist_ok=True)
    with (data_dir / METADATA_FILE).open("w", encoding="utf-8") as file:
        for citation in citations.values():
            file.write(json.dumps(asdict(citation), ensure_ascii=False) + "\n")

    for field in ("sti_type", "rights", "has_third_party_material"):
        print(f"\n{field}")
        counts = Counter(getattr(citation, field) for citation in citations.values())
        for value, count in counts.most_common():
            print(f"{count:8,}  {value}")
    print(f"\n{sum(map(is_selected, citations.values())):,} reports pass the filters")


def download_texts(data_dir: Path, limit: int | None, seed: int) -> None:
    """Download the text of selected reports, skipping those already saved.

    Reports are taken in a seeded random order, so a limited run is a
    representative sample and a later run with a higher limit extends it.

    Args:
        data_dir: Directory holding the metadata file.
        limit: Maximum number of reports to select, or None for all.
        seed: Seed of the random order.

    Raises:
        FileNotFoundError: If the metadata has not been harvested yet.
    """
    metadata_path = data_dir / METADATA_FILE
    if not metadata_path.exists():
        raise FileNotFoundError(f"{metadata_path} is missing; run 'metadata' first")
    citations = [Citation(**row) for row in load_jsonl(metadata_path)]
    eligible = sorted(filter(is_selected, citations), key=lambda c: c.id)
    random.Random(seed).shuffle(eligible)
    selected = eligible[:limit]

    params = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "seed": seed,
        "limit": limit,
        "eligible": len(eligible),
        "subjects": SUBJECTS,
        "allowed_rights": sorted(ALLOWED_RIGHTS),
        "excluded_types": sorted(EXCLUDED_TYPES),
        "held_out_terms": HELD_OUT_TERMS,
        "relevant_pattern": RELEVANT_PATTERN.pattern,
    }
    (data_dir / PARAMS_FILE).write_text(json.dumps(params, indent=2), encoding="utf-8")

    text_dir = data_dir / TEXT_DIR
    text_dir.mkdir(exist_ok=True)
    manifest_path = data_dir / MANIFEST_FILE
    done = (
        {row["id"] for row in load_jsonl(manifest_path)}
        if manifest_path.exists()
        else set()
    )
    pending = [citation for citation in selected if citation.id not in done]
    print(f"{len(selected):,} selected, {len(pending):,} still to download", flush=True)

    with manifest_path.open("a", encoding="utf-8") as manifest:
        for count, citation in enumerate(pending, start=1):
            try:
                text = fetch(urllib.parse.quote(citation.text_path, safe="/%"))
            except urllib.error.HTTPError as error:
                if error.code not in MISSING_TEXT_CODES:
                    raise
                print(f"  skipped {citation.id}: {error}", flush=True)
                continue
            (text_dir / f"{citation.id}.txt").write_bytes(text)
            row = asdict(citation) | {"bytes": len(text)}
            manifest.write(json.dumps(row, ensure_ascii=False) + "\n")
            manifest.flush()
            if count % PROGRESS_EVERY == 0:
                print(f"{count:,}/{len(pending):,}", flush=True)


def main() -> None:
    """Run the command line interface."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("metadata", help="download the report metadata")
    download = commands.add_parser("download", help="download the report texts")
    download.add_argument("--limit", type=int, help="number of reports (default: all)")
    download.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    if args.command == "metadata":
        harvest_metadata(args.data_dir)
    else:
        download_texts(args.data_dir, args.limit, args.seed)


if __name__ == "__main__":
    main()
