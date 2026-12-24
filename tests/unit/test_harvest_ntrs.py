"""Tests for the NTRS harvester."""

import json
import urllib.error
import urllib.parse
from collections.abc import Callable
from dataclasses import asdict, replace
from email.message import Message
from pathlib import Path

import pytest

from finetuning.pretraining import harvest_ntrs
from finetuning.pretraining.harvest_ntrs import Citation

CITATION = Citation(
    id="1",
    title="Airfoil study",
    abstract="Pressure measurements.",
    sti_type="TECHNICAL_MEMORANDUM",
    subjects=["Aerodynamics"],
    rights="GOV_PUBLIC_USE_PERMITTED",
    has_third_party_material=False,
    organizations=["NASA Langley Research Center"],
    published="1975-01-01",
    text_path="/api/citations/1/downloads/1.txt",
)


def write_metadata(data_dir: Path, count: int) -> None:
    """Write a metadata file with the given number of selectable citations."""
    rows = [asdict(replace(CITATION, id=str(i))) for i in range(count)]
    lines = "".join(json.dumps(row) + "\n" for row in rows)
    (data_dir / harvest_ntrs.METADATA_FILE).write_text(lines)


def saved_ids(data_dir: Path) -> set[str]:
    """Return the IDs of the texts saved on disk."""
    return {path.stem for path in (data_dir / harvest_ntrs.TEXT_DIR).iterdir()}


def test_parse_citation_handles_null_fields_and_drafts() -> None:
    """Null fields become empty values and draft documents are ignored."""
    record = {
        "id": 7,
        "title": "T",
        "abstract": None,
        "copyright": {"containsThirdPartyMaterial": True},
        "downloads": [
            {"draft": True, "links": {"fulltext": "/draft.txt"}},
            {"draft": False, "links": {"fulltext": "/final.txt"}},
        ],
        "authorAffiliations": [
            {"meta": {"organization": {"name": "Ohio State Univ."}}}
        ],
    }

    citation = harvest_ntrs.parse_citation(record)

    assert citation.id == "7"
    assert citation.abstract == ""
    assert citation.rights == "UNKNOWN"
    assert citation.has_third_party_material
    assert citation.text_path == "/final.txt"
    assert citation.organizations == ["Ohio State Univ."]


def test_subject_spellings_cover_both_ntrs_variants() -> None:
    """Both capitalizations of "and" are queried, without duplicates."""
    assert harvest_ntrs.subject_spellings("A and B") == ["A and B", "A And B"]
    assert harvest_ntrs.subject_spellings("Aerodynamics") == ["Aerodynamics"]


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({}, True),
        ({"sti_type": "OTHER"}, True),
        ({"text_path": None}, False),
        ({"sti_type": "PRESENTATION"}, False),
        ({"rights": "MAY_INCLUDE_COPYRIGHT_MATERIAL"}, False),
        ({"has_third_party_material": True}, False),
        ({"title": "Airfoil tests at OHIO STATE"}, False),
        ({"title": "Damping of liquid in fuel tanks"}, False),
        ({"title": "Saturn lift-off loads"}, False),
        ({"title": "Wind-Tunnel Tests"}, True),
        ({"title": "Loads", "abstract": "High angles of attack."}, True),
        ({"organizations": ["Ohio State Univ."]}, False),
    ],
)
def test_is_selected(changes: dict[str, object], expected: bool) -> None:
    """Only usable, prose, non-held-out reports are selected."""
    assert harvest_ntrs.is_selected(replace(CITATION, **changes)) is expected


def fake_search(ids: list[int], reported_total: int) -> Callable[[str], str]:
    """Return a fetch function that mimics NTRS sorting, paging and result cap."""

    def fetch(path: str) -> str:
        query = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(path).query))
        offset = int(query["page.from"])
        assert offset < harvest_ntrs.MAX_RESULTS
        ordered = sorted(ids, reverse=query["sort.order"] == "desc")
        page = ordered[offset : offset + int(query["page.size"])]
        results = [{"id": record_id} for record_id in page]
        return json.dumps({"stats": {"total": reported_total}, "results": results})

    return fetch


@pytest.mark.parametrize("count", [0, 3, 4, 7])
def test_search_subject_finds_all_records_despite_cap(
    monkeypatch: pytest.MonkeyPatch, count: int
) -> None:
    """Every record is found, including those beyond the result cap."""
    monkeypatch.setattr(harvest_ntrs, "PAGE_SIZE", 2)
    monkeypatch.setattr(harvest_ntrs, "MAX_RESULTS", 4)
    monkeypatch.setattr(harvest_ntrs, "fetch", fake_search(list(range(count)), count))

    assert set(harvest_ntrs.search_subject("S")) == {str(i) for i in range(count)}


def test_search_subject_rejects_repeated_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pages that repeat the same records are an error, not a silent gap."""
    body = json.dumps({"stats": {"total": 500}, "results": [{"id": 1}, {"id": 2}]})
    monkeypatch.setattr(harvest_ntrs, "fetch", lambda path: body)

    with pytest.raises(RuntimeError, match="2 of 500"):
        harvest_ntrs.search_subject("S")


def test_download_resumes_and_extends_sample(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A higher limit keeps the earlier sample and fetches only new texts."""
    write_metadata(tmp_path, 10)
    requests: list[str] = []

    def fake_fetch(path: str) -> bytes:
        requests.append(path)
        return b"text"

    monkeypatch.setattr(harvest_ntrs, "fetch", fake_fetch)

    harvest_ntrs.download_texts(tmp_path, limit=3, seed=42)
    first = saved_ids(tmp_path)
    harvest_ntrs.download_texts(tmp_path, limit=5, seed=42)

    assert len(first) == 3
    assert first < saved_ids(tmp_path)
    assert len(requests) == 5


def http_error(code: int) -> urllib.error.HTTPError:
    """Build an HTTP error with the given status code."""
    return urllib.error.HTTPError("url", code, "error", Message(), None)


def raiser(error: Exception) -> Callable[..., bytes]:
    """Return a function that always raises the given error."""

    def fail(*args: object, **kwargs: object) -> bytes:
        raise error

    return fail


def test_download_skips_missing_text(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A missing text does not stop the run."""
    write_metadata(tmp_path, 1)
    monkeypatch.setattr(harvest_ntrs, "fetch", raiser(http_error(404)))

    harvest_ntrs.download_texts(tmp_path, limit=None, seed=42)

    assert saved_ids(tmp_path) == set()


@pytest.mark.parametrize(
    ("code", "attempts"), [(404, 1), (503, harvest_ntrs.MAX_ATTEMPTS)]
)
def test_fetch_retries_only_temporary_errors(
    monkeypatch: pytest.MonkeyPatch, code: int, attempts: int
) -> None:
    """Server errors are retried and then raised; rejections are raised at once."""
    calls: list[object] = []

    def fake_urlopen(request: object, timeout: int) -> bytes:
        calls.append(request)
        raise http_error(code)

    monkeypatch.setattr(harvest_ntrs.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(harvest_ntrs.urllib.request, "urlopen", fake_urlopen)

    with pytest.raises(urllib.error.HTTPError):
        harvest_ntrs.fetch("/x")
    assert len(calls) == attempts
