import os
import re
import json
import threading
import asyncio
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo
from dotenv import load_dotenv
from google.adk.agents import Agent, SequentialAgent, LoopAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.models import LlmRequest, LlmResponse
from google.adk.events import Event, EventActions
from google.adk.models import Gemini
from google.genai import types
from typing import Optional

load_dotenv()

_mcp_tools = None
_exit_stack = None
_initialized = False
_initialization_in_progress = False
_initialization_error = None
_init_lock = threading.Lock()

AGENT_VERSION = "cveep-fast-v7"
MODEL = os.getenv("CVEEP_MODEL", "gemini-3.5-flash")

print(f"Module loaded: web_research_agent ({AGENT_VERSION})")

EASTERN_TIME = ZoneInfo("America/New_York")


def build_model() -> Gemini:
    """Return a Gemini model configured to ride out temporary capacity errors."""
    return Gemini(
        model=MODEL,
        retry_options=types.HttpRetryOptions(
            attempts=5,
            initial_delay=2.0,
            max_delay=20.0,
            exp_base=2.0,
            jitter=1.0,
            http_status_codes=[408, 429, 500, 502, 503, 504],
        ),
    )


def get_vaccine_scan_window() -> dict[str, str]:
    """Return the exact publication window for today's CVEEP vaccine media scan."""
    scan_end = datetime.now(EASTERN_TIME)
    freshness_start = scan_end - timedelta(hours=1)

    if scan_end.weekday() == 0:
        previous_friday = scan_end.date() - timedelta(days=3)
        scan_start = datetime.combine(previous_friday, time(hour=11), EASTERN_TIME)
        window_rule = "Monday exception: previous Friday at 11:00 a.m. ET through scan time Monday"
    else:
        scan_start = scan_end - timedelta(hours=24)
        window_rule = "Standard window: the 24 hours immediately preceding the scan"

    return {
        "scan_start_et": scan_start.isoformat(timespec="minutes"),
        "freshness_start_et": freshness_start.isoformat(timespec="minutes"),
        "scan_end_et": scan_end.isoformat(timespec="minutes"),
        "window_rule": window_rule,
        "freshness_rule": "Search the most recent hour first, then expand through the full scan window",
        "discover_start_date": scan_start.date().isoformat(),
        "discover_end_date": scan_end.date().isoformat(),
        "subject_date": f"{scan_end:%B} {scan_end.day}",
        "email_date": f"{scan_end:%B} {scan_end.day}, {scan_end.year}",
    }


def validate_publication_timestamp(
    publication_timestamp: str,
    scan_start_et: str,
    scan_end_et: str,
) -> dict[str, object]:
    """Validate a story's original publication date against the active scan dates.

    Args:
        publication_timestamp: ISO 8601 original publication date or timestamp.
        scan_start_et: Timezone-aware ISO 8601 scan start returned by get_vaccine_scan_window.
        scan_end_et: Timezone-aware ISO 8601 scan end returned by get_vaccine_scan_window.

    Returns:
        Date eligibility, publication precision, and freshness-tier metadata.
    """
    try:
        scan_start = datetime.fromisoformat(scan_start_et.replace("Z", "+00:00"))
        scan_end = datetime.fromisoformat(scan_end_et.replace("Z", "+00:00"))
    except (AttributeError, TypeError, ValueError):
        return {
            "eligible": False,
            "publication_date_verified": False,
            "timestamp_verified": False,
            "reason": "A scan boundary is not valid timezone-aware ISO 8601.",
        }

    if scan_start.tzinfo is None or scan_end.tzinfo is None:
        return {
            "eligible": False,
            "publication_date_verified": False,
            "timestamp_verified": False,
            "reason": "A timezone is required for the scan boundaries.",
        }

    try:
        publication_value = str(publication_timestamp).strip()
        published = datetime.fromisoformat(publication_value.replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return {
            "eligible": False,
            "publication_date_verified": False,
            "timestamp_verified": False,
            "reason": "The original publication date is not valid ISO 8601.",
        }

    scan_start_et_value = scan_start.astimezone(EASTERN_TIME)
    scan_end_et_value = scan_end.astimezone(EASTERN_TIME)

    is_date_only = re.fullmatch(r"\d{4}-\d{2}-\d{2}", publication_value) is not None
    timestamp_verified = not is_date_only and published.tzinfo is not None
    if timestamp_verified:
        published_et = published.astimezone(EASTERN_TIME)
        published_date = published_et.date()
    else:
        published_et = None
        published_date = published.date()

    eligible = scan_start_et_value.date() <= published_date <= scan_end_et_value.date()
    freshness_start = scan_end_et_value - timedelta(hours=1)

    if eligible and published_et is not None and freshness_start <= published_et <= scan_end_et_value:
        freshness_tier = "last_hour"
    elif eligible:
        freshness_tier = "rest_of_scan_window"
    else:
        freshness_tier = "outside_scan_window"

    result = {
        "eligible": eligible,
        "publication_date_verified": True,
        "timestamp_verified": timestamp_verified,
        "publication_precision": "timestamp" if timestamp_verified else "date",
        "published_date": published_date.isoformat(),
        "freshness_tier": freshness_tier,
        "reason": (
            "publication date is inside active scan dates"
            if eligible
            else "publication date is outside active scan dates"
        ),
    }
    if published_et is not None:
        result["published_at_et"] = published_et.isoformat(timespec="minutes")
    return result


def get_bright_data_environment() -> dict[str, str]:
    """Build the Bright Data MCP environment from values loaded from .env."""
    api_token = (
        os.getenv("BRIGHT_DATA_API_TOKEN")
        or os.getenv("BRIGHTDATA_API_TOKEN")
        or os.getenv("API_TOKEN")
    )
    if not api_token or api_token in {"YOUR_API_TOKEN", "YOUR_BRIGHT_DATA_API_TOKEN"}:
        raise RuntimeError("Set BRIGHT_DATA_API_TOKEN in .env before running live research.")

    mcp_environment = os.environ.copy()
    mcp_environment["API_TOKEN"] = api_token

    optional_settings = {
        "WEB_UNLOCKER_ZONE": os.getenv("BRIGHTDATA_WEB_UNLOCKER_ZONE") or os.getenv("WEB_UNLOCKER_ZONE"),
        "BROWSER_ZONE": os.getenv("BRIGHTDATA_BROWSER_ZONE") or os.getenv("BROWSER_ZONE"),
        "BROWSER_AUTH": os.getenv("BRIGHTDATA_BROWSER_AUTH") or os.getenv("BROWSER_AUTH"),
    }
    for key, value in optional_settings.items():
        if value:
            mcp_environment[key] = value

    mcp_environment["BASE_TIMEOUT"] = os.getenv("BRIGHTDATA_BASE_TIMEOUT", "45")
    mcp_environment["BASE_MAX_RETRIES"] = os.getenv("BRIGHTDATA_BASE_MAX_RETRIES", "1")
    mcp_environment["POLLING_TIMEOUT"] = os.getenv("BRIGHTDATA_POLLING_TIMEOUT", "30")

    return mcp_environment


STORY_LINE_PATTERN = re.compile(
    r"^\*\*[^*\n]+\*\* – \[[^\]\n]+\]\((https?://[^)\s]+)\) "
    r"(?:\[(PAYWALL|FULL TEXT UNAVAILABLE)\] )?"
    r"\((\d{1,2})/(\d{1,2})\)$"
)
PERMISSIVE_STORY_LINE_PATTERN = re.compile(
    r"^\s*(?:[-*]\s+)?(?P<outlet>.+?)\s+[–—-]\s+"
    r"\[(?P<headline>.+)\]\((?P<url>https?://[^)\s]+)\)\s*"
    r"(?:\[(?P<indicator>PAYWALL|FULL TEXT UNAVAILABLE)\]\s*)?"
    r"\((?P<month>\d{1,2})/(?P<day>\d{1,2})\)\.?\s*$",
    flags=re.IGNORECASE,
)
MARKDOWN_URL_PATTERN = re.compile(r"\[[^\]\n]+\]\((https?://[^)\s]+)\)")
YEAR_PATTERN = re.compile(r"\b(?:19|20)\d{2}\b")
PROHIBITED_OUTPUT_MARKERS = (
    "executive summary",
    "global vaccine media scan",
    "key highlights",
    "daily media monitoring feed",
    "flagged stories",
    "strategic synthesis",
    "trends analysis",
    "references",
    "category:",
    "summary:",
    "source:",
    "action required:",
)
MCP_TOOL_FILTER = [
    "search_engine",
    "search_engine_batch",
    "scrape_as_markdown",
    "scrape_batch",
]
RESEARCH_TOOL_LIMITS = {
    "search_engine_batch": 2,
    "search_engine": 1,
    "scrape_batch": 1,
    "scrape_as_markdown": 1,
}


def extract_paywalled_urls(research_findings: str) -> set[str]:
    """Return URLs whose researcher access status explicitly indicates a paywall."""
    paywalled_urls = set()
    url_matches = list(
        re.finditer(r'''https?://[^\s)>\]`"']+''', research_findings)
    )

    for index, match in enumerate(url_matches):
        block_end = (
            url_matches[index + 1].start()
            if index + 1 < len(url_matches)
            else len(research_findings)
        )
        following_block = research_findings[match.end():block_end]
        access_match = re.search(
            r"access(?:_|\s+)status\s*:\s*([^\n]+)",
            following_block,
            flags=re.IGNORECASE,
        )
        if access_match and re.search(
            r"paywall|subscriber|subscription",
            access_match.group(1),
            flags=re.IGNORECASE,
        ):
            paywalled_urls.add(match.group(0).rstrip(".,;"))

    return paywalled_urls


def build_no_results_email() -> str:
    """Return a safe, paste-ready email when no verified current stories exist."""
    scan_window = get_vaccine_scan_window()
    return (
        f"Subject: CVEEP Media Monitoring – {scan_window['subject_date']}\n\n"
        "Good morning,\n\n"
        "Below are today’s vaccine-related stories.\n\n"
        "--\n\n"
        f"{scan_window['email_date']}\n\n"
        "No verified vaccine-related stories were found within the current scan window.\n\n"
        "--\n\n"
        "Please let me know if you need any additional information.\n\n"
        "Thanks!"
    )


def build_cveep_email(story_lines: list[str]) -> str:
    """Build a paste-ready CVEEP email from canonical story lines."""
    if not story_lines:
        return build_no_results_email()

    scan_window = get_vaccine_scan_window()
    stories = "\n".join(story_lines)
    return (
        f"Subject: CVEEP Media Monitoring – {scan_window['subject_date']}\n\n"
        "Good morning,\n\n"
        "Below are today’s vaccine-related stories.\n\n"
        "--\n\n"
        f"{scan_window['email_date']}\n\n"
        f"{stories}\n\n"
        "--\n\n"
        "Please let me know if you need any additional information.\n\n"
        "Thanks!"
    )


def recover_story_lines(text: str, research_findings: str) -> list[str]:
    """Recover and canonicalize safe story lines from a malformed publisher draft."""
    scan_window = get_vaccine_scan_window()
    scan_start_date = datetime.fromisoformat(scan_window["scan_start_et"]).date()
    scan_end_date = datetime.fromisoformat(scan_window["scan_end_et"]).date()
    allowed_years = {scan_start_date.year, scan_end_date.year}
    paywalled_urls = extract_paywalled_urls(research_findings)
    recovered = []
    seen_urls = set()

    for line in text.splitlines():
        if "http://" not in line and "https://" not in line:
            continue

        match = PERMISSIVE_STORY_LINE_PATTERN.fullmatch(line)
        if not match:
            continue

        values = match.groupdict()
        url = values["url"]
        if not research_findings or url not in research_findings or url in seen_urls:
            continue

        try:
            month = int(values["month"])
            day = int(values["day"])
            possible_dates = [
                datetime(year, month, day, tzinfo=EASTERN_TIME).date()
                for year in allowed_years
            ]
        except ValueError:
            continue
        if not any(scan_start_date <= value <= scan_end_date for value in possible_dates):
            continue

        outlet = values["outlet"].strip().strip("*").strip()
        headline = values["headline"].strip()
        nested_indicator = re.search(
            r"\s*\[(PAYWALL|FULL TEXT UNAVAILABLE)\]\s*$",
            headline,
            flags=re.IGNORECASE,
        )
        if nested_indicator:
            headline = headline[:nested_indicator.start()].rstrip()

        indicator = (values.get("indicator") or "").upper()
        if url in paywalled_urls:
            indicator = "PAYWALL"
        elif indicator == "PAYWALL":
            indicator = ""

        indicator_text = f" [{indicator}]" if indicator else ""
        recovered.append(
            f"**{outlet}** – [{headline}]({url}){indicator_text} ({month}/{day})"
        )
        seen_urls.add(url)

    return recovered


def recover_research_story_lines(research_findings: str) -> list[str]:
    """Build canonical lines directly from the verified-stories research section."""
    section_match = re.search(
        r"VERIFIED IN-WINDOW STORIES(?P<section>.*?)(?:MAJOR STORYLINES|REQUIRED OUTLET AUDIT|DUPLICATES\s*/\s*EXCLUSIONS|\Z)",
        research_findings,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not section_match:
        return []

    section = section_match.group("section")
    lines = section.splitlines()
    scan_window = get_vaccine_scan_window()
    scan_start_date = datetime.fromisoformat(scan_window["scan_start_et"]).date()
    scan_end_date = datetime.fromisoformat(scan_window["scan_end_et"]).date()
    recovered = []
    seen_urls = set()

    def clean_line(value: str) -> str:
        value = value.strip()
        value = re.sub(r"^\d+\.\s*", "", value)
        value = re.sub(r"^[*#\-\s]+", "", value)
        return value.replace("**", "").strip()

    def field_value(value: str, label: str) -> Optional[str]:
        cleaned = clean_line(value)
        match = re.match(
            rf"{re.escape(label)}\s*:\s*(.+)$",
            cleaned,
            flags=re.IGNORECASE,
        )
        return match.group(1).strip() if match else None

    for index, line in enumerate(lines):
        headline_value = field_value(line, "Headline")
        if headline_value is None:
            continue

        previous_lines = [value for value in lines[:index] if value.strip()]
        if not previous_lines:
            continue
        outlet = clean_line(previous_lines[-1])
        if not outlet or outlet.lower().startswith("august "):
            continue

        next_headline_index = len(lines)
        for candidate_index in range(index + 1, len(lines)):
            if field_value(lines[candidate_index], "Headline") is not None:
                next_headline_index = candidate_index
                break
        body_lines = lines[index:next_headline_index]
        body = "\n".join(body_lines)
        if re.search(r'"?eligible"?\s*:\s*false', body, flags=re.IGNORECASE):
            continue

        url = None
        access_status = ""
        for body_line in body_lines:
            direct_url = field_value(body_line, "Direct URL")
            if direct_url:
                url_match = re.search(r'''https?://[^\s)>\]`"']+''', direct_url)
                if url_match:
                    url = url_match.group(0).rstrip(".,;")
            access_value = field_value(body_line, "Access Status")
            if access_value:
                access_status = access_value

        if not url or url in seen_urls:
            continue

        iso_date_match = re.search(r"(?<!\d)(20\d{2}-\d{2}-\d{2})(?!\d)", body)
        if not iso_date_match:
            continue
        try:
            publication_date = datetime.fromisoformat(iso_date_match.group(1)).date()
        except ValueError:
            continue
        if not scan_start_date <= publication_date <= scan_end_date:
            continue

        headline = headline_value.strip().strip('"“”')
        indicator = ""
        if re.search(r"paywall|subscriber|subscription", access_status, re.IGNORECASE):
            indicator = "PAYWALL"
        elif re.search(r"unavailable|blocked", access_status, re.IGNORECASE):
            indicator = "FULL TEXT UNAVAILABLE"

        indicator_text = f" [{indicator}]" if indicator else ""
        recovered.append(
            f"**{outlet}** – [{headline}]({url}){indicator_text} "
            f"({publication_date.month}/{publication_date.day})"
        )
        seen_urls.add(url)

    return recovered


def validate_cveep_email_text(text: str, research_findings: str = "") -> list[str]:
    """Return validation failures for a proposed CVEEP email response."""
    failures = []
    scan_window = get_vaccine_scan_window()
    expected_subject = f"Subject: CVEEP Media Monitoring – {scan_window['subject_date']}"
    expected_date = scan_window["email_date"]
    scan_start_date = datetime.fromisoformat(scan_window["scan_start_et"]).date()
    scan_end_date = datetime.fromisoformat(scan_window["scan_end_et"]).date()
    allowed_years = {str(scan_start_date.year), str(scan_end_date.year)}
    normalized_text = text.strip()
    lower_text = normalized_text.lower()

    if not normalized_text.startswith(expected_subject):
        failures.append("subject does not use the live Eastern Time date")
    if expected_date not in normalized_text:
        failures.append("email date line does not use the live Eastern Time date")
    if not normalized_text.endswith("Thanks!"):
        failures.append("email does not end with the required closing")
    if normalized_text.count("\n--\n") != 2:
        failures.append("email does not contain exactly two divider lines")

    for marker in PROHIBITED_OUTPUT_MARKERS:
        if marker in lower_text:
            failures.append(f"prohibited report marker: {marker}")

    if re.search(r"(?m)^\s*[+|].*[+|]\s*$", normalized_text):
        failures.append("ASCII or text-art diagram detected")

    for year in YEAR_PATTERN.findall(normalized_text):
        if year not in allowed_years:
            failures.append(f"out-of-window year detected: {year}")

    markdown_urls = MARKDOWN_URL_PATTERN.findall(normalized_text)
    text_without_markdown_links = MARKDOWN_URL_PATTERN.sub("", normalized_text)
    if re.search(r"https?://", text_without_markdown_links):
        failures.append("bare URL detected")

    story_lines = []
    paywalled_urls = extract_paywalled_urls(research_findings)
    for line in normalized_text.splitlines():
        if line.startswith("**") or "http://" in line or "https://" in line:
            match = STORY_LINE_PATTERN.fullmatch(line)
            if not match:
                failures.append("story line does not match the required format")
                continue

            story_lines.append(line)
            url, access_indicator, month, day = match.groups()
            if url not in markdown_urls:
                failures.append("story URL is not attached to its headline")
            if research_findings and url not in research_findings:
                failures.append("story URL is absent from the researcher findings")
            if url in paywalled_urls and access_indicator != "PAYWALL":
                failures.append("paywalled story is missing the [PAYWALL] indicator")
            if access_indicator == "PAYWALL" and url not in paywalled_urls:
                failures.append("[PAYWALL] indicator is unsupported by researcher findings")

            try:
                possible_dates = [
                    datetime(int(year), int(month), int(day), tzinfo=EASTERN_TIME).date()
                    for year in allowed_years
                ]
                if not any(
                    scan_start_date <= story_date <= scan_end_date
                    for story_date in possible_dates
                ):
                    failures.append("story line date is outside the active scan window")
            except ValueError:
                failures.append("story line contains an invalid date")

    no_results_text = (
        "No verified vaccine-related stories were found within the current scan window."
    )
    if not story_lines and no_results_text not in normalized_text:
        failures.append("email has neither verified story lines nor the no-results message")
    if story_lines and no_results_text in normalized_text:
        failures.append("email contains both stories and the no-results message")
    if (
        not story_lines
        and no_results_text in normalized_text
        and recover_research_story_lines(research_findings)
    ):
        failures.append("no-results message conflicts with verified researcher stories")

    return list(dict.fromkeys(failures))


def enforce_publisher_output(
    callback_context: CallbackContext, llm_response: LlmResponse
) -> Optional[LlmResponse]:
    """Validate publisher output and recover verified stories from format defects."""
    if not llm_response.content or not llm_response.content.parts:
        return None

    if any(part.function_call for part in llm_response.content.parts):
        return None

    text_parts = [part.text for part in llm_response.content.parts if part.text]
    if not text_parts:
        return None

    proposed_text = "".join(text_parts)
    try:
        research_findings = str(callback_context.state.get("research_findings", ""))
    except (AttributeError, TypeError):
        research_findings = ""

    failures = validate_cveep_email_text(proposed_text, research_findings)
    if not failures:
        return None

    recovered_lines = recover_story_lines(proposed_text, research_findings)
    recovered_urls = {
        match.group(1)
        for line in recovered_lines
        if (match := STORY_LINE_PATTERN.fullmatch(line))
    }
    for research_line in recover_research_story_lines(research_findings):
        match = STORY_LINE_PATTERN.fullmatch(research_line)
        if match and match.group(1) not in recovered_urls:
            recovered_lines.append(research_line)
            recovered_urls.add(match.group(1))
    recovered_email = build_cveep_email(recovered_lines)
    recovery_failures = validate_cveep_email_text(recovered_email, research_findings)
    if recovered_lines and not recovery_failures:
        print(
            "Publisher formatting repaired; retained "
            f"{len(recovered_lines)} verified story lines after: {'; '.join(failures)}"
        )
        return LlmResponse(
            content=types.Content(
                role="model",
                parts=[types.Part(text=recovered_email)],
            ),
            grounding_metadata=llm_response.grounding_metadata,
        )

    print(f"Publisher output rejected with no recoverable story lines: {'; '.join(failures)}")
    return LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part(text=build_no_results_email())],
        ),
        grounding_metadata=llm_response.grounding_metadata,
    )


def enforce_research_tool_budget(tool, args, tool_context):
    """Prevent slow or repetitive MCP calls from exhausting the scan runtime."""
    tool_name = tool.name
    limit = RESEARCH_TOOL_LIMITS.get(tool_name)
    if limit is None:
        return None

    state_key = "temp:cveep_research_tool_counts"
    counts = dict(tool_context.state.get(state_key, {}))
    next_count = counts.get(tool_name, 0) + 1
    counts[tool_name] = next_count
    tool_context.state[state_key] = counts

    if next_count <= limit:
        return None

    return {
        "error": "TOOL_CALL_LIMIT_REACHED",
        "tool": tool_name,
        "limit": limit,
        "instruction": "Do not call this tool again. Finish the findings with the verified results already collected.",
    }


TOOL_URL_PATTERN = re.compile(r'''https?://[^\s)>\]`"']+''')
TOOL_TEXT_LIMIT = 3000


def _tool_text(tool_response: dict) -> Optional[str]:
    """Return the first MCP text block from an ADK tool response."""
    for block in tool_response.get("content", []):
        if isinstance(block, dict) and block.get("type") == "text":
            value = block.get("text")
            if isinstance(value, str):
                return value
    return None


def _replace_tool_text(tool_response: dict, text: str) -> dict:
    """Return a copy of a tool response with its first text block replaced."""
    compacted = dict(tool_response)
    blocks = [dict(block) if isinstance(block, dict) else block for block in tool_response.get("content", [])]
    for block in blocks:
        if isinstance(block, dict) and block.get("type") == "text":
            block["text"] = text
            break
    compacted["content"] = blocks
    return compacted


def _compact_search_result(value):
    """Keep only fields needed to select and verify news search results."""
    if isinstance(value, list):
        return [_compact_search_result(item) for item in value]
    if not isinstance(value, dict):
        return value

    if "query" in value and "result" in value:
        return {
            "query": value.get("query"),
            "engine": value.get("engine"),
            "result": _compact_search_result(value.get("result")),
        }
    if "error" in value:
        return {key: value.get(key) for key in ("query", "engine", "error") if key in value}

    compacted = {}
    organic = value.get("organic")
    if isinstance(organic, list):
        compacted["organic"] = [
            {
                key: item.get(key)
                for key in ("link", "title", "description", "date", "source")
                if isinstance(item, dict) and item.get(key) is not None
            }
            for item in organic[:8]
        ]
    for key in ("news", "top_stories"):
        items = value.get(key)
        if isinstance(items, list):
            compacted[key] = [
                {
                    field: item.get(field)
                    for field in ("link", "title", "description", "date", "source")
                    if isinstance(item, dict) and item.get(field) is not None
                }
                for item in items[:8]
            ]
    return compacted or value


def _compact_page_text(content: str) -> str:
    """Retain a page's title, opening text, dates, and access indicators."""
    if len(content) <= TOOL_TEXT_LIMIT:
        return content

    opening = content[:1400]
    interesting = []
    pattern = re.compile(
        r"published|publication|updated|last modified|\b20\d{2}\b|"
        r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
        r"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|"
        r"dec(?:ember)?)\b|hours? ago|minutes? ago|paywall|subscribe|subscriber",
        flags=re.IGNORECASE,
    )
    for line in content.splitlines():
        cleaned = line.strip()
        if cleaned and pattern.search(cleaned) and cleaned not in interesting:
            interesting.append(cleaned[:500])
        if sum(len(item) for item in interesting) >= 1300:
            break

    compacted = opening + "\n\nDATE/ACCESS EXCERPTS\n" + "\n".join(interesting)
    return compacted[:TOOL_TEXT_LIMIT]


def _compact_scrape_result(value):
    """Compact Bright Data scrape JSON while preserving per-URL evidence."""
    if not isinstance(value, list):
        return value

    compacted = []
    for item in value:
        if not isinstance(item, dict):
            continue
        new_item = {"status": item.get("status")}
        detail = item.get("value")
        if isinstance(detail, dict):
            new_item["value"] = {
                "url": detail.get("url"),
                "content": _compact_page_text(str(detail.get("content", ""))),
            }
        if item.get("reason") is not None:
            new_item["reason"] = str(item.get("reason"))[:500]
        compacted.append(new_item)
    return compacted


def compact_research_tool_response(tool, args, tool_context, tool_response):
    """Record source URLs and trim large MCP payloads before the next model call."""
    if tool.name not in MCP_TOOL_FILTER or not isinstance(tool_response, dict):
        return None

    raw_text = _tool_text(tool_response) or ""
    seen_urls = set(tool_context.state.get("temp:cveep_seen_urls", []))
    for value in TOOL_URL_PATTERN.findall(raw_text):
        seen_urls.add(value.rstrip(".,;"))
    for value in args.get("urls", []):
        if isinstance(value, str) and value.startswith(("http://", "https://")):
            seen_urls.add(value)
    single_url = args.get("url")
    if isinstance(single_url, str) and single_url.startswith(("http://", "https://")):
        seen_urls.add(single_url)
    tool_context.state["temp:cveep_seen_urls"] = sorted(seen_urls)

    if not raw_text:
        return None

    try:
        parsed = json.loads(raw_text)
    except (TypeError, ValueError):
        parsed = None

    if tool.name in {"search_engine", "search_engine_batch"} and parsed is not None:
        compact_text = json.dumps(_compact_search_result(parsed), ensure_ascii=False)
    elif tool.name == "scrape_batch" and parsed is not None:
        compact_text = json.dumps(_compact_scrape_result(parsed), ensure_ascii=False)
    elif tool.name == "scrape_as_markdown":
        compact_text = _compact_page_text(raw_text)
    else:
        compact_text = raw_text[:16000]

    print(
        f"Compacted {tool.name} response from {len(raw_text)} to "
        f"{len(compact_text)} characters"
    )
    return _replace_tool_text(tool_response, compact_text)


def _json_object_from_text(text: str) -> Optional[dict]:
    """Extract the final compact research JSON object from model text."""
    candidate = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", candidate, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        candidate = fence.group(1)
    try:
        value = json.loads(candidate)
    except (TypeError, ValueError):
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            value = json.loads(candidate[start:end + 1])
        except (TypeError, ValueError):
            return None
    return value if isinstance(value, dict) else None


def _normalized_url(value: str) -> str:
    return value.strip().rstrip("/.,;")


def story_lines_from_compact_json(text: str, seen_urls: set[str]) -> list[str]:
    """Validate compact model records in Python and return canonical email lines."""
    payload = _json_object_from_text(text)
    if not payload or not isinstance(payload.get("stories"), list):
        return []

    scan_window = get_vaccine_scan_window()
    normalized_seen_urls = {_normalized_url(url) for url in seen_urls}
    story_lines = []
    retained_urls = set()

    for record in payload["stories"]:
        if not isinstance(record, dict):
            continue

        outlet = str(record.get("outlet", "")).strip().strip("*")
        headline = str(record.get("headline", "")).strip().strip('"“”')
        url = str(record.get("url", "")).strip()
        publication_date = str(record.get("publication_date", "")).strip()
        if not outlet or not headline or not url.startswith(("http://", "https://")):
            continue
        if "\n" in outlet or "\n" in headline or any(char in headline for char in "[]"):
            continue
        if _normalized_url(url) not in normalized_seen_urls:
            continue
        if _normalized_url(url) in retained_urls:
            continue

        validation = validate_publication_timestamp(
            publication_date,
            scan_window["scan_start_et"],
            scan_window["scan_end_et"],
        )
        if not validation.get("eligible") or not validation.get("publication_date_verified"):
            continue

        access = str(record.get("access", "full")).strip().lower()
        if any(marker in access for marker in ("paywall", "subscriber", "subscription")):
            indicator = " [PAYWALL]"
        elif any(marker in access for marker in ("unavailable", "blocked")):
            indicator = " [FULL TEXT UNAVAILABLE]"
        else:
            indicator = ""

        date_value = datetime.fromisoformat(validation["published_date"]).date()
        story_lines.append(
            f"**{outlet}** – [{headline}]({url}){indicator} "
            f"({date_value.month}/{date_value.day})"
        )
        retained_urls.add(_normalized_url(url))

    return story_lines


def finalize_fast_research(callback_context: CallbackContext, llm_response: LlmResponse) -> Optional[LlmResponse]:
    """Replace compact research JSON with a deterministic, validated CVEEP email."""
    if not llm_response.content or not llm_response.content.parts:
        return None
    if any(part.function_call for part in llm_response.content.parts):
        return None

    text_parts = [part.text for part in llm_response.content.parts if part.text]
    if not text_parts:
        return None

    seen_urls = set(callback_context.state.get("temp:cveep_seen_urls", []))
    story_lines = story_lines_from_compact_json("".join(text_parts), seen_urls)
    final_email = build_cveep_email(story_lines)
    print(
        f"Built final email deterministically from {len(story_lines)} "
        "validated story records"
    )
    return LlmResponse(
        content=types.Content(role="model", parts=[types.Part(text=final_email)]),
        model_version=llm_response.model_version,
        finish_reason=llm_response.finish_reason,
        usage_metadata=llm_response.usage_metadata,
        grounding_metadata=llm_response.grounding_metadata,
    )


def optimized_research_instruction(_context) -> str:
    """Return the current scan dates plus a compact, bounded research procedure."""
    window = get_vaccine_scan_window()
    scan_start_date = datetime.fromisoformat(window["scan_start_et"]).date()
    query_after_date = scan_start_date - timedelta(days=1)
    return f"""
Run the CVEEP U.S. vaccine media scan now. The active publication dates are
{window['discover_start_date']} through {window['discover_end_date']} Eastern Time.
This is governed by: {window['window_rule']}.

Efficiency requirements:
1. Do not call a planning or date-validation tool. The dates above are authoritative.
2. Make one search_engine_batch call containing exactly five Google queries with geo_location "us". A second batch is allowed only to retry a failed required-outlet group. Use after:{query_after_date.isoformat()} and current-date terms in every query.
3. Across those five queries, cover:
   - Covid, Covid-19, flu, RSV, pneumococcal, vaccine, vaccines, vaccination, immunization, ACIP, and Advisory Committee on Immunization Practices.
   - "CDC" + "vaccine", "HHS" + "vaccine", and "RFK Jr." + "vaccine".
   - Washington Post, New York Times, Wall Street Journal, STAT, Healthbeat, KFF, Politico, ABC, CBS, Fox, NBC, CNN, and The Guardian.
   - San Francisco Chronicle, Los Angeles Times, Dallas Morning News, Chicago Tribune, Kansas City Star, Tampa Bay Times, Atlanta Journal-Constitution, other major regional outlets, AP, Reuters, PBS, The Hill, and major trade/science outlets.
4. Structure the five queries as: one broad keyword/federal query; one national, policy, and trade-outlet query; one television/general-interest query; one regional-outlet query; and one wire, public-media, and science/medical query. Use site: filters for outlet groups.
5. Search the newest/current-date coverage first. Then make at most one scrape_batch call with no more than five of the most important candidate URLs. Use one individual search or scrape only if a batch partially fails and the retry is essential. Do not scrape every story; search-result evidence is sufficient when it clearly supplies the headline, URL, outlet, and date or relative age.
6. A clearly stated original publication calendar date is sufficient; do not seek or validate exact times. An explicit relative age such as "4 hours ago" or "1 day ago" may be converted to the corresponding active scan date. Include only stories dated {window['discover_start_date']} through {window['discover_end_date']}. Never include 2024 or other older material.
7. Keep relevant paywalled stories when their headline, direct URL, outlet, and publication date are visible. Mark their access as "paywall". Use "unavailable" for another access failure and "full" otherwise.
8. Prioritize major U.S. vaccine policy, recommendations, safety, access, supply, and federal-agency developments. For a major national storyline, retain representative national, policy, and trade/science coverage when available. Deduplicate identical wire copies, but retain distinct reporting from different outlet types.
9. A story URL must have appeared in a live tool result in this run. Never invent or repair a headline, URL, outlet, date, or citation.

After the bounded search and scrape pass, output only this compact JSON shape, with no Markdown, audit, summaries, exclusions, timestamps, or commentary:
{{
  "stories": [
    {{
      "outlet": "Exact outlet",
      "headline": "Exact headline",
      "url": "https://direct-source-url",
      "publication_date": "YYYY-MM-DD",
      "access": "full|paywall|unavailable"
    }}
  ]
}}

Order the stories by importance first and recency second. If none qualify, return {{"stories": []}}.
"""


def create_optimized_researcher_agent():
    """Create the single-model CVEEP workflow used by the live application."""
    return Agent(
        name="web_research_agent",
        model=build_model(),
        description="Runs a fast U.S. vaccine media scan and returns a paste-ready CVEEP email",
        instruction=optimized_research_instruction,
        tools=[],
        include_contents="none",
        generate_content_config=types.GenerateContentConfig(
            temperature=0.1,
            max_output_tokens=6000,
            thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
        ),
        before_model_callback=check_researcher_tools,
        before_tool_callback=enforce_research_tool_budget,
        after_tool_callback=compact_research_tool_response,
        after_model_callback=finalize_fast_research,
    )


def create_planner_agent():
    return Agent(
        name="planner",
        model=build_model(),
        description="Plans a comprehensive daily U.S. vaccine news and web scan",
        instruction="""
        You plan the daily CVEEP U.S. vaccine media scan. The user may simply ask you to run the scan; they do not need to repeat the standing requirements below.

        1. Call get_vaccine_scan_window before planning. Use its exact Eastern Time freshness_start_et, scan_start_et, and scan_end_et timestamps in the plan. Never substitute a generic calendar-day window or a date inferred from model knowledge.
        2. Build a Google News-style general web/news sweep for relevant United States vaccine stories using all of these terms and combinations:
           - Covid
           - Covid-19
           - Flu
           - RSV
           - Pneumococcal
           - Vaccine
           - Vaccines
           - Vaccination
           - Immunization
           - Advisory Committee on Immunization Practices
           - ACIP
           - "CDC" + "vaccine"
           - "HHS" + "vaccine"
           - "RFK Jr." + "vaccine"
        3. Plan explicit, source-specific searches for every required outlet:
           - The Washington Post
           - The New York Times
           - The Wall Street Journal
           - STAT
           - Healthbeat
           - KFF
           - Politico
           - ABC News
           - CBS News
           - Fox News
           - NBC News
           - CNN
           - The Guardian
           - Major regional outlets, including the San Francisco Chronicle, Los Angeles Times, Dallas Morning News, Chicago Tribune, Kansas City Star, Tampa Bay Times, Atlanta Journal-Constitution, and other major state and regional publications
        4. Include searches capable of finding multiple perspectives on any major national vaccine-policy development:
           - a major national or general-interest outlet
           - a policy or health-policy outlet
           - a trade, industry, science, or medical outlet
        5. Create two ordered query tiers:
           - "fresh_queries": searches for stories published between freshness_start_et and scan_end_et, covering the most recent hour first
           - "window_queries": searches covering the remainder of the valid 24-hour or Monday scan window
        6. Every query must contain explicit current-date or recency language derived from the tool result, including Google date operators where useful. Never issue an undated general query for this task.
        7. Use enough discrete queries to cover every keyword family and every required outlet. Do not impose an arbitrary 3-5 query limit.
        8. Keep the focus on vaccine-related news relevant to the United States. Disease coverage is relevant only when it materially concerns vaccination, vaccine policy, access, safety, effectiveness, uptake, recommendations, regulation, manufacturing, or public-health response.
        9. Incorporate any narrower focus the user gives for the current run without dropping these standing checks unless the user explicitly changes them.

        Output only a JSON search plan with these top-level fields:
        - "scan_window": the complete object returned by get_vaccine_scan_window
        - "fresh_queries": an ordered array of concrete searches for the most recent hour
        - "window_queries": an ordered array of concrete searches for the rest of the valid scan window
        - "required_outlet_checks": an array naming every required national and regional outlet or outlet group
        - "coverage_checks": an array describing the national, policy, and trade/science perspectives required for major storylines
        Do not write the email or claim that any search has already been performed.
        """,
        tools=[get_vaccine_scan_window],
        output_key="search_plan"
    )

# Define researcher agent with improved tool guidance
def create_researcher_agent():
    return Agent(
        name="researcher",
        model=build_model(),
        description="Executes and verifies the daily U.S. vaccine media scan",
        instruction="""
        You perform the daily CVEEP U.S. vaccine media scan. Execute the planner's complete search plan below; do not merely describe how to search.

        PLANNER SEARCH PLAN
        {search_plan}

        Research procedure:
        1. Call get_vaccine_scan_window yourself immediately before searching. Use that live result's exact freshness_start_et, scan_start_et, scan_end_et, discover_start_date, and discover_end_date values. Compare it with the planner's window; if they differ, the live tool result wins and all searches must use it. On Mondays, use the Friday-at-11:00-a.m.-ET scan start returned by the tool. Never use the model's knowledge or a guessed current date.
        2. Search the most recent hour first with search_engine_batch using Google, United States localization, and explicit current-date/recency terms. Then cover the rest of the valid window with additional batched queries. Do not use discover; its long polling workflow is disabled for this agent. Do not run undated general searches.
        3. Use a bounded research pass: at most 3 search_engine_batch calls, 2 scrape_batch calls, 4 individual search_engine calls, and 4 individual scrape_as_markdown calls. Prefer the batch tools. Never retry a failed or timed-out call more than once, never poll manually, and never repeat a query that already returned usable results. When a tool budget is reached, finish with the verified material already collected.
        4. Do not search earlier periods to fill the email. An empty or short current result set is preferable to old material.
        5. For every plausibly relevant result:
           a. Preserve the direct source URL returned by a live search tool during this run.
           b. Use scrape_as_markdown or scrape_batch to read the source page. Use scraping_browser tools only as a fallback when they are available and the page requires interaction.
           c. Verify the exact headline, outlet, and original publication date from the source page or explicit search-result metadata. The calendar date is sufficient; a specific publication time and timezone are not required. If a precise timestamp is plainly available, you may retain it, but do not spend extra calls trying to obtain one.
           d. Call validate_publication_timestamp with either the verified ISO date (YYYY-MM-DD) or a verified ISO timestamp and the exact scan boundaries. A story is eligible when the tool returns eligible=true and publication_date_verified=true.
           e. Accept a clearly stated original publication date without a time. Treat a missing year, an ambiguous date, an "updated" date without an original publication date, or a guessed/inferred date as unverified and exclude it from STORIES.
        6. If an article is paywalled, blocked, unavailable, or otherwise cannot be fully scraped, do not silently discard it. It may remain eligible when the live search result supplies the headline, outlet, direct URL, and an explicit original publication date. A specific time is not required. Validate the ISO date with validate_publication_timestamp. Set access_status to "paywall" when a subscription, subscriber-only, or paywall notice prevents full access. Set access_status to "full text unavailable" for other access failures. Do not infer article details that were not visible.
        7. Reject every result outside the scan window, including seemingly relevant or high-ranking stories from 2024 or any other old period. Never use an old article as background, a substitute, or a way to increase the story count.
        8. Identify major national vaccine-policy storylines active during the scan window. Retain multiple representative, non-identical stories when available: at least one national/general-interest source, one policy or health-policy source, and one trade/industry/science/medical source.
        9. Order eligible candidates in two tiers: last_hour first, followed by rest_of_scan_window. Within each tier, rank importance first and recency second. National vaccine-policy changes, federal agency action, safety or recommendation changes, and major access or supply developments generally outrank local features or routine announcements.
        10. Deduplicate substantially identical versions of the same wire story, but do not collapse distinct reporting or analysis from different outlet types on a major storyline.
        11. Explicitly audit The Washington Post, The New York Times, The Wall Street Journal, STAT, Healthbeat, KFF, Politico, ABC News, CBS News, Fox News, NBC News, CNN, The Guardian, and the planned regional outlets before finishing. Record whether each had a relevant in-window story and the query used to check it. Include relevant required-outlet coverage unless it is substantially identical to a wire item already retained.
        12. Never invent or reconstruct a headline, URL, publication date, outlet, quotation, journal citation, or article detail. A URL is eligible only if it actually appeared in a live search or browsing tool result during this run. Prefer the publisher's direct article URL over an aggregator or search redirect.

        Return structured research findings, not the final email. Include:
        - the exact scan window
        - a freshness-tiered STORIES list with outlet, exact headline, direct URL, original publication date, access_status, storyline, outlet_type, and the complete validation object returned by validate_publication_timestamp. Include published_at_et only when the source plainly supplies a precise timestamp.
        - a MAJOR STORYLINES list showing whether the national, policy, and trade/science outlet-type checks were satisfied
        - a REQUIRED OUTLET AUDIT listing every required outlet or regional group, whether relevant in-window coverage was found, the query used, and any retained story URL
        - a DUPLICATES/EXCLUSIONS list with brief reasons, including every otherwise relevant result rejected for an old, missing, ambiguous, or unverified publication date

        Every story URL and publication date in the findings must be traceable to the tools used in this run. If no story passes publication-date validation, explicitly return "NO VERIFIED IN-WINDOW STORIES" and do not substitute older material.
        """,
        before_model_callback=check_researcher_tools,
        before_tool_callback=enforce_research_tool_budget,
        tools=[get_vaccine_scan_window, validate_publication_timestamp],
        output_key="research_findings"
    )

# Define publisher agent with clear instruction
def create_publisher_agent():
    return Agent(
        name="publisher",
        model=build_model(),
        description="Formats verified vaccine coverage as a paste-ready CVEEP media-monitoring email",
        instruction="""
        You are the final editor for the CVEEP daily vaccine media-monitoring email. Produce the finished email from the verified research findings below.

        VERIFIED RESEARCH FINDINGS
        {research_findings}

        Selection rules:
        1. Call get_vaccine_scan_window immediately before publishing. Its live dates control the subject, date line, and eligibility checks. If the findings contain a different or stale window, do not trust it.
        2. Independently call validate_publication_timestamp for every proposed story using its original publication date or timestamp and the live scan boundaries. A date in YYYY-MM-DD format is sufficient. Include only relevant U.S. vaccine stories for which this final check returns eligible=true and publication_date_verified=true. Never copy or trust an eligibility claim without performing this check, and never include an item merely because the researcher discussed it elsewhere in the findings.
        3. Reject every story whose publication date is outside the active scan dates, including stories from 2024 or any other old period. Never use older material to fill space. If no story passes validation, follow the no-results rule below.
        4. List the last_hour freshness tier first, followed by rest_of_scan_window. Within each tier, prioritize importance first and recency second.
        5. If a major national vaccine-policy storyline is present, include representative non-duplicative coverage across outlet types when available: at least one national/general-interest outlet, one policy or health-policy outlet, and one trade/industry/science/medical outlet.
        6. Include eligible coverage found in the required-outlet audit unless it is clearly duplicative of a substantially identical wire item already listed.
        7. Include validated access-limited stories instead of silently dropping them. After the Markdown headline link and before the date, add "[PAYWALL]" when access_status indicates a paywall, subscription, or subscriber-only access. For other access failures, add "[FULL TEXT UNAVAILABLE]" in the same position. Add no separate explanation. Example: **Outlet** – [Headline](URL) [PAYWALL] (8/13)
        8. Use only the exact outlet, headline, original publication date, and URL supplied in an eligible STORIES entry. Never invent, repair, guess, or supplement a citation. Never output a URL that does not appear in those findings.
        9. If the findings say "NO VERIFIED IN-WINDOW STORIES," contain a tool-initialization failure, or contain no STORIES entry that passes your independent validation, put this single sentence in place of all story lines: "No verified vaccine-related stories were found within the current scan window." Do not output older stories.

        REQUIRED OUTPUT FORMAT
        Use exactly this structure and spacing, replacing bracketed placeholders with verified values:

        Subject: CVEEP Media Monitoring – [Month Day]

        Good morning,

        Below are today’s vaccine-related stories.

        --

        [Month Day, Year]

        **Outlet** – [Hyperlinked headline](full URL) (month/day)
        **Outlet** – [Hyperlinked headline](full URL) (month/day)
        **Outlet** – [Hyperlinked headline](full URL) (month/day)

        --

        Please let me know if you need any additional information.

        Thanks!

        Formatting rules and final check:
        1. Output only the email. Do not add notes, a preface, a memo, a report, a QA audit, or text after the closing.
        2. The story title itself must be the clickable Markdown hyperlink. Bold only the outlet name.
        3. Every story line must follow this pattern: **Outlet** – [Hyperlinked headline](URL) (month/day). For an access-limited story, the only permitted variation is **Outlet** – [Hyperlinked headline](URL) [PAYWALL] (month/day) or **Outlet** – [Hyperlinked headline](URL) [FULL TEXT UNAVAILABLE] (month/day).
        4. Do not add section headers such as "Top Story," "Major Storyline," "National," "Regional," "Other Coverage," "References," or "QA Check."
        5. Do not add bullets, numbering, summaries, commentary, rationale, or explanations around the story list.
        6. Do not output bare URLs or HTML anchor tags. The only URLs must be Markdown link destinations attached to headlines.
        7. Match the greeting, divider lines, blank-line spacing, and closing shown above so the result can be pasted directly into an email without cleanup.
        8. If sample CVEEP emails are supplied in the conversation or source material, match their formatting over any conflicting default style while preserving the verified-source rules.
        9. Write formulas, units, and numbers as plain text. Never use LaTeX, dollar-sign math delimiters, or backslash commands. Use Unicode subscripts and superscripts when needed. Use plain hyphens and en dashes directly rather than escape sequences. Do not draw ASCII or text-art diagrams. Only use actual URLs from the researcher's findings and never invent citations.
        """,
        tools=[get_vaccine_scan_window, validate_publication_timestamp],
        after_model_callback=enforce_publisher_output,
        output_key="final_document"
    )

# Create a single initialization function that leverages the EXISTING event loop
async def initialize_mcp_tools():
    """Initialize MCP tools using the existing event loop."""
    global _mcp_tools, _exit_stack, _initialized, _initialization_in_progress, _initialization_error
    
    if _initialized:
        return _mcp_tools
    
    with _init_lock:
        if _initialized:
            return _mcp_tools
            
        if _initialization_in_progress:
            while _initialization_in_progress:
                await asyncio.sleep(0.1)
            return _mcp_tools
        
        _initialization_in_progress = True
    
    try:
        from google.adk.tools.mcp_tool.mcp_toolset import (
            MCPToolset,
            StdioConnectionParams,
            StdioServerParameters,
        )
        
        print("Connecting to Bright Data MCP...")
        mcp_environment = get_bright_data_environment()
        toolset = MCPToolset(
            connection_params=StdioConnectionParams(
                server_params=StdioServerParameters(
                    command='npx',
                    args=["-y", "@brightdata/mcp"],
                    env=mcp_environment,
                ),
                timeout=60.0,
            ),
            tool_filter=MCP_TOOL_FILTER,
        )
        tools = await toolset.get_tools()
        print(f"MCP Toolset created successfully with {len(tools)} tools")
        
        _mcp_tools = tools
        _exit_stack = toolset
        _initialization_error = None
        
        import atexit
        
        def cleanup_mcp():
            global _exit_stack
            if _exit_stack:
                print("Closing MCP server connection...")
                try:

                    loop = asyncio.new_event_loop()
                    loop.run_until_complete(_exit_stack.close())
                    loop.close()
                    print("MCP server connection closed successfully.")
                except Exception as e:
                    print(f"Error closing MCP connection: {e}")
                finally:
                    _exit_stack = None
        
        atexit.register(cleanup_mcp)
        
        _initialized = True
        
        root_agent.tools = list(tools)
        print(f"Successfully added {len(tools)} MCP tools to the optimized researcher")
        tool_names = [tool.name for tool in tools[:5]]
        print(f"Available tools include: {', '.join(tool_names)}")
                
        print("MCP initialization complete!")
        return tools
        
    except Exception as e:
        _initialization_error = str(e)
        print(f"Error initializing MCP tools: {e}")
        return None
    finally:
        _initialization_in_progress = False


async def wait_for_initialization():
    """Wait for MCP initialization to complete."""
    global _initialized
    
    if not _initialized:
        print("Starting initialization in callback...")
        await initialize_mcp_tools()
    
    return _initialized

async def check_researcher_tools(
    callback_context: CallbackContext, llm_request: LlmRequest
) -> Optional[LlmResponse]:
    global _mcp_tools, _initialized, _initialization_error
    
    if _initialization_error:
        return LlmResponse(
            content=types.Content(
                role="model",
                parts=[types.Part(text=f"LIVE RESEARCH TOOLS UNAVAILABLE: {_initialization_error}")]
            )
        )
    
    if not _initialized:
        print("Researcher agent needs tools - initializing before live search")
        tools = await initialize_mcp_tools()
        if tools is None:
            error_message = _initialization_error or "unknown MCP initialization error"
            return LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[types.Part(text=f"LIVE RESEARCH TOOLS UNAVAILABLE: {error_message}")]
                )
            )

        print("Research tools initialized")

    tools = _mcp_tools or []
    missing_tools = [
        tool for tool in tools if tool.name not in llm_request.tools_dict
    ]
    if missing_tools:
        llm_request.append_tools(missing_tools)
        print(f"Attached {len(missing_tools)} research tools to the active model request")

    return None

root_agent = create_optimized_researcher_agent()

print("Optimized single-agent structure created. MCP tools will initialize on first use.")
