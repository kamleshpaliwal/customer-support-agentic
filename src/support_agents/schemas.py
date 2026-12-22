"""Typed contracts shared by the graph, agents, and MCP adapters."""

import re
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class Intent(StrEnum):
    FINANCE = "finance"
    ACADEMIC = "academic"
    BOTH = "both"  # one question with a fee part and an academic part
    CLARIFICATION = "clarification"
    UNSUPPORTED = "unsupported"


class FeeLookupRequest(BaseModel):
    board: str = Field(min_length=1, max_length=50)
    standard: str = Field(min_length=1, max_length=30)
    academic_year: str = Field(pattern=r"^[0-9]{4}-[0-9]{4}$")

    @field_validator("board", "standard", mode="before")
    @classmethod
    def strip_lookup_text(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value

    @field_validator("standard")
    @classmethod
    def normalize_numeric_standard(cls, value: str) -> str:
        """Accept supported standards and normalize them to the seeded `Class N` form."""
        match = re.fullmatch(
            r"(?:(?:class|standard|grade)\s*)?(10|[1-9])", value, re.IGNORECASE
        )
        if not match:
            raise ValueError("Standard must identify a class from 1 to 10.")
        return f"Class {int(match.group(1))}"

    @field_validator("academic_year")
    @classmethod
    def require_consecutive_years(cls, value: str) -> str:
        start, end = (int(part) for part in value.split("-"))
        if end != start + 1:
            raise ValueError("Academic year must contain consecutive years, e.g. 2026-2027")
        return value


BillingFrequency = Literal["annual", "monthly", "quarterly", "term", "one_time"]
ALL_BOARDS = "All boards"


class FeeListingRequest(BaseModel):
    """Ask which fees are charged with a given billing frequency (every filter is optional)."""

    billing_frequency: BillingFrequency
    board: str | None = Field(default=None, max_length=50)
    standard: str | None = None
    academic_year: str | None = Field(default=None, pattern=r"^[0-9]{4}-[0-9]{4}$")
    all_boards: bool = False  # the user chose "All boards", so do not ask again

    @field_validator("board", "standard", "academic_year", mode="before")
    @classmethod
    def blank_means_unspecified(cls, value: object) -> object:
        if isinstance(value, str):
            value = value.strip()
        return value or None

    @field_validator("standard")
    @classmethod
    def normalize_standard(cls, value: str | None) -> str | None:
        return None if value is None else FeeLookupRequest.normalize_numeric_standard(value)

    @field_validator("academic_year")
    @classmethod
    def consecutive_years(cls, value: str | None) -> str | None:
        return None if value is None else FeeLookupRequest.require_consecutive_years(value)


class IntentDecision(BaseModel):
    intent: Intent
    rationale: str = Field(description="Brief routing rationale; do not include hidden chain of thought.")
    clarification_question: str | None = None
    fee_lookup: FeeLookupRequest | None = None
    fee_listing: FeeListingRequest | None = None
    academic_query: str | None = Field(
        default=None, description="Only the academic part of a question that also asks about fees."
    )


def with_class(academic_query: str, standard: str | None) -> str:
    """Name the class in the academic part when the user only stated it next to the fees."""
    standard = (standard or "").strip()
    if not standard or re.search(
        r"\b(?:class|standard|grade|std)\b\.?\s*\d|\b\d{1,2}(?:st|nd|rd|th)\b",
        academic_query,
        re.IGNORECASE,
    ):
        return academic_query
    label = f"Class {standard}" if standard.isdigit() else standard
    return f"{academic_query} ({label})"


class Evidence(BaseModel):
    source: str
    detail: str


class ToolCallRecord(BaseModel):
    name: str
    arguments: dict[str, str]


class FeeItem(BaseModel):
    fee_type: str
    amount: str = Field(description="Exact monetary amount as a decimal string.")
    currency: str
    billing_frequency: str


class FeeLookupResult(BaseModel):
    found: bool
    board: str
    standard: str
    academic_year: str
    fee_items: list[FeeItem]
    total_amount: str | None = Field(
        description="Exact sum when all components share currency and billing frequency; otherwise null."
    )
    currency: str | None
    billing_frequency: str | None
    message: str
    board_candidates: list[str] = Field(default_factory=list)


class FeeListItem(BaseModel):
    board: str
    standard: str
    academic_year: str
    fee_type: str
    amount: str = Field(description="Exact monetary amount as a decimal string.")
    currency: str


class FeeListResult(BaseModel):
    billing_frequency: BillingFrequency
    items: list[FeeListItem] = Field(default_factory=list)
    total_matches: int = 0
    truncated: bool = False
    boards: list[str] = Field(
        default_factory=list,
        description="Boards that have fees with this frequency under the other filters.",
    )
    message: str


class AcademicSearchMatch(BaseModel):
    content: str
    source: str
    page: int | None = None
    page_end: int | None = None
    standard: str | None = None
    subject: str | None = None
    similarity_score: float = Field(ge=-1.0, le=1.0)


class AcademicSearchResult(BaseModel):
    matches: list[AcademicSearchMatch] = Field(default_factory=list)
    message: str
    language: Literal["English", "Hindi"] | None = None
    elicitation_cancelled: bool = False


class SpecialistResult(BaseModel):
    specialist: str
    answer: str
    evidence: list[Evidence] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    tool_failed: bool = False  # an MCP tool call failed, so the answer is only an apology
    needs_follow_up: bool = False
    follow_up_options: list[str] = Field(default_factory=list)
    diagnostics: dict[str, float] = Field(default_factory=dict)


class SupportRequest(BaseModel):
    request_id: str
    user_id: str
    query: str = Field(min_length=1, max_length=20_000)


class SupportResponse(BaseModel):
    request_id: str
    answer: str
    intent: Intent
    limitations: list[str] = Field(default_factory=list)
