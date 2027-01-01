"""Read-only MCP server for retrieving fee schedules from PostgreSQL."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from decimal import Decimal
import logging
import re
from typing import Annotated, Literal, cast

import asyncpg
from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.server.mcpserver import (
    AcceptedElicitation,
    Elicit,
    ElicitationResult,
    Resolve,
)
from pydantic import BaseModel, Field

from support_agents.db.connection import create_pool
from support_agents.db.reads import fetch_with_retry
from support_agents.embeddings import Embedder, create_embedder
from support_agents.reranking import get_reranker
from support_agents.retrieval import search_passages
from support_agents.schemas import (
    AcademicSearchResult,
    FeeListItem,
    FeeListResult,
    FeeItem,
    FeeLookupResult,
)
from support_agents.settings import get_settings

logger = logging.getLogger(__name__)

_NUMERIC_STANDARD = re.compile(
    r"(?:(?:class|standard|grade)\s*)?(\d{1,2})", re.IGNORECASE
)
_BOOK_LANGUAGE = re.compile(r"\b(english|hindi)\b", re.IGNORECASE)


class BookLanguageChoice(BaseModel):
    language: Literal["English", "Hindi"] = Field(
        description="Language for the requested book recommendations."
    )


def resolve_book_language(
    query: str, document_type: str
) -> BookLanguageChoice | Elicit[BookLanguageChoice]:
    """Ask the user which supported language they want for book recommendations."""
    if document_type != "book_recommendations":
        return BookLanguageChoice(language="English")

    mentioned = {match.title() for match in _BOOK_LANGUAGE.findall(query)}
    if len(mentioned) == 1:
        return BookLanguageChoice(language=next(iter(mentioned)))

    return Elicit(
        "Which language should I use for the book recommendations? Choose English or Hindi.",
        BookLanguageChoice,
    )


@dataclass
class AppContext:
    pool: asyncpg.Pool
    embedder: Embedder


async def _warn_if_no_vectors_for(pool: asyncpg.Pool, model: str) -> None:
    """Searches only match vectors from the configured model, so none stored means no answers."""
    indexed = await pool.fetchval(
        "SELECT count(*) FROM academic_documents WHERE embedding_model = $1", model
    )
    if indexed == 0:
        logger.warning(
            "No academic documents are indexed with embedding model %r; academic search will "
            "find nothing until they are re-ingested with this model.",
            model,
        )


@asynccontextmanager
async def server_lifespan(_: MCPServer) -> AsyncIterator[AppContext]:
    pool = await create_pool(for_mcp=True)
    if get_settings().academic_rerank_enabled:
        # Load the model now so the first search does not pay for it (or hit the tool timeout).
        await get_reranker().warm_up()
    try:
        embedder = create_embedder()
        await _warn_if_no_vectors_for(pool, embedder.model)
        yield AppContext(pool=pool, embedder=embedder)
    finally:
        await pool.close()


mcp = MCPServer(
    "support-fees",
    instructions="Read-only fee lookup by education board, standard, and academic year.",
    lifespan=server_lifespan,
)


@mcp.tool()
async def get_fees(
    board: Annotated[
        str, Field(min_length=1, max_length=50, description="Education board, e.g. CBSE")
    ],
    standard: Annotated[
        str, Field(min_length=1, max_length=30, description="Standard, e.g. Class 10")
    ],
    academic_year: Annotated[
        str,
        Field(
            pattern=r"^[0-9]{4}-[0-9]{4}$",
            description="Academic year in YYYY-YYYY format, e.g. 2026-2027",
        ),
    ],
    ctx: Context,
) -> FeeLookupResult:
    """Look up recorded fee components for a board, standard, and academic year."""

    normalized_board = board.strip()
    normalized_standard = standard.strip()
    standard_match = _NUMERIC_STANDARD.fullmatch(normalized_standard)
    if standard_match:
        normalized_standard = f"Class {int(standard_match.group(1))}"
    if not normalized_board or not normalized_standard:
        return FeeLookupResult(
            found=False,
            board=board,
            standard=standard,
            academic_year=academic_year,
            fee_items=[],
            total_amount=None,
            currency=None,
            billing_frequency=None,
            message="Board and standard must contain non-whitespace characters.",
        )
    start_year, end_year = (int(part) for part in academic_year.split("-"))
    if end_year != start_year + 1:
        return FeeLookupResult(
            found=False,
            board=normalized_board,
            standard=normalized_standard,
            academic_year=academic_year,
            fee_items=[],
            total_amount=None,
            currency=None,
            billing_frequency=None,
            message="Academic year must contain consecutive years, such as 2026-2027.",
        )

    app_context = cast(AppContext, ctx.request_context.lifespan_context)
    pool = app_context.pool
    rows = await fetch_with_retry(
        pool,
        """
        SELECT fee_type, amount, currency, billing_frequency
        FROM fees
        WHERE lower(board) = lower($1)
          AND lower(standard) = lower($2)
          AND academic_year = $3
        ORDER BY fee_type
        """,
        normalized_board,
        normalized_standard,
        academic_year,
        timeout=10,
    )

    if not rows:
        candidate_rows = await fetch_with_retry(
            pool,
            """
            SELECT DISTINCT board
            FROM fees
            WHERE lower(standard) = lower($2)
              AND academic_year = $3
              AND (
                    strpos(lower(board), lower($1)) > 0
                    OR strpos(lower($1), lower(board)) > 0
              )
            ORDER BY board
            LIMIT 5
            """,
            normalized_board,
            normalized_standard,
            academic_year,
            timeout=10,
        )
        board_candidates = [row["board"] for row in candidate_rows]
        message = "No fee record was found for the requested board, standard, and academic year."
        if board_candidates:
            message = (
                "No exact board match was found. Similar board records are available; "
                "ask the user to confirm a candidate before looking it up."
            )
        return FeeLookupResult(
            found=False,
            board=normalized_board,
            standard=normalized_standard,
            academic_year=academic_year,
            fee_items=[],
            total_amount=None,
            currency=None,
            billing_frequency=None,
            message=message,
            board_candidates=board_candidates,
        )

    currencies = {row["currency"].strip() for row in rows}
    items = [
        FeeItem(
            fee_type=row["fee_type"],
            amount=format(Decimal(row["amount"]), ".2f"),
            currency=row["currency"].strip(),
            billing_frequency=row["billing_frequency"],
        )
        for row in rows
    ]
    frequencies = {row["billing_frequency"] for row in rows}
    if len(currencies) != 1 or len(frequencies) != 1:
        return FeeLookupResult(
            found=True,
            board=normalized_board,
            standard=normalized_standard,
            academic_year=academic_year,
            fee_items=items,
            total_amount=None,
            currency=None,
            billing_frequency=None,
            message=(
                "Fee components use different currencies or billing frequencies; "
                "a combined total cannot be calculated."
            ),
        )

    currency = currencies.pop()
    total = sum((Decimal(row["amount"]) for row in rows), start=Decimal("0.00"))
    return FeeLookupResult(
        found=True,
        board=normalized_board,
        standard=normalized_standard,
        academic_year=academic_year,
        fee_items=items,
        total_amount=format(total, ".2f"),
        currency=currency,
        billing_frequency=frequencies.pop(),
        message="Fee records found.",
    )


MAX_FEE_LIST_ROWS = 50


@mcp.tool()
async def list_fees_by_frequency(
    billing_frequency: Annotated[
        Literal["annual", "monthly", "quarterly", "term", "one_time"],
        Field(description="How often the fee is charged."),
    ],
    ctx: Context,
    board: Annotated[str | None, Field(max_length=50, description="Limit to one board.")] = None,
    standard: Annotated[str | None, Field(max_length=30, description="Limit to one class.")] = None,
    academic_year: Annotated[
        str | None, Field(pattern=r"^[0-9]{4}-[0-9]{4}$", description="Limit to one year.")
    ] = None,
) -> FeeListResult:
    """List fee records charged with the given billing frequency (read-only, capped)."""
    normalized_board = board.strip() if board and board.strip() else None
    normalized_standard = standard.strip() if standard and standard.strip() else None
    if normalized_standard:
        standard_match = _NUMERIC_STANDARD.fullmatch(normalized_standard)
        if standard_match:
            normalized_standard = f"Class {int(standard_match.group(1))}"

    app_context = cast(AppContext, ctx.request_context.lifespan_context)
    filters = """
        WHERE billing_frequency = $1
          AND ($2::text IS NULL OR lower(board) = lower($2))
          AND ($3::text IS NULL OR lower(standard) = lower($3))
          AND ($4::text IS NULL OR academic_year = $4)
    """
    args = (billing_frequency, normalized_board, normalized_standard, academic_year)
    rows = await fetch_with_retry(
        app_context.pool,
        f"""
        SELECT board, standard, academic_year, fee_type, amount, currency,
               count(*) OVER () AS total
        FROM fees {filters}
        ORDER BY board,
                 NULLIF(regexp_replace(standard, '[^0-9]', '', 'g'), '')::INTEGER NULLS LAST,
                 standard, academic_year, fee_type
        LIMIT {MAX_FEE_LIST_ROWS}
        """,
        *args,
        timeout=10,
    )
    boards = [
        row["board"]
        for row in await fetch_with_retry(
            app_context.pool,
            f"SELECT DISTINCT board FROM fees {filters} ORDER BY board", *args, timeout=10
        )
    ]
    total = rows[0]["total"] if rows else 0
    label = billing_frequency.replace("_", " ")
    return FeeListResult(
        billing_frequency=billing_frequency,
        items=[
            FeeListItem(
                board=row["board"],
                standard=row["standard"],
                academic_year=row["academic_year"],
                fee_type=row["fee_type"],
                amount=format(Decimal(row["amount"]), ".2f"),
                currency=row["currency"].strip(),
            )
            for row in rows
        ],
        total_matches=total,
        truncated=total > len(rows),
        boards=boards,
        message=(
            f"Found {total} {label} fee records."
            if total
            else f"No {label} fee records were found for these filters."
        ),
    )


@mcp.tool()
async def search_academic_documents(
    query: Annotated[
        str,
        Field(min_length=1, max_length=2000, description="Academic question to search for"),
    ],
    ctx: Context,
    language: Annotated[
        ElicitationResult[BookLanguageChoice], Resolve(resolve_book_language)
    ],
    limit: Annotated[int, Field(ge=1, le=10, description="Maximum number of relevant passages")] = 4,
    document_type: Annotated[
        Literal["syllabus", "book_recommendations"],
        Field(description="Academic source type to search."),
    ] = "syllabus",
) -> AcademicSearchResult:
    """Find relevant passages from the selected ingested academic source."""
    if document_type == "book_recommendations":
        if not isinstance(language, AcceptedElicitation):
            return AcademicSearchResult(
                matches=[],
                message="The user cancelled the book-language question.",
                elicitation_cancelled=True,
            )
        selected_language = language.data.language
    else:
        selected_language = None

    normalized_query = query.strip()
    if not normalized_query:
        return AcademicSearchResult(matches=[], message="Search query must not be blank.")

    app_context = cast(AppContext, ctx.request_context.lifespan_context)
    matches = await search_passages(
        app_context.pool,
        app_context.embedder,
        query=normalized_query,
        document_type=document_type,
        language=selected_language,
        limit=limit,
    )
    message = (
        "Relevant passages found."
        if matches
        else "No sufficiently relevant academic passage was found in the indexed guide."
    )
    return AcademicSearchResult(
        matches=matches,
        message=message,
        language=selected_language,
    )


if __name__ == "__main__":
    settings = get_settings()
    if settings.mcp_transport == "stdio":
        mcp.run()
    elif settings.mcp_transport == "streamable-http":
        mcp.run(transport="streamable-http", host=settings.mcp_host, port=settings.mcp_port)
    else:
        raise ValueError("MCP_TRANSPORT must be 'stdio' or 'streamable-http'.")
