"""Tests for `index_corpus` and `delete_unrecorded_rows` in vectorstore/indexing.py.

Each test gets its own throwaway database, `DeterministicFakeEmbedding`, and
a record manager from `open_record_manager`. The table comes from
`store.create_table`. No Ollama is needed.
"""

import asyncio
import re
from collections.abc import Iterator, Sequence

import psycopg
import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings
from langchain_postgres import PGEngine, PGVectorStore
from psycopg import sql

from profile_rag.vectorstore import indexing, store
from profile_rag.vectorstore.models import EmbeddingModel, OllamaModel

SMALL = OllamaModel(
    key="small-8",
    ollama_tag="small:8",
    digest="0" * 64,
    dimensions=8,
    table_name="chunks_small_8",
    document_prefix="",
    query_prefix="",
    max_words=1000,
)
OTHER = OllamaModel(
    key="other-8",
    ollama_tag="other:8",
    digest="1" * 64,
    dimensions=8,
    table_name="chunks_other_8",
    document_prefix="",
    query_prefix="",
    max_words=1000,
)

Counts = dict[str, int]


def _new_store(engine: PGEngine, model: EmbeddingModel, embeddings: Embeddings) -> PGVectorStore:
    store.create_table(engine, model, embeddings)
    return store.open_index_store(engine, model, embeddings)


class Table:
    """One model's store and record manager, plus ways to read its rows."""

    def __init__(self, engine: PGEngine, url: str, model: EmbeddingModel) -> None:
        self.url = url
        self.model = model
        embeddings = DeterministicFakeEmbedding(size=model.dimensions)
        self.store = _new_store(engine, model, embeddings)
        self.record_manager = indexing.open_record_manager(model, url)

    def run(self, docs: list[Document]) -> Counts:
        result = indexing.index_corpus(docs, self.store, self.record_manager)
        return {
            "num_added": result["num_added"],
            "num_updated": result["num_updated"],
            "num_skipped": result["num_skipped"],
            "num_deleted": result["num_deleted"],
        }

    def rows(self) -> list[tuple[str, str, str]]:
        """(langchain_id, source_id, chunk_id) of every row, by chunk_id."""
        with psycopg.connect(self.url) as conn:
            return conn.execute(
                sql.SQL(
                    "SELECT langchain_id, source_id, chunk_id FROM {} ORDER BY chunk_id"
                ).format(sql.Identifier(self.model.table_name))
            ).fetchall()

    def chunk_ids(self) -> list[str]:
        return [chunk_id for _, _, chunk_id in self.rows()]

    def run_killed_before_recording(self, docs: list[Document]) -> None:
        """Run `docs`, killed after the rows are written and before their keys are recorded.

        `index()` writes a batch with `add_documents`, then records its keys
        with `update(..., group_ids=...)`. An earlier `update` call, without
        `group_ids`, only refreshes the rows that did not change.
        """
        real_update = self.record_manager.update

        def update(
            keys: Sequence[str],
            group_ids: Sequence[str | None] | None = None,
            time_at_least: float | None = None,
        ) -> None:
            if group_ids is not None:
                raise KeyboardInterrupt
            real_update(keys, time_at_least=time_at_least)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(self.record_manager, "update", update)
            with pytest.raises(KeyboardInterrupt):
                self.run(docs)


@pytest.fixture
def engine(empty_database_url: str) -> Iterator[PGEngine]:
    engine = PGEngine.from_connection_string(url=empty_database_url)
    yield engine
    asyncio.run(engine.close())


@pytest.fixture
def table(engine: PGEngine, empty_database_url: str) -> Table:
    return Table(engine, empty_database_url, SMALL)


def chunk(source_id: str, letter: str, text: str) -> Document:
    chunk_id = f"{source_id}:v1:{letter}"
    return Document(
        page_content=text,
        metadata={
            "source_id": source_id,
            "chunk_id": chunk_id,
            "attribution": "self_authored",
            "visibility": "public",
            "title": source_id,
            "heading_path": [],
            "ordinal": ord(letter) - ord("a"),
        },
        id=chunk_id,
    )


RESUME = [
    chunk("resume-2026", "a", "Dana Whitlock, backend engineer."),
    chunk("resume-2026", "b", "Moved four services to a PostgreSQL queue."),
]
README = [
    chunk("lantern-queue", "a", "lantern-queue is a job queue on PostgreSQL."),
    chunk("lantern-queue", "b", "Install it with pip."),
]
CORPUS = RESUME + README


def counts(added: int = 0, updated: int = 0, skipped: int = 0, deleted: int = 0) -> Counts:
    return {
        "num_added": added,
        "num_updated": updated,
        "num_skipped": skipped,
        "num_deleted": deleted,
    }


def test_first_run_adds_every_chunk(table: Table) -> None:
    assert table.run(CORPUS) == counts(added=4)
    assert table.chunk_ids() == sorted(doc.metadata["chunk_id"] for doc in CORPUS)


def test_second_run_adds_nothing(table: Table) -> None:
    table.run(CORPUS)
    before = table.rows()
    assert table.run(CORPUS) == counts(skipped=4)
    assert table.rows() == before


def test_row_ids_are_sha256_hashes_not_chunk_ids(table: Table) -> None:
    table.run(CORPUS)
    for row_id, _, chunk_id in table.rows():
        assert re.fullmatch(r"[0-9a-f]{64}", row_id), row_id
        assert row_id != chunk_id


def test_no_sha1_warning(table: Table, recwarn: pytest.WarningsRecorder) -> None:
    table.run(CORPUS)
    assert not [w for w in recwarn if "SHA-1" in str(w.message)]


def test_an_edited_chunk_replaces_one_row(table: Table) -> None:
    table.run(CORPUS)
    old = dict((chunk_id, row_id) for row_id, _, chunk_id in table.rows())
    edited = chunk("lantern-queue", "a", "lantern-queue is a job queue for PostgreSQL 18.")
    assert table.run([*RESUME, edited, README[1]]) == counts(added=1, skipped=3, deleted=1)
    new = dict((chunk_id, row_id) for row_id, _, chunk_id in table.rows())
    assert set(new) == set(old)
    assert new["lantern-queue:v1:a"] != old["lantern-queue:v1:a"]
    assert {k: v for k, v in new.items() if k != "lantern-queue:v1:a"} == {
        k: v for k, v in old.items() if k != "lantern-queue:v1:a"
    }


def test_changed_metadata_replaces_the_row(table: Table) -> None:
    table.run(CORPUS)
    retitled = chunk("lantern-queue", "b", "Install it with pip.")
    retitled.metadata["title"] = "README"
    assert table.run([*RESUME, README[0], retitled]) == counts(added=1, skipped=3, deleted=1)


def test_a_source_that_loses_approval_loses_its_rows(table: Table) -> None:
    table.run(CORPUS)
    assert table.run(RESUME) == counts(skipped=2, deleted=2)
    assert {source_id for _, source_id, _ in table.rows()} == {"resume-2026"}


def test_a_new_source_is_added_without_touching_the_others(table: Table) -> None:
    table.run(RESUME)
    assert table.run(CORPUS) == counts(added=2, skipped=2)


def test_an_empty_corpus_empties_the_table(table: Table) -> None:
    table.run(CORPUS)
    assert table.run([]) == counts(deleted=4)
    assert table.rows() == []


def test_two_models_do_not_delete_each_other(
    engine: PGEngine, empty_database_url: str, table: Table
) -> None:
    other = Table(engine, empty_database_url, OTHER)
    table.run(CORPUS)
    assert other.run(RESUME) == counts(added=2)
    assert len(table.rows()) == 4
    assert table.run(CORPUS) == counts(skipped=4)


def test_record_namespace_names_the_table() -> None:
    assert indexing.record_namespace(SMALL) == "pgvector/chunks_small_8"


def test_a_row_left_by_a_killed_run_is_deleted(table: Table) -> None:
    table.run(CORPUS)
    draft = chunk("lantern-queue", "a", "lantern-queue, second draft.")
    table.run_killed_before_recording([*RESUME, draft, README[1]])

    # lantern-queue then loses approval. The run deletes the rows it has keys
    # for and keeps the draft, which no run recorded.
    table.run(RESUME)
    assert [source_id for _, source_id, _ in table.rows()].count("lantern-queue") == 1

    assert indexing.delete_unrecorded_rows(table.url, table.model) == ["lantern-queue:v1:a"]
    assert table.chunk_ids() == ["resume-2026:v1:a", "resume-2026:v1:b"]


def test_a_complete_run_leaves_no_row_to_delete(table: Table) -> None:
    table.run(CORPUS)
    assert indexing.delete_unrecorded_rows(table.url, table.model) == []
    assert len(table.rows()) == 4


def test_another_models_key_does_not_keep_a_row(
    engine: PGEngine, empty_database_url: str, table: Table
) -> None:
    # Both tables hash the same chunk to the same key, so only the namespace
    # tells their records apart.
    other = Table(engine, empty_database_url, OTHER)
    other.run(README)
    table.run_killed_before_recording(README)

    assert indexing.delete_unrecorded_rows(table.url, table.model) == [
        "lantern-queue:v1:a",
        "lantern-queue:v1:b",
    ]
    assert table.rows() == []
    assert len(other.rows()) == 2
