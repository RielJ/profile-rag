"""Keep a model's table in step with the approved corpus.

LangChain's `index()` hashes each chunk's content and metadata, asks a record
manager which hashes it already wrote, embeds only the new chunks, and
deletes the rows the run did not produce. The record manager is the table
`upsertion_record`, shared by every model, with one namespace per table.

`index()` ignores `Document.id`. The hash of the content and metadata
becomes the row ID, which is why `chunk_id` is a metadata column. An edited
chunk is one row deleted and one added, never an update.

`cleanup="full"` deletes any row the run did not produce, including every
row of a source that lost approval. `cleanup="incremental"` would delete
only within the sources that appear in the run, so a source that disappears
completely would keep its rows. The default key encoder, sha1, warns on
every call, so this module uses sha256.

`index()` writes a batch of rows first and records their keys second. A run
killed between the two (Ctrl-C, a dropped connection) leaves rows that have
no key. The cleanup deletes only rows that have a key, so no later run
deletes those rows, even after their source loses approval.
`delete_unrecorded_rows` deletes them; the index command calls it after
every complete run.

A run that fails leaves the table as it was plus the rows it added, so the
rows of a source that lost approval stay until a run completes. Whatever
reads a chunk table must therefore also require the chunk's source in
`sources`, as worker/src/retrieve.ts does.

Tests: backend/tests/test_indexing.py.
"""

import psycopg
from langchain_classic.indexes import SQLRecordManager
from langchain_core.documents import Document
from langchain_core.indexing import IndexingResult, index
from langchain_postgres import PGVectorStore
from psycopg import sql

from profile_rag.vectorstore.models import EmbeddingModel
from profile_rag.vectorstore.store import ID_COLUMN


def record_namespace(model: EmbeddingModel) -> str:
    """The record manager namespace of the model's table."""
    return f"pgvector/{model.table_name}"


def open_record_manager(model: EmbeddingModel, database_url: str) -> SQLRecordManager:
    """A record manager for the model's table, with its table created.

    `create_schema()` creates `upsertion_record` only if it is missing, so
    this is safe on every run.
    """
    record_manager = SQLRecordManager(record_namespace(model), db_url=database_url)
    record_manager.create_schema()
    return record_manager


def index_corpus(
    docs: list[Document], store: PGVectorStore, record_manager: SQLRecordManager
) -> IndexingResult:
    """Make the store hold the rows for `docs`, and return the counts.

    `docs` is every chunk of every approved source. Each chunk's metadata has
    `source_id`. Unchanged chunks are skipped, new and changed chunks are
    embedded and added, and every other row the record manager has a key for
    is deleted, so an empty `docs` deletes them all. The row IDs are SHA-256
    hex digests.

    Rows without a key (see the module docstring) stay. Call
    `delete_unrecorded_rows` afterwards to make the table hold exactly the
    rows for `docs`.

    The result is a dict with `num_added`, `num_updated`, `num_skipped`, and
    `num_deleted`.
    """
    return index(
        docs, record_manager, store, cleanup="full", source_id_key="source_id", key_encoder="sha256"
    )


def delete_unrecorded_rows(conninfo: str, model: EmbeddingModel) -> list[str]:
    """Delete the model's rows that the record manager has no key for.

    Returns the `chunk_id` of each deleted row, sorted. After a complete
    `index_corpus` this deletes nothing, unless an earlier run was killed.

    Call it only after a complete `index_corpus`, and run one index at a time
    per database: a row that another run has written and not yet recorded has
    no key either.

    `upsertion_record` is the record manager's table (langchain_classic,
    class UpsertionRecord). The table and column names are quoted as
    identifiers; the namespace is a parameter.
    """
    with psycopg.connect(conninfo) as conn:
        rows = conn.execute(
            sql.SQL(
                """
                DELETE FROM {} AS chunk
                WHERE NOT EXISTS (
                    SELECT 1 FROM upsertion_record AS record
                    WHERE record.namespace = %s AND record.key = chunk.{}
                )
                RETURNING chunk.chunk_id
                """
            ).format(sql.Identifier(model.table_name), sql.Identifier(ID_COLUMN)),
            (record_namespace(model),),
        ).fetchall()
    return sorted(row[0] for row in rows)
