import pathlib
import typing

import duckdb
import numpy
from cogent3 import get_moltype
from cogent3.app.typing import IdentifierType
from cogent3.core.alphabet import convert_alphabet
from cogent3.core.seq_storage import decompose_gapped_seq_array
from scinexus.composable import LOADER, define_app
from scinexus.progress import Progress

from ensembl_tui import _align as eti_align
from ensembl_tui import _config as eti_config
from ensembl_tui import _ingest_annotation as eti_db_ingest
from ensembl_tui import _util as eti_util
from ensembl_tui._maf import parse

_no_gaps = numpy.array([], dtype=numpy.int32)
_dna = get_moltype("dna")
_dna_alpha = _dna.most_degen_alphabet()
_src = "".join(_dna.degen_alphabet).lower().encode("utf-8")
_transform = convert_alphabet(src=_src, dest=_src.upper())


def seq2gaps(record: dict) -> eti_align.AlignRecord:
    s = _transform(record.pop("seq").encode("utf-8"))
    arr = _dna_alpha.to_indices(s)
    # DNA alphabet's always have a gap index defined as an integer
    _, gaps = decompose_gapped_seq_array(arr, typing.cast("int", _dna_alpha.gap_index))
    # gaps is a view into a numba buffer the size of the gapped sequence, so we
    # copy to release it. the second column is cumulative gap lengths, which is
    # what IndelMap stores and what AlignRecord.cum_gap_data returns
    record["gap_spans"] = gaps.astype(numpy.int32) if gaps.size else _no_gaps
    return eti_align.AlignRecord(**record)


@define_app(app_type=LOADER)
class load_align_records:  # noqa: N801
    def __init__(self, species: set[str] | None = None) -> None:
        self.species: set[str] = species or set()

    def main(self, path: IdentifierType) -> list[eti_align.AlignRecord]:
        records = []
        for block_id, align in parse(path):
            converted = []
            for maf_name, seq in align.items():
                if self.species and maf_name.species not in self.species:
                    continue
                record = maf_name.to_dict()
                record["block_id"] = block_id
                record["source"] = path.name
                record["seq"] = seq
                converted.append(seq2gaps(record))
            records.extend(converted)
        return records


def make_alignment_aggregator_db() -> duckdb.DuckDBPyConnection:
    conn = duckdb.connect(":memory:")
    conn.sql("CREATE SEQUENCE align_id_seq")
    columns = ", ".join(eti_align.ALIGN_ATTR_SCHEMA)
    conn.sql(f"CREATE TABLE align_blocks ({columns})")
    return conn


def add_records(
    conn: duckdb.DuckDBPyConnection,
    records: typing.Sequence[eti_align.AlignRecord],
    progress: Progress | None = None,
) -> None:
    if not records:
        return
    # we need to identify block_id's that have already been used. the lookup
    # carries one placeholder per block id, which costs about a second per
    # 20k ids even when it matches nothing, so skip it on an empty table.
    # installing writes in a single call to a fresh table, so that is the
    # usual case
    col_order = [c for c in eti_align.ALIGN_ATTR_COLS if c != "align_id"]
    used: set[int] = set()
    if conn.sql("SELECT COUNT(*) from align_blocks").limit(1).fetchall()[0][0]:
        block_ids = tuple({r.block_id for r in records})
        val_placeholder = ", ".join("?" * len(block_ids))
        sql = f"SELECT DISTINCT(block_id) from align_blocks WHERE block_id IN ({val_placeholder})"
        used = {r[0] for r in conn.sql(sql, params=block_ids).fetchall()}

    val_placeholder = ", ".join("?" * len(col_order))
    sql = (
        f"INSERT INTO align_blocks ({', '.join(col_order)}) VALUES ({val_placeholder})"
    )
    record_iter = (
        progress(records, msg="Writing aligns ✍️") if progress is not None else records
    )
    # ensembl writes an alignment block once for each segment of the reference
    # species it holds, and those copies go to the maf file of whichever
    # chromosome anchors them. the same record therefore turns up repeatedly
    # within one file, and again across files when a block spans chromosomes.
    # `used` only covers block ids from earlier calls, so track what this
    # batch has written as we go
    seen: set[tuple[int, str, str, int, int, int]] = set()
    for record in record_iter:
        if record.block_id in used or record.identity in seen:
            continue

        seen.add(record.identity)
        conn.sql(sql, params=record.to_record(col_order))


def install_alignment(
    config: eti_config.Config,
    align_name: str,
    progress: Progress | None = None,
    max_workers: int | None = None,
) -> pathlib.Path:
    src_dir = config.staging_aligns / align_name
    dest_dir = config.install_aligns / align_name

    dest_dir.mkdir(parents=True, exist_ok=True)
    paths = list(src_dir.glob(f"{align_name}*maf*"))
    aln_loader = load_align_records(set(config.species_dbs))
    agg = make_alignment_aggregator_db()
    records = []
    series = eti_util.get_iterable_tasks(
        func=aln_loader,
        series=paths,
        max_workers=max_workers,
    )
    pbar = progress.child(leave=False) if progress is not None else progress
    series_iter = (
        pbar(series, total=len(paths), msg="Reading aligns 📖")
        if pbar is not None
        else series
    )
    for result in series_iter:
        if not result:
            msg = f"{result=}"
            raise RuntimeError(msg)

        records.extend(result)

    child = progress.child(leave=True) if progress is not None else None
    add_records(conn=agg, records=records, progress=child)

    # write the parquet file, returns path to that file
    return eti_db_ingest.export_parquet(
        con=agg,
        table_name="align_blocks",
        dest_dir=dest_dir,
    )
