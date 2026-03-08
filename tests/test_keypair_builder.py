from rsi_service.domain import BBox, DocumentParse, Table, TableCell
from rsi_service.extract.keypair_builder import build_table_key_values


def test_build_table_key_values_from_headers() -> None:
    table = Table(
        id="t1",
        page=1,
        bbox=BBox(0, 0, 10, 10),
        title="Passenger earnings",
        cells=[
            TableCell(
                id="c_header",
                table_id="t1",
                page=1,
                row_idx=0,
                col_idx=1,
                row_span=1,
                col_span=1,
                bbox=BBox(0, 0, 1, 1),
                text="2023-24",
                is_header=True,
                col_header="2023-24",
            ),
            TableCell(
                id="c1",
                table_id="t1",
                page=1,
                row_idx=1,
                col_idx=1,
                row_span=1,
                col_span=1,
                bbox=BBox(0, 0, 1, 1),
                text="70,693.33",
                is_header=False,
                row_header="Passenger earnings",
                col_header="2023-24",
            ),
        ],
    )

    parse = DocumentParse(document_id="d1", source_path="x", page_count=1, tables=[table])
    items = build_table_key_values(parse)

    assert len(items) == 1
    assert items[0].value_num == 70693.33
    assert "(Passenger earnings, 2023-24)" in table.key_pairs
