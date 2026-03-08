from pathlib import Path

from rsi_service.evaluation import run_evaluation


def test_run_evaluation_cells(tmp_path: Path) -> None:
    gold = tmp_path / "gold_cells.csv"
    pred = tmp_path / "pred_cells.csv"

    gold.write_text(
        "table_id,row_key,col_key,value_raw\n"
        "t1,passenger earnings,2023-24,70693.33\n"
        "t1,suburban share,2023-24,4.05\n",
        encoding="utf-8",
    )
    pred.write_text(
        "table_id,row_key,col_key,value_raw\n"
        "t1,passenger earnings,2023-24,70693.33\n"
        "t1,suburban share,2023-24,4.10\n",
        encoding="utf-8",
    )

    result = run_evaluation(gold_cells=gold, pred_cells=pred)
    assert result["cells"]["key_f1"] == 1.0
    assert result["cells"]["value_accuracy_on_key_match"] == 0.5
