"""
Export 302-stock fold3 vs prod_latest comparison CSV into a formatted Excel workbook (.xlsx)
with 3 sheets:
  1. 9只自选股重点对比
  2. 全部302股完整排名对比 (with AutoFilter, Freeze Panes, watchlist highlights)
  3. 版本差异与变化Top榜

Usage:
  python highflyer_v1/export_comparison_excel.py
"""

import argparse
import os
import sys

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

import openpyxl
from openpyxl.formatting.rule import CellIsRule, ColorScaleRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd


THIN_SIDE = Side(style="thin", color="D0D7DE")
BORDER_ALL = Border(left=THIN_SIDE, right=THIN_SIDE, top=THIN_SIDE, bottom=THIN_SIDE)

FILL_TITLE = PatternFill("solid", fgColor="1F4E78")
FILL_HEADER = PatternFill("solid", fgColor="2F5597")
FILL_SUBHDR = PatternFill("solid", fgColor="D9E1F2")
FILL_WATCH = PatternFill("solid", fgColor="FFF8DC")
FILL_ZEBRA = PatternFill("solid", fgColor="F8FAFC")
FILL_POS = PatternFill("solid", fgColor="E8F5E9")
FILL_NEG = PatternFill("solid", fgColor="FFEBEE")

FONT_TITLE = Font(name="Microsoft YaHei", size=13, bold=True, color="FFFFFF")
FONT_SUB = Font(name="Microsoft YaHei", size=10, italic=True, color="1F4E78")
FONT_HEADER = Font(name="Microsoft YaHei", size=10, bold=True, color="FFFFFF")
FONT_BODY = Font(name="Microsoft YaHei", size=10, color="111827")
FONT_BOLD = Font(name="Microsoft YaHei", size=10, bold=True, color="111827")
FONT_POS = Font(name="Microsoft YaHei", size=10, bold=True, color="1B5E20")
FONT_NEG = Font(name="Microsoft YaHei", size=10, bold=True, color="B71C1C")


def _build_clean_df(df_raw: pd.DataFrame) -> pd.DataFrame:
    df = df_raw.copy()
    df["code"] = df["code"].astype(str).str.zfill(6)
    df["name"] = df["name"].astype(str).str.replace(" ", "", regex=False)
    df["pct_change_dec"] = df["pct_change"].astype(float) / 100.0
    df["top_pct_prod_dec"] = df["top_pct_prod"].astype(float) / 100.0
    df["top_pct_fold3_dec"] = df["top_pct_fold3"].astype(float) / 100.0
    df["watch_flag"] = df["is_watchlist"].map(lambda x: "★ 自选" if bool(x) else "")

    cols = [
        ("rank_prod", "Prod排名(2026-06)"),
        ("top_pct_prod_dec", "Prod前%"),
        ("rank_fold3", "Fold3排名(2024-06)"),
        ("top_pct_fold3_dec", "Fold3前%"),
        ("rank_diff", "排名变化(ΔRank)"),
        ("code", "股票代码"),
        ("name", "股票名称"),
        ("watch_flag", "自选标记"),
        ("date", "收盘日期"),
        ("close", "收盘价(元)"),
        ("pct_change_dec", "当日涨跌幅"),
        ("pred_alpha_prod", "Prod预期Alpha"),
        ("pred_prob_prod", "Prod跑赢概率"),
        ("pred_alpha_fold3", "Fold3预期Alpha"),
        ("pred_prob_fold3", "Fold3跑赢概率"),
    ]
    out = pd.DataFrame({label: df[src] for src, label in cols})
    return out


def _style_table(
    ws,
    df: pd.DataFrame,
    title: str,
    subtitle: str,
    highlight_watchlist: bool = True,
    freeze_cell: str = "A4",
    add_autofilter: bool = True,
):
    n_cols = len(df.columns)
    last_col_letter = get_column_letter(n_cols)

    # Row 1: Title banner
    ws.merge_cells(f"A1:{last_col_letter}1")
    ws["A1"] = title
    ws["A1"].font = FONT_TITLE
    ws["A1"].fill = FILL_TITLE
    ws["A1"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[1].height = 28

    # Row 2: Subtitle
    ws.merge_cells(f"A2:{last_col_letter}2")
    ws["A2"] = subtitle
    ws["A2"].font = FONT_SUB
    ws["A2"].fill = FILL_SUBHDR
    ws["A2"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[2].height = 20

    # Row 3: Column headers
    ws.row_dimensions[3].height = 24
    for col_idx, col_name in enumerate(df.columns, 1):
        cell = ws.cell(row=3, column=col_idx, value=col_name)
        cell.font = FONT_HEADER
        cell.fill = FILL_HEADER
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = BORDER_ALL

    # Number format map by header name
    fmt_map = {
        "Prod排名(2026-06)": "0",
        "Fold3排名(2024-06)": "0",
        "排名变化(ΔRank)": "+0;-0;0",
        "Prod前%": "0.0%",
        "Fold3前%": "0.0%",
        "收盘价(元)": "0.00",
        "当日涨跌幅": "+0.00%;-0.00%;0.00%",
        "Prod预期Alpha": "+0.0000;-0.0000;0.0000",
        "Fold3预期Alpha": "+0.0000;-0.0000;0.0000",
        "Prod跑赢概率": "0.00%",
        "Fold3跑赢概率": "0.00%",
    }

    watch_col_idx = list(df.columns).index("自选标记") + 1 if "自选标记" in df.columns else None
    diff_col_idx = list(df.columns).index("排名变化(ΔRank)") + 1 if "排名变化(ΔRank)" in df.columns else None
    chg_col_idx = list(df.columns).index("当日涨跌幅") + 1 if "当日涨跌幅" in df.columns else None

    for r_offset, (_, row) in enumerate(df.iterrows()):
        excel_row = 4 + r_offset
        ws.row_dimensions[excel_row].height = 20
        is_watch = highlight_watchlist and watch_col_idx and row["自选标记"] == "★ 自选"
        row_fill = FILL_WATCH if is_watch else (FILL_ZEBRA if r_offset % 2 == 1 else PatternFill(fill_type=None))

        for c_idx, col_name in enumerate(df.columns, 1):
            val = row[col_name]
            if isinstance(val, float) and pd.isna(val):
                val = ""
            cell = ws.cell(row=excel_row, column=c_idx, value=val)
            cell.border = BORDER_ALL
            cell.font = FONT_BOLD if is_watch else FONT_BODY
            if row_fill.fill_type:
                cell.fill = row_fill

            if col_name in ("股票代码", "自选标记", "收盘日期"):
                cell.alignment = Alignment(horizontal="center", vertical="center")
            elif col_name == "股票名称":
                cell.alignment = Alignment(horizontal="left", vertical="center")
            else:
                cell.alignment = Alignment(horizontal="right", vertical="center")

            if col_name in fmt_map:
                cell.number_format = fmt_map[col_name]

            if c_idx == diff_col_idx and isinstance(val, (int, float)):
                if val > 0:
                    cell.font = FONT_POS
                    if not is_watch:
                        cell.fill = FILL_POS
                elif val < 0:
                    cell.font = FONT_NEG
                    if not is_watch:
                        cell.fill = FILL_NEG

            if c_idx == chg_col_idx and isinstance(val, (int, float)):
                if val > 0:
                    cell.font = Font(name="Microsoft YaHei", size=10, bold=bool(is_watch), color="C62828")
                elif val < 0:
                    cell.font = Font(name="Microsoft YaHei", size=10, bold=bool(is_watch), color="2E7D32")

    # Auto-fit column widths nicely
    for c_idx, col_name in enumerate(df.columns, 1):
        max_len = max([len(str(col_name)) * 1.6] + [len(str(v)) * 1.15 for v in df[col_name].head(40)])
        ws.column_dimensions[get_column_letter(c_idx)].width = max(11.0, min(22.0, max_len + 3.0))

    if freeze_cell:
        ws.freeze_panes = freeze_cell
    if add_autofilter:
        ws.auto_filter.ref = f"A3:{last_col_letter}{3 + len(df)}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", type=str, default="2026-12-11")
    args = parser.parse_args()

    csv_path = os.path.join(DATA_DIR, f"ranking_comparison_{args.date}_fold3_vs_prod.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Comparison CSV not found: {csv_path}")

    df_raw = pd.read_csv(csv_path)
    df_all = _build_clean_df(df_raw).sort_values("Prod排名(2026-06)").reset_index(drop=True)
    df_watch = df_all[df_all["自选标记"] == "★ 自选"].reset_index(drop=True)

    rank_corr = float(df_raw["rank_prod"].corr(df_raw["rank_fold3"]))
    alpha_corr = float(df_raw["pred_alpha_prod"].corr(df_raw["pred_alpha_fold3"]))
    subtitle = (
        f"收盘日期: {args.date} | 股票总数: {len(df_all)} 只 (沪深300 + 9只自选股) | "
        f"全池排名相关性: {rank_corr:.4f} | Alpha相关性: {alpha_corr:.4f} | "
        f"ΔRank>0 表示新版排名上升"
    )

    wb = openpyxl.Workbook()

    # Sheet 1: 9 Watchlist Stocks
    ws1 = wb.active
    ws1.title = "9只自选股重点对比"
    _style_table(
        ws1, df_watch,
        title="High-Flyer V1 双版本推理对比 — 9 只自选股明细",
        subtitle=subtitle,
        highlight_watchlist=False,
        freeze_cell="A4",
        add_autofilter=True,
    )

    # Sheet 2: All 302 Stocks
    ws2 = wb.create_sheet("全部302股完整排名对比")
    _style_table(
        ws2, df_all,
        title="High-Flyer V1 双版本推理对比 — 全部 302 只股票完整榜单",
        subtitle=subtitle + " | 浅黄底色标注为你的9只自选股（可用第3行筛选“自选标记”）",
        highlight_watchlist=True,
        freeze_cell="A4",
        add_autofilter=True,
    )
    # Add color scale on Prod Alpha column (col 12)
    alpha_col = get_column_letter(list(df_all.columns).index("Prod预期Alpha") + 1)
    ws2.conditional_formatting.add(
        f"{alpha_col}4:{alpha_col}{3 + len(df_all)}",
        ColorScaleRule(start_type="min", start_color="F8696B", mid_type="percentile", mid_value=50, mid_color="FFEB84", end_type="max", end_color="63BE7B"),
    )

    # Sheet 3: Top Climbers & Top Fallers
    ws3 = wb.create_sheet("排名变化Top榜")
    top_up = df_all.sort_values("排名变化(ΔRank)", ascending=False).head(20).reset_index(drop=True)
    _style_table(
        ws3, top_up,
        title="新版(prod_latest) vs 旧版(fold3) — 排名飙升 Top 20",
        subtitle="展示引入 2024.07~2026.06 新行情后，模型看多排名提升幅度最大的 20 只股票",
        highlight_watchlist=True,
        freeze_cell="A4",
        add_autofilter=False,
    )

    # Append Top 20 fallers below row 26 in Sheet 3
    top_dn = df_all.sort_values("排名变化(ΔRank)", ascending=True).head(20).reset_index(drop=True)
    start_row = len(top_up) + 6
    n_cols = len(top_dn.columns)
    ws3.merge_cells(f"A{start_row}:{get_column_letter(n_cols)}{start_row}")
    ws3.cell(row=start_row, column=1, value="新版(prod_latest) vs 旧版(fold3) — 排名下降 Top 20").font = FONT_TITLE
    ws3.cell(row=start_row, column=1).fill = PatternFill("solid", fgColor="8B1E1E")
    ws3.cell(row=start_row, column=1).alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws3.row_dimensions[start_row].height = 26

    hdr_row = start_row + 1
    ws3.row_dimensions[hdr_row].height = 24
    for c_idx, col_name in enumerate(top_dn.columns, 1):
        c = ws3.cell(row=hdr_row, column=c_idx, value=col_name)
        c.font = FONT_HEADER
        c.fill = FILL_HEADER
        c.alignment = Alignment(horizontal="center", vertical="center")
        c.border = BORDER_ALL

    fmt_map = {
        "Prod排名(2026-06)": "0", "Fold3排名(2024-06)": "0", "排名变化(ΔRank)": "+0;-0;0",
        "Prod前%": "0.0%", "Fold3前%": "0.0%", "收盘价(元)": "0.00", "当日涨跌幅": "+0.00%;-0.00%;0.00%",
        "Prod预期Alpha": "+0.0000;-0.0000;0.0000", "Fold3预期Alpha": "+0.0000;-0.0000;0.0000",
        "Prod跑赢概率": "0.00%", "Fold3跑赢概率": "0.00%",
    }
    for idx, (_, row) in enumerate(top_dn.iterrows()):
        r_num = hdr_row + 1 + idx
        ws3.row_dimensions[r_num].height = 20
        is_w = row["自选标记"] == "★ 自选"
        for c_idx, col_name in enumerate(top_dn.columns, 1):
            cell = ws3.cell(row=r_num, column=c_idx, value=row[col_name])
            cell.border = BORDER_ALL
            cell.font = FONT_BOLD if is_w else FONT_BODY
            if is_w:
                cell.fill = FILL_WATCH
            if col_name in fmt_map:
                cell.number_format = fmt_map[col_name]
            if col_name == "排名变化(ΔRank)":
                cell.font = FONT_NEG
                if not is_w:
                    cell.fill = FILL_NEG

    out_xlsx = os.path.join(DATA_DIR, f"302股双版本推理对比_{args.date}.xlsx")
    wb.save(out_xlsx)
    print(f"Saved formatted Excel workbook -> {out_xlsx}")


if __name__ == "__main__":
    main()
