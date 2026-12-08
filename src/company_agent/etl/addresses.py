"""上市公司注册地址与办公地址流式 ETL 与空间特征工程（L2 业务级注释）。

核心职责：
    1. 采用 `openpyxl(..., read_only=True)` 只读流式迭代器逐行读取 7.4 万行 Excel，每 1 万行落盘一批至 Parquet，避免内存膨胀；
    2. 标准化 6 位股票代码与统计年份，将经纬度清洗为合法浮点数；
    3. 利用球面 Haversine 公式计算每条记录的“注册地—办公地直线距离（km）”，
       并派生 `is_reg_office_separated`（距离 > 10km）特征，用于后续企业区域布局与总部办公分离分析。
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import openpyxl
import pyarrow as pa
import pyarrow.parquet as pq
from rich.console import Console

from company_agent.config import Settings

console = Console()


def _to_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (ValueError, TypeError):
        return None


def _to_str(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


def _normalize_stock_code(val: Any) -> str | None:
    s = _to_str(val)
    if not s:
        return None
    if s.endswith(".0"):
        s = s[:-2]
    return s.zfill(6) if s.isdigit() else s


def _haversine_km(
    lon1: float | None, lat1: float | None, lon2: float | None, lat2: float | None
) -> float | None:
    if None in (lon1, lat1, lon2, lat2):
        return None
    # Guard against out-of-range coordinates
    if not (-180 <= lon1 <= 180 and -90 <= lat1 <= 90 and -180 <= lon2 <= 180 and -90 <= lat2 <= 90):
        return None
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return round(2 * r * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a))), 3)


def run_addresses_etl(settings: Settings, force: bool = False) -> dict[str, Any]:
    """Stream Excel addresses using openpyxl read_only mode into ZSTD Parquet."""
    xlsx_path = settings.paths.addresses_dir / "上市公司注册地址与办公地址.xlsx"
    out_dir = settings.paths.processed_dir / "addresses"
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / "company_addresses.parquet"

    if parquet_path.exists() and not force:
        pf = pq.ParquetFile(parquet_path)
        console.print(
            f"[yellow]Skipping existing {parquet_path.name} ({pf.metadata.num_rows:,} rows)[/yellow]"
        )
        return {"addresses_parquet": str(parquet_path), "rows": pf.metadata.num_rows}

    console.print("[cyan]Streaming 上市公司注册地址与办公地址.xlsx -> Parquet...[/cyan]")
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    ws = wb.active

    rows_iter = ws.iter_rows(values_only=True)
    _header = next(rows_iter)

    schema = pa.schema(
        [
            ("stock_code", pa.string()),
            ("stock_name", pa.string()),
            ("stat_date", pa.string()),
            ("stat_year", pa.int32()),
            ("reg_address", pa.string()),
            ("office_address", pa.string()),
            ("office_postcode", pa.string()),
            ("office_lon", pa.float64()),
            ("office_lat", pa.float64()),
            ("reg_lon", pa.float64()),
            ("reg_lat", pa.float64()),
            ("province_code", pa.string()),
            ("province", pa.string()),
            ("city_code", pa.string()),
            ("city", pa.string()),
            ("reg_office_distance_km", pa.float64()),
            ("is_reg_office_separated", pa.bool_()),
        ]
    )

    batch: list[dict[str, Any]] = []
    batch_size = 10_000
    total_rows = 0

    with pq.ParquetWriter(parquet_path, schema, compression="zstd") as writer:
        for row in rows_iter:
            if not row or len(row) < 14:
                continue
            code = _normalize_stock_code(row[0])
            if not code:
                continue
            stat_date = _to_str(row[2])
            stat_year = int(stat_date[:4]) if stat_date and stat_date[:4].isdigit() else None
            office_lon, office_lat = _to_float(row[6]), _to_float(row[7])
            reg_lon, reg_lat = _to_float(row[8]), _to_float(row[9])
            dist_km = _haversine_km(reg_lon, reg_lat, office_lon, office_lat)
            # Flag meaningful spatial separation (> 10 km between registered HQ and operating office)
            is_sep = bool(dist_km is not None and dist_km > 10.0)

            batch.append(
                {
                    "stock_code": code,
                    "stock_name": _to_str(row[1]),
                    "stat_date": stat_date,
                    "stat_year": stat_year,
                    "reg_address": _to_str(row[3]),
                    "office_address": _to_str(row[4]),
                    "office_postcode": _to_str(row[5]),
                    "office_lon": office_lon,
                    "office_lat": office_lat,
                    "reg_lon": reg_lon,
                    "reg_lat": reg_lat,
                    "province_code": _to_str(row[10]),
                    "province": _to_str(row[11]),
                    "city_code": _to_str(row[12]),
                    "city": _to_str(row[13]),
                    "reg_office_distance_km": dist_km,
                    "is_reg_office_separated": is_sep,
                }
            )
            if len(batch) >= batch_size:
                writer.write_table(pa.Table.from_pylist(batch, schema=schema))
                total_rows += len(batch)
                batch.clear()

        if batch:
            writer.write_table(pa.Table.from_pylist(batch, schema=schema))
            total_rows += len(batch)
            batch.clear()

    wb.close()
    size_mb = parquet_path.stat().st_size / (1024 * 1024)
    console.print(
        f"[green]✓ Converted addresses:[/green] {total_rows:,} rows -> {parquet_path.name} ({size_mb:.2f} MB)"
    )
    return {"addresses_parquet": str(parquet_path), "rows": total_rows}
