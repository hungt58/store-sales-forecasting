import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path


def filter_train(data_dir: Path, cutoff: str = "2015-06-01") -> dict:
    date.fromisoformat(cutoff)
    source = data_dir / "train.csv"
    output = data_dir / "train_filtered.csv"
    report_path = data_dir / "train_filter_report.json"
    first_sale = {}
    daily_sales = defaultdict(float)
    total_rows = 0
    with source.open(newline="") as handle:
        for row in csv.DictReader(handle):
            total_rows += 1
            store = int(row["store_nbr"])
            day = row["date"]
            sales = float(row["sales"])
            daily_sales[store, day] += sales
            if sales > 0:
                first_sale[store] = min(first_sale.get(store, day), day)

    transactions = set()
    with (data_dir / "transactions.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            transactions.add((int(row["store_nbr"]), row["date"]))

    closed_days = set()
    closures = []
    for store in (18, 25, 12, 14, 24):
        candidates = sorted(
            date.fromisoformat(day)
            for (number, day), sales in daily_sales.items()
            if number == store
            and sales == 0
            and (store, day) not in transactions
            and store in first_sale
            and day >= first_sale[store]
        )
        runs = []
        for day in candidates:
            if runs and day == runs[-1][-1] + timedelta(days=1):
                runs[-1].append(day)
            else:
                runs.append([day])
        for run in runs:
            if len(run) >= 30:
                closures.append({
                    "store_nbr": store, "start": run[0].isoformat(),
                    "end": run[-1].isoformat(), "calendar_days": len(run),
                    "days_on_or_after_cutoff": sum(d.isoformat() >= cutoff for d in run),
                })
                closed_days.update((store, d.isoformat()) for d in run)

    removed = Counter({"before_cutoff": 0, "before_store_first_sale": 0,
                       "long_closure": 0})
    kept = 0
    retained_zero_sales = 0
    retained_new_year = Counter()
    stores = set()
    families = set()
    dates = set()
    with source.open(newline="") as handle, output.open("w", newline="") as target:
        reader = csv.DictReader(handle)
        writer = csv.DictWriter(target, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            day = row["date"]
            store = int(row["store_nbr"])
            if day < cutoff:
                removed["before_cutoff"] += 1
            elif store not in first_sale or day < first_sale[store]:
                removed["before_store_first_sale"] += 1
            elif (store, day) in closed_days:
                removed["long_closure"] += 1
            else:
                writer.writerow(row)
                kept += 1
                retained_zero_sales += float(row["sales"]) == 0
                stores.add(store)
                families.add(row["family"])
                dates.add(day)
                if day[5:] in ("01-01", "01-02"):
                    retained_new_year[day] += 1

    assert total_rows == kept + sum(removed.values())
    report = {
        "source": str(source), "output": str(output),
        "cutoff_inclusive": cutoff, "first_sale_scope": "store",
        "first_sale_definition": "earliest date with sales > 0 in the original train.csv",
        "closure_definition": "at least 30 consecutive calendar days with store sales = 0 and no transactions record, after first sale",
        "input_rows": total_rows, "removed_sequentially": dict(removed),
        "output_rows": kept, "date_min": min(dates), "date_max": max(dates),
        "stores": len(stores), "families": len(families),
        "retained_zero_sales_rows": retained_zero_sales,
        "store_first_sale_dates": dict(sorted(first_sale.items())),
        "detected_closures": closures,
        "retained_new_year_rows_by_date": dict(sorted(retained_new_year.items())),
        "december_25_present_in_source": any(day[5:] == "12-25" for _, day in daily_sales),
        "original_columns_and_ids_preserved": True,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cutoff", default="2015-06-01")
    args = parser.parse_args()
    print(json.dumps(filter_train(args.data_dir, args.cutoff), ensure_ascii=False, indent=2))
