"""
Prepare v10 merged data for analysis_pipeline.py
Maps v10 column names to what the pipeline expects.
"""
import csv
import os
from datetime import datetime

INPUT = os.path.expanduser("~/Downloads/scraper_v10/all_v10_data.csv")
OUTPUT = os.path.expanduser("~/Downloads/scraper_v10/analysis_ready_v10.csv")

rows = list(csv.DictReader(open(INPUT, encoding='utf-8')))
print(f"Loaded {len(rows)} rows")

out_fields = [
    "bid_id", "sector", "sector_detail", "package_price", "winning_bid",
    "num_bidders", "publication_date", "award_date", "province",
    "province_code", "stratum", "funding_source",
]

out_rows = []
for r in rows:
    # Parse award_date to standard format
    award = r.get("award_date", "")
    pub = r.get("publication_date", "")
    
    # Try parsing various date formats
    parsed_award = None
    for fmt in ["%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y", "%m/%d/%Y"]:
        try:
            parsed_award = datetime.strptime(award.strip(), fmt).strftime("%Y-%m-%d")
            break
        except:
            continue
    
    out_rows.append({
        "bid_id": r.get("notifyNo", ""),
        "sector": r.get("sector", ""),
        "sector_detail": r.get("sector_detail", ""),
        "package_price": r.get("package_price", ""),
        "winning_bid": r.get("winning_price", ""),
        "num_bidders": r.get("num_bidders", ""),
        "publication_date": "",
        "award_date": parsed_award or award,
        "province": r.get("province", ""),
        "province_code": r.get("province_code", ""),
        "stratum": r.get("stratum", ""),
        "funding_source": "domestic",
    })

with open(OUTPUT, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=out_fields)
    writer.writeheader()
    writer.writerows(out_rows)

print(f"Saved {len(out_rows)} rows to {OUTPUT}")

# Quick checks
sectors = {}
for r in out_rows:
    s = r["sector_detail"]
    sectors[s] = sectors.get(s, 0) + 1
print(f"Sectors: {sectors}")

has_date = sum(1 for r in out_rows if r["award_date"])
print(f"Has award_date: {has_date}/{len(out_rows)}")

has_province = sum(1 for r in out_rows if r["province"].strip())
print(f"Has province: {has_province}/{len(out_rows)}")
