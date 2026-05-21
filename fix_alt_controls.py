"""Fix alt controls to use sector_detail column from v10 data."""
import os

pipeline_path = os.path.join(os.path.expanduser("~"), "Downloads", "analysis_pipeline.py")

with open(pipeline_path, 'r', encoding='utf-8') as f:
    lines = f.readlines()

# Find and replace the alt controls function
new_lines = []
skip_until_copy = False
for i, line in enumerate(lines):
    if 'for ctrl_name, ctrl_pattern in [' in line:
        # Replace this block
        new_lines.append('    for ctrl_name, ctrl_value in [\n')
        new_lines.append('        ("Goods only", "Goods"),\n')
        new_lines.append('        ("Non-consulting only", "Non-consulting"),\n')
        new_lines.append('    ]:\n')
        new_lines.append('        if "sector_detail" not in df.columns:\n')
        new_lines.append('            print("  SKIPPED: sector_detail column not found.")\n')
        new_lines.append('            break\n')
        new_lines.append('        sub = df[\n')
        new_lines.append('            df["construction"].astype(bool) |\n')
        new_lines.append('            (df["sector_detail"] == ctrl_value)\n')
        new_lines.append('        ].copy()\n')
        skip_until_copy = True
        continue
    
    if skip_until_copy:
        if '].copy()' in line:
            skip_until_copy = False
            continue
        # Skip old lines being replaced
        if any(x in line for x in ['ctrl_pattern', 'hàng', 'phi tư', 'str.fullmatch', 
                                     '("Goods only"', '("Non-consulting only"',
                                     'df["sector"]', 'df["construction"].astype']):
            continue
        # If we hit something else, stop skipping
        if line.strip() and not line.strip().startswith(('#', '//')):
            skip_until_copy = False
    
    new_lines.append(line)

with open(pipeline_path, 'w', encoding='utf-8') as f:
    f.writelines(new_lines)

print("Fixed. Verifying...")

# Verify
with open(pipeline_path, 'r', encoding='utf-8') as f:
    content = f.read()

if 'sector_detail' in content and 'ctrl_value' in content:
    print("OK: sector_detail and ctrl_value found in pipeline.")
else:
    print("WARNING: Fix may not have applied correctly.")
