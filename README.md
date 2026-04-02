![alt text](.\img\image.png)

## Data Quality Add-ons

### Schema enforcement (incoming metadata)
```
python src/pipelines/stage_09_schema_enforcement.py
```
Output: `artifacts/data_validation/schema_enforcement_report.json`

### Data drift detection
```
python src/pipelines/stage_10_data_drift.py
```
Outputs: `artifacts/drift/drift_report.json`, `artifacts/drift/drift_report.html`

### Data lineage visualization
```
python src/pipelines/stage_11_data_lineage.py
```
Outputs: `artifacts/lineage/lineage.json`, `artifacts/lineage/lineage.md`