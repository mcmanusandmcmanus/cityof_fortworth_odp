# Fort Worth Crime Analytics

PhD-style transparency/analytics toolkit for the provided Fort Worth police incident data (`CFW_Police_Crime_Data_Points.csv`). Nothing here uses CJIS data; everything runs locally.

## Quick start

```bash
python fortworth_crime_analysis.py --input CFW_Police_Crime_Data_Points.csv
```

Outputs land in `outputs/`:

- `tables/` – accountability tables, CompStat z-scores, link-analysis centrality, ML reports
- `figures/` – monthly trends, offense-by-division heatmap
- `graphs/` – NetworkX graph pickles for deeper exploration

## Options

- `--sample 200000` limit rows for faster ML experiments (full descriptive stats still run)
- `--skip-ml` run only descriptive + link analysis
- `--output-dir <path>` change output location

## What the pipeline does

- Cleans timestamps and engineers features (hour/day/month/weekend, has_geo)
- Accountability: percent of total by `Beat`, `Division`, `Council_District`
- CompStat: 28-day vs prior 28-day counts with Wheeler/Crime Decoder Poisson z-score `2*(sqrt(new)-sqrt(old))`
- Visuals: monthly trends overall/by division; top-offense heatmap by division
- Link analysis: offense–beat bipartite graph, offense co-occurrence graph (beat-week window) with degree/betweenness centrality
- ML: offense classifier (RandomForest + OHE), hotspot clustering (KMeans on lat/lon/hour/dow), anomaly surfacing (IsolationForest)

## Suggested next steps

- Plug outputs into dashboards (ArcGIS, PowerBI, Render app) for ongoing CompStat briefs
- Tune ML models by offense subsets (violent/property/quality-of-life) or temporal cross-validation
- Use the NetworkX pickles to test other centrality/community algorithms or export to Gephi
