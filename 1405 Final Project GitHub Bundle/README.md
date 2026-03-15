# 1405 Final Project GitHub Bundle

This is the privacy-safe hosting bundle for the CSI and organizational commitment dashboard.

## Included files

- `02_Cleaned_Data/Main Test Cleaned Data - Step 6 Dashboard Safe.csv`
- `06_Dashboard/app.py`
- `06_Dashboard/dashboard_data.py`
- `06_Dashboard/requirements.txt`

## What this bundle is for

- deploying the interactive dashboard from GitHub to Streamlit Community Cloud
- sharing the dashboard without uploading the more sensitive upstream analysis-ready dataset

## Runtime data source

The app uses:

- `02_Cleaned_Data/Main Test Cleaned Data - Step 6 Dashboard Safe.csv`

This file keeps `location_country` for country-level analysis, but it does not include:

- `organization_name`
- `location_latitude`
- `location_longitude`
- `location_city`
- `location_state`
- `location_label`

## Deploy steps

1. Upload this bundle to a GitHub repository.
2. Go to Streamlit Community Cloud.
3. Create a new app from that repository.
4. Set the app file path to `06_Dashboard/app.py`.
5. Deploy.

## Local run

From this folder:

```bash
cd '/Users/harish.muruganandam/1405 Final Project GitHub Bundle/06_Dashboard'
streamlit run app.py
```
