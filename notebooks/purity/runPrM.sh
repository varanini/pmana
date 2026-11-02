#!/bin/bash
set -euo pipefail

# ==============================================================
# Cron-safe environment setup
# ==============================================================

cd /Users/pippo/6maggio/pmana/notebooks/purity
source /Users/pippo/6maggio/pmana/.venv/bin/activate

export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
export KRB5CCNAME=FILE:/tmp/krb5cc_$(id -u)

# ==============================================================
# Configuration
# ==============================================================

LOCAL_DATA_DIR="../../data/cern_csv"
NOTEBOOK="pmana_CERN_NP02_2026_Long.ipynb"
OUTPUT_DIR="./executed"
TIMEOUT=3600

# Base months you always want, plus the current month (auto-detected)
CURRENT_MONTH=$(date +"%Y_%b")        # e.g. "2026_Aug"
CURRENT_TEMP_MONTH=$(date +"%Y-%m")   # e.g. "2026-08"

PRM_MONTHS=("2026_Apr" "2026_May" "2026_Jul" "$CURRENT_MONTH")
PRM_MONTHS=($(printf "%s\n" "${PRM_MONTHS[@]}" | sort -u))

TEMP_MONTHS=("2026-04" "2026-05" "2026-07" "$CURRENT_TEMP_MONTH")
TEMP_MONTHS=($(printf "%s\n" "${TEMP_MONTHS[@]}" | sort -u))

mkdir -p "$LOCAL_DATA_DIR" "$LOCAL_DATA_DIR/uv" "$OUTPUT_DIR"

# ==============================================================
# Check Kerberos ticket is valid before attempting EOS downloads
# ==============================================================

if ! klist -s 2>/dev/null; then
    echo "No valid Kerberos ticket. Run:"
    echo "  kinit -c FILE:/tmp/krb5cc_\$(id -u) fivarani@CERN.CH"
    exit 1
fi

# ==============================================================
# 1. Download PrM data
#    - past months: skip if already present locally
#    - current month: always resync, since new files keep arriving
# ==============================================================

echo "Fetching PrM data..."
for month in "${PRM_MONTHS[@]}"; do
    if [ "$month" == "$CURRENT_MONTH" ]; then
        echo "  Resyncing current month ($month)..."
        xrdcp -r -f \
            "root://eosuser.cern.ch//eos/project/b/bi207pm/Scope-Data/${month}" \
            "$LOCAL_DATA_DIR/"
    elif [ -d "$LOCAL_DATA_DIR/$month" ]; then
        echo "  $month already present locally, skipping"
    else
        echo "  Downloading $month..."
        xrdcp -r \
            "root://eosuser.cern.ch//eos/project/b/bi207pm/Scope-Data/${month}" \
            "$LOCAL_DATA_DIR/"
    fi
done

# ==============================================================
# 2. Download UV data (Google Drive)
# ==============================================================

echo "Fetching UV data..."
gdown "https://drive.google.com/uc?id=1zR80m6j9ss8wA1xIIj0lp2cTanpyfJFL" \
    -O "$LOCAL_DATA_DIR/uv/prm_Top_lifetime_data_GainOnly.csv"

# ==============================================================
# 3. Download temperature data
#    - past months: skip if already present locally
#    - current month: always resync
# ==============================================================

echo "Fetching temperature data..."
for month in "${TEMP_MONTHS[@]}"; do
    dest="$LOCAL_DATA_DIR/temp-${month}.parquet"

    if [ "$month" == "$CURRENT_TEMP_MONTH" ]; then
        echo "  Resyncing current month (temp-${month}.parquet)..."
        xrdcp -f \
            "root://eosuser.cern.ch//eos/project/b/bi207pm/NP02data/amb-temp/temp-${month}.parquet" \
            "$dest"
    elif [ -f "$dest" ]; then
        echo "  temp-${month}.parquet already present locally, skipping"
    else
        echo "  Downloading temp-${month}.parquet..."
        xrdcp \
            "root://eosuser.cern.ch//eos/project/b/bi207pm/NP02data/amb-temp/temp-${month}.parquet" \
            "$dest"
    fi
done

# ==============================================================
# 4. Run the notebook
# ==============================================================

echo "Running notebook..."
/Users/pippo/6maggio/pmana/.venv/bin/python3 -m nbconvert \
    --to notebook \
    --execute \
    --ExecutePreprocessor.timeout="$TIMEOUT" \
    --output-dir="$OUTPUT_DIR" \
    "$NOTEBOOK"

echo "Done."
