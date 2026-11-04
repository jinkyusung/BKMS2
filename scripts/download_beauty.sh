#!/usr/bin/env bash
set -euo pipefail

# Official source: https://amazon-reviews-2023.github.io/data_processing/5core.html
OUTPUT_DIR="./data/raw"
BASE_URL="https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/benchmark/5core/rating_only"

usage() {
    cat <<'EOF'
Download and extract Amazon Reviews 2023 Beauty_and_Personal_Care 5-core data.

Usage: download_beauty.sh [OPTIONS]

Options:
  --output-dir DIR   Set the destination directory.
                    Default: ./data/raw (relative to the current directory)
  -h, --help         Show this help.

Output: Beauty_and_Personal_Care.csv (before train/validation/test splitting).
Columns: user_id,parent_asin,rating,timestamp

The .csv.gz archive is also kept. Interrupted downloads use .part files and
resume on the next run. Extraction uses a temporary file so an incomplete CSV
is never treated as complete. An existing nonempty CSV is skipped.
Requires curl and gzip.
EOF
}

while (($# > 0)); do
    case "$1" in
        --output-dir)
            if (($# < 2)) || [[ -z "$2" || "$2" == --* ]]; then
                echo "Error: --output-dir requires a directory." >&2
                exit 2
            fi
            OUTPUT_DIR="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Error: unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

for dependency in curl gzip; do
    if ! command -v "$dependency" >/dev/null 2>&1; then
        echo "Error: install ${dependency} before running this script." >&2
        exit 1
    fi
done

mkdir -p -- "$OUTPUT_DIR"

CSV_PATH="${OUTPUT_DIR}/Beauty_and_Personal_Care.csv"
if [[ -s "$CSV_PATH" ]]; then
    printf 'Already extracted: %s\n' "$CSV_PATH"
    exit 0
fi

download() {
    local relative_path="$1"
    local filename="${relative_path##*/}"
    local destination="${OUTPUT_DIR}/${filename}"
    local partial="${destination}.part"

    if [[ -f "$destination" ]]; then
        gzip -t -- "$destination"
        printf 'Already downloaded: %s\n' "$destination"
        return
    fi

    printf 'Downloading: %s\n' "$filename"
    curl --fail --location --show-error \
        --retry 5 --retry-delay 3 --retry-connrefused \
        --connect-timeout 30 \
        --continue-at - \
        --output "$partial" \
        "${BASE_URL}/${relative_path}"

    if ! gzip -t -- "$partial"; then
        printf 'Error: gzip validation failed: %s\n' "$partial" >&2
        echo "Remove the damaged .part file before downloading again." >&2
        return 1
    fi

    mv -- "$partial" "$destination"
    printf 'Saved: %s\n' "$destination"
}

download "Beauty_and_Personal_Care.csv.gz"

printf 'Extracting: %s\n' "$CSV_PATH"
gzip -dc -- "${CSV_PATH}.gz" > "${CSV_PATH}.part"
mv -- "${CSV_PATH}.part" "$CSV_PATH"
printf 'Saved: %s\n' "$CSV_PATH"
