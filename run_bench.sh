#!/bin/bash
# VectorDBBench test runner with resource monitoring
# Usage:
#   ./run_bench.sh full    <config.yaml> [concurrency] [skip_build] [ef_search_list]
#   ./run_bench.sh prepare <config.yaml>
#   ./run_bench.sh test    <config.yaml> [concurrency] [ef_search_list]
# Examples:
#   ./run_bench.sh full    vdb_configs/sweep_hnsw_sq8.yaml "1,4,8,16,32,64,128,256" no  "100,200,400"
#   ./run_bench.sh prepare vdb_configs/sweep_hnsw_sq8.yaml
#   ./run_bench.sh test    vdb_configs/sweep_hnsw_sq8.yaml "1,4,8" "100,200,400"

set -e

MODE="${1:-full}"
CONFIG_FILE="${2:?config yaml required}"
CONFIG_FILE="$(realpath "$CONFIG_FILE")"
USER_CONCURRENCY="${3}"
SKIP_BUILD="${4:-no}"
EF_SEARCH_SWEEP="${5:-100}"

VDB_PYTHON="/home/guoqi/miniconda3/envs/vdb/bin/python3"
VDB_CLI="/home/guoqi/miniconda3/envs/vdb/bin/vectordbbench"

# ── Parse YAML ──────────────────────────────────────────────────
YAML_DATA=$($VDB_PYTHON -c "
import yaml, json, sys
with open('$CONFIG_FILE') as f:
    data = yaml.safe_load(f)
cli_key = list(data.keys())[0]
cfg = data[cli_key] if isinstance(data[cli_key], dict) else data[cli_key][0]
cc = cfg.get('num_concurrency', '')
if isinstance(cc, list): cc = ','.join(str(x) for x in cc)
uri = cfg.get('uri', '')
host = uri.replace('http://','').replace('https://','').split(':')[0]
port = uri.split(':')[-1].split('/')[0] if ':' in uri.replace('http://','').replace('https://','') else '19530'
print(json.dumps({
    'cli_key': cli_key,
    'label': cfg.get('task_label', cli_key),
    'concurrency': str(cc),
    'host': host,
    'port': port,
}))
")

CLI_KEY=$(echo "$YAML_DATA" | $VDB_PYTHON -c "import json,sys; print(json.load(sys.stdin)['cli_key'])")
CFG_CONCURRENCY=$(echo "$YAML_DATA" | $VDB_PYTHON -c "import json,sys; print(json.load(sys.stdin)['concurrency'])")
TEST_LABEL=$(echo "$YAML_DATA" | $VDB_PYTHON -c "import json,sys; print(json.load(sys.stdin)['label'])")

# Concurrency: user override > YAML > default
if [ -n "$USER_CONCURRENCY" ]; then
    CONCURRENCY="$USER_CONCURRENCY"
elif [ -n "$CFG_CONCURRENCY" ] && [ "$CFG_CONCURRENCY" != "" ]; then
    CONCURRENCY="$CFG_CONCURRENCY"
else
    CONCURRENCY="1,4,8,16,32,64,128,256"
fi

# Server: env > YAML > default
SERVER_HOST="${MILVUS_HOST:-$(echo "$YAML_DATA" | $VDB_PYTHON -c "import json,sys; print(json.load(sys.stdin)['host'])")}"
SERVER_HOST="${SERVER_HOST:-172.22.56.57}"
SERVER_PORT="${MILVUS_PORT:-$(echo "$YAML_DATA" | $VDB_PYTHON -c "import json,sys; print(json.load(sys.stdin)['port'])")}"
SERVER_PORT="${SERVER_PORT:-19530}"
SERVER_USER="guoqi"
MONITOR_INTERVAL=10

# ── Compute collection name (mirrors _generate_collection_name) ──
COLLECTION_NAME=$($VDB_PYTHON -c "
import re, yaml, sys

with open('$CONFIG_FILE') as f:
    data = yaml.safe_load(f)
cli_key = list(data.keys())[0]
cfg = data[cli_key] if isinstance(data[cli_key], dict) else data[cli_key][0]

# Explicit from config
cn = cfg.get('collection_name')
if cn:
    print(cn)
    sys.exit(0)

# Index type
raw = cli_key.lower()
if 'hnswsq' in raw or 'hnsw_sq' in raw:
    idx_name = 'hnsw'
elif 'hnsw' in raw:
    idx_name = 'hnsw'
elif 'diskann' in raw:
    idx_name = 'diskann'
else:
    idx_name = raw.replace('milvus', '')

# SQ type / refine
sq = cfg.get('sq_type')
if sq:
    idx_name += f'_{sq}'
refine = cfg.get('refine')
refine_type = cfg.get('refine_type')
if refine and refine_type and refine_type != sq:
    idx_name += f'_r{refine_type}'

# Params
m = cfg.get('m')
ef = cfg.get('ef_construction')
nlist = cfg.get('nlist') or cfg.get('lists')
params = []
if m is not None: params.append(f'm{m}')
if ef is not None: params.append(f'ef{ef}')
if nlist is not None: params.append(f'nl{nlist}')

# Dataset from case_type
case_type = cfg.get('case_type', '')
ds_map = {
    'Performance768D1M': ('cohere', 768, 1000000),
    'Performance768D10M': ('cohere', 768, 10000000),
    'Performance768D100M': ('laion', 768, 100000000),
    'Performance1536D500K': ('openai', 1536, 500000),
    'Performance1536D5M': ('openai', 1536, 5000000),
    'Performance1536D50K': ('openai', 1536, 50000),
    'Performance1024D1M': ('bioasq', 1024, 1000000),
    'Performance1024D10M': ('bioasq', 1024, 10000000),
}
if case_type in ds_map:
    ds_name, ds_dim, ds_size = ds_map[case_type]
else:
    ds_name, ds_dim, ds_size = 'dataset', 768, 0

if ds_size >= 1000000:
    size_str = f'{ds_size // 1000000}m'
elif ds_size >= 1000:
    size_str = f'{ds_size // 1000}k'
else:
    size_str = str(ds_size)

parts = [idx_name] + params + [ds_name, f'{ds_dim}d', size_str]
name = '_'.join(parts)
name = re.sub(r'[^a-z0-9_]', '_', name).strip('_')
name = re.sub(r'_+', '_', name)
print(name)
")

# ── Timestamp & result dir ───────────────────────────────────────
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
if [ "$MODE" = "full" ]; then
    RESULT_DIR="./bench_results/${TEST_LABEL}_${TIMESTAMP}"
elif [ "$MODE" = "prepare" ]; then
    RESULT_DIR="./bench_results/prepare_${COLLECTION_NAME}_${TIMESTAMP}"
else
    RESULT_DIR="./bench_results/${TEST_LABEL}_${TIMESTAMP}"
fi
mkdir -p "$RESULT_DIR"

# ── Generate resolved YAML ──────────────────────────────────────
RESOLVED_YAML="$RESULT_DIR/config.yaml"
$VDB_PYTHON -c "
import yaml
with open('$CONFIG_FILE') as f:
    data = yaml.safe_load(f)
cli_key = list(data.keys())[0]
cfg = data[cli_key] if isinstance(data[cli_key], dict) else data[cli_key][0]
cfg['uri'] = 'http://${SERVER_HOST}:${SERVER_PORT}'
cfg['num_concurrency'] = '${CONCURRENCY}'
data[cli_key] = cfg
with open('$RESOLVED_YAML', 'w') as f:
    yaml.dump(data, f, default_flow_style=False)
print(open('$RESOLVED_YAML').read())
"

echo "============================================"
echo "Mode:        $MODE"
echo "Test:        $TEST_LABEL"
echo "CLI:         $CLI_KEY"
echo "Collection:  $COLLECTION_NAME"
echo "Config:      $RESOLVED_YAML"
echo "Template:    $CONFIG_FILE"
echo "Server:      $SERVER_HOST:$SERVER_PORT"
echo "Concurrency: $CONCURRENCY"
echo "ef_search:   $EF_SEARCH_SWEEP"
echo "Results:     $RESULT_DIR"
echo "Start:       $(date)"
echo "============================================"

# ── Resource monitor ────────────────────────────────────────────
run_monitor() {
    local PHASE="$1"
    local OUTPUT="$RESULT_DIR/resources_${PHASE}.csv"
    echo "timestamp,source,cpu_pct,mem_used_gb,mem_total_gb,disk_read_mb_s,disk_write_mb_s" > "$OUTPUT"
    local CLIENT_CORES=$(nproc 2>/dev/null || echo 1)
    while true; do
        local TS=$(date +%H:%M:%S)
        # Client: top idle% → busy% × cores = cumulative CPU%
        local CLIENT_IDLE=$(top -bn1 | grep "Cpu(s)" | tr ',' ' ' | awk '{print $8}' | tr -d '%a-zA-Z' 2>/dev/null || echo "100")
        local CLIENT_BUSY=$(echo "scale=1; (100 - ${CLIENT_IDLE:-0}) * $CLIENT_CORES" | bc 2>/dev/null || echo "0")
        local CLIENT_MEM=$(free -m | grep Mem | awk '{printf "%.1f,%.1f", $3/1024, $2/1024}')
        echo "$TS,client,${CLIENT_BUSY},${CLIENT_MEM},0,0" >> "$OUTPUT"
        # Server: same approach as client
        local SERVER_STATS=$(ssh -o ConnectTimeout=5 "$SERVER_USER@$SERVER_HOST" \
            "top -bn1 | grep 'Cpu(s)' | awk '{printf \"%s\n%s\n%s\", \$8, \$2, \$4}' | tr -d '%a-zA-Z,'; \
             free -m | grep Mem | awk '{printf \"\n%.1f,%.1f\", \$3/1024, \$2/1024}'; \
             echo; nproc" 2>/dev/null)
        if [ -n "$SERVER_STATS" ]; then
            local S_IDLE=$(echo "$SERVER_STATS" | sed -n '1p')
            local S_MEM=$(echo "$SERVER_STATS" | sed -n '4p')
            local S_CORES=$(echo "$SERVER_STATS" | sed -n '5p')
            local S_CPU=$(echo "scale=1; (100 - ${S_IDLE:-100}) * ${S_CORES:-1}" | bc 2>/dev/null || echo "0")
            local S_MEM_USED=$(echo "$S_MEM" | cut -d',' -f1)
            local S_MEM_TOTAL=$(echo "$S_MEM" | cut -d',' -f2)
            echo "$TS,server,${S_CPU},${S_MEM_USED},${S_MEM_TOTAL},0,0" >> "$OUTPUT"
        fi
        sleep "$MONITOR_INTERVAL"
    done
}

# ══════════════════════════════════════════════════════════════════
# PREPARE MODE: build data + index, collection persists
# ══════════════════════════════════════════════════════════════════
if [ "$MODE" = "prepare" ] || [ "$MODE" = "full" ]; then
    echo ""
    echo "=== Phase 1: Clear collection '$COLLECTION_NAME' ==="
    run_monitor "01_clear" &
    MONITOR_PID=$!
    $VDB_PYTHON -c "
from pymilvus import MilvusClient
c = MilvusClient(uri='http://${SERVER_HOST}:${SERVER_PORT}', timeout=30)
# In full mode, drop all; in prepare mode, drop only the target collection
if '${MODE}' == 'full':
    for name in c.list_collections():
        c.drop_collection(name)
        print(f'dropped {name}')
else:
    if c.has_collection('${COLLECTION_NAME}'):
        c.drop_collection('${COLLECTION_NAME}')
        print(f'dropped ${COLLECTION_NAME}')
print('clean')
c.close()
"
    kill $MONITOR_PID 2>/dev/null; wait $MONITOR_PID 2>/dev/null || true
    echo "Phase 1 done."

    echo ""
    echo "=== Phase 2: Build (collection: $COLLECTION_NAME) ==="
    run_monitor "02_build" &
    MONITOR_PID=$!

    BUILD_LOG="$RESULT_DIR/build.log"
    $VDB_CLI "$CLI_KEY" \
      --config-file "$RESOLVED_YAML" \
      --collection-name "$COLLECTION_NAME" \
      --num-concurrency "1" \
      --concurrency-duration 5 \
      --drop-old --load \
      --skip-search-concurrent --skip-search-serial \
      2>&1 | tee "$BUILD_LOG"

    kill $MONITOR_PID 2>/dev/null; wait $MONITOR_PID 2>/dev/null || true

    INSERT_DUR=$(grep -oP 'insert_duration=\K[0-9.]+' "$BUILD_LOG" | head -1)
    OPTIMIZE_DUR=$(grep -oP 'optimize_duration=\K[0-9.]+' "$BUILD_LOG" | head -1)
    LOAD_DUR=$(grep -oP 'load_duration[= ]+\K[0-9.]+' "$BUILD_LOG" | head -1)
    echo "Build done: insert=${INSERT_DUR}s optimize=${OPTIMIZE_DUR}s total=${LOAD_DUR}s"
    echo "insert_dur,optimize_dur,load_dur" > "$RESULT_DIR/build_times.csv"
    echo "${INSERT_DUR},${OPTIMIZE_DUR},${LOAD_DUR}" >> "$RESULT_DIR/build_times.csv"

    if [ "$MODE" = "prepare" ]; then
        echo ""
        echo "=== Prepare complete ==="
        echo "Collection: $COLLECTION_NAME"
        echo "Use for testing:"
        echo "  ./run_bench.sh test $CONFIG_FILE <concurrency> <ef_search_list>"
        exit 0
    fi
elif [ "$MODE" = "test" ]; then
    echo ""
    echo "=== Skipping build (test mode against '$COLLECTION_NAME') ==="
else
    if [ "$SKIP_BUILD" = "yes" ]; then
        echo ""
        echo "=== Skipping Phase 1+2 (clear + build) ==="
    fi
fi

# ══════════════════════════════════════════════════════════════════
# TEST MODE or FULL MODE (after build): Search sweep + Recall
# ══════════════════════════════════════════════════════════════════
echo ""
echo "ef_search sweep: $EF_SEARCH_SWEEP"

EF_SEARCH_IDX=0
for EF_SEARCH in $(echo "$EF_SEARCH_SWEEP" | tr ',' ' '); do
    EF_SEARCH_IDX=$((EF_SEARCH_IDX + 1))
    EF_COUNT=$(echo "$EF_SEARCH_SWEEP" | tr ',' ' ' | wc -w)

    echo ""
    echo "=== ef_search=$EF_SEARCH ($EF_SEARCH_IDX/$EF_COUNT) ==="

    # Phase 3: Search sweep
    echo "--- Phase 3: Search sweep (ef=$EF_SEARCH) ---"
    run_monitor "03_search_ef${EF_SEARCH}" &
    MONITOR_PID=$!

    SEARCH_LOG="$RESULT_DIR/search_ef${EF_SEARCH}.log"
    $VDB_CLI "$CLI_KEY" \
      --config-file "$RESOLVED_YAML" \
      --collection-name "$COLLECTION_NAME" \
      --ef-search "$EF_SEARCH" \
      --num-concurrency "$CONCURRENCY" \
      --concurrency-duration 30 \
      --skip-drop-old --skip-load \
      --search-concurrent \
      2>&1 | tee "$SEARCH_LOG"

    kill $MONITOR_PID 2>/dev/null; wait $MONITOR_PID 2>/dev/null || true

    echo ""
    grep -E "End search|Performance case got result" "$SEARCH_LOG"

    # Phase 4: Recall test
    echo "--- Phase 4: Recall test (ef=$EF_SEARCH) ---"
    run_monitor "04_recall_ef${EF_SEARCH}" &
    MONITOR_PID=$!

    RECALL_LOG="$RESULT_DIR/recall_ef${EF_SEARCH}.log"
    $VDB_CLI "$CLI_KEY" \
      --config-file "$RESOLVED_YAML" \
      --collection-name "$COLLECTION_NAME" \
      --ef-search "$EF_SEARCH" \
      --search-serial --skip-search-concurrent \
      --skip-drop-old --skip-load \
      2>&1 | tee "$RECALL_LOG"

    kill $MONITOR_PID 2>/dev/null; wait $MONITOR_PID 2>/dev/null || true

    grep -E "avg_recall|avg_ndcg|serial_latency|Performance case got result" "$RECALL_LOG" | head -3

    echo "ef_search=$EF_SEARCH done."
done

echo ""
echo "=== All Done ==="
echo "Results saved to: $RESULT_DIR"
echo "End: $(date)"
