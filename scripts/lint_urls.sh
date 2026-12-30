#!/bin/bash

set -euo pipefail

trap 'kill 0' SIGINT

status=0
green='\e[1;32m'; red='\e[1;31m'; cyan='\e[1;36m'; yellow='\e[1;33m'; reset='\e[0m'
user_agent="Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/110.0.0.0 Safari/537.36"
max_jobs=10
pids=()

running_jobs() {
  jobs -rp | wc -l
}

# Resolve and collect URLs synchronously: process substitution hides failures
# from Git and the extraction pipeline from the parent shell's exit status.
if [ $# -ne 0 ] && [ $# -ne 2 ]; then
  echo "Usage: $0 [base-ref head-ref]" >&2
  exit 2
fi

temp_dir=$(mktemp -d)
trap 'rm -rf -- "$temp_dir"' EXIT
pattern='(?!.*@lint-ignore)(?<!git\+)(?<!\$\{)https?://(?![^/]*@)(?![^\s<>\")]*[<>\{\}\$])[[:alnum:]][^[:space:]<>")\[\]\\|]*'
excludes=(
  ':(exclude,glob)**/.*'
  ':(exclude,glob)**/*.lock'
  ':(exclude,glob)**/*.svg'
  ':(exclude,glob)**/*.xml'
  ':(exclude,glob)**/*.gradle*'
  ':(exclude,glob)**/*gradle*'
  ':(exclude,glob)**/third-party/**'
  ':(exclude,glob)**/third_party/**'
  ':(exclude,glob)torch/_vendor/quack/**'
  # Upstream CPython tests carry historical/dead links; headers point at
  # raw.githubusercontent.com tags we already pin in each file.
  ':(exclude,glob)test/cpython/**'
  # Sync-check fixtures build headers for files that do not exist upstream.
  ':(exclude,glob)test/test_cpython_diff_sync.py'
)

if [ $# -eq 2 ]; then
  head_sha=$(git rev-parse --verify --end-of-options "$2^{commit}")
  if [[ "$1" == "0000000000000000000000000000000000000000" ]]; then
    # A new ref has no previous commit. Reuse reuse-old-whl's merge-base/HEAD^
    # policy; checkout-pytorch's single-branch fetch may not include origin/main.
    git fetch --no-tags origin main:refs/remotes/origin/main
    base_sha=$(git merge-base "$head_sha" refs/remotes/origin/main)
    if [ "$base_sha" = "$head_sha" ]; then
      base_sha=$(git rev-parse --verify "$head_sha^")
    fi
  else
    base_sha=$(git rev-parse --verify --end-of-options "$1^{commit}")
  fi
  comparison="$base_sha...$head_sha"
  git diff --name-only -z "$comparison" -- "${excludes[@]}" > "$temp_dir/files"
  : > "$temp_dir/raw-urls"
  while IFS= read -r -d '' filename; do
    git diff --unified=0 "$comparison" -- "$filename" "${excludes[@]}" > "$temp_dir/diff"
    awk 'substr($0, 1, 1) == "+" && substr($0, 1, 3) != "+++"' "$temp_dir/diff" \
      | perl -nle 'print for m#'"$pattern"'#g' > "$temp_dir/found-urls"
    while IFS= read -r url; do
      printf '%s:%s\n' "$filename" "$url" >> "$temp_dir/raw-urls"
    done < "$temp_dir/found-urls"
  done < "$temp_dir/files"
else
  # git grep uses 1 for a legitimate no-match result, not for every Git error.
  if git --no-pager grep --no-color -I -P -o "$pattern" -- . "${excludes[@]}" > "$temp_dir/raw-urls"; then
    :
  else
    rc=$?
    if [ "$rc" -ne 1 ]; then
      exit "$rc"
    fi
  fi
fi

# awk, unlike grep, succeeds when all URLs are intentionally filtered out.
sed -E 's/[^/[:alnum:]]+$//' "$temp_dir/raw-urls" \
  | awk '!/:\/\/(0\.0\.0\.0|127\.0\.0\.1|localhost)([:\/])/ && !/:\/\/[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+/ && !/fwdproxy:8080/' \
  > "$temp_dir/urls"

while IFS=: read -r filepath url; do
  (
    code=$(curl -k -gsLm30 --retry 3 --retry-delay 3 --retry-connrefused -o /dev/null -w "%{http_code}" -I "$url") || code=000
    if [ "$code" -lt 200 ] || [ "$code" -ge 400 ]; then
      sleep 1
      code=$(curl -k -gsLm30 --retry 3 --retry-delay 3 --retry-connrefused -o /dev/null -w "%{http_code}" -r 0-0 -A "$user_agent" -H "Accept-Language: en-US,en" -H "Connection: keep-alive" "$url") || code=000
    fi
    if [ "$code" -lt 200 ] || [ "$code" -ge 400 ]; then
      sleep 1
      request_id=$(curl -sS -G -H 'Accept: application/json' \
        --data-urlencode "host=$url" \
        --data-urlencode "max_nodes=1" \
        --data-urlencode "node=us3.node.check-host.net" \
        https://check-host.net/check-http \
        | jq -r .request_id) || request_id=""
      if [ -n "$request_id" ]; then
        sleep 5
        for _ in {1..5}; do
          new_code=$(curl -sS -H 'Accept: application/json' \
            "https://check-host.net/check-result/$request_id" \
            | jq -r -e '.[][0][3]') || new_code=000
          [[ "$new_code" =~ ^[0-9]+$ ]] || new_code=000
          # check-host.net reports 000 only while a node has not produced a
          # result yet (or the host is genuinely unreachable); any real HTTP
          # status it returns is authoritative, so adopt it and let the
          # WARN/FAIL/OK logic below classify it. Previously this accepted only
          # 2xx/3xx, which discarded the 403/429/503 WAF responses we treat as
          # WARN -- yielding a false FAIL for live-but-bot-protected hosts such
          # as hud.pytorch.org (pytorch/pytorch#188510).
          if [ "$new_code" -ge 100 ] && [ "$new_code" -le 599 ]; then
            code=$new_code
            break
          fi
          sleep 5
        done
      fi
    fi
    # Treat Cloudflare JS-challenge and rate-limit as success.
    if [[ "$code" == "403" || "$code" == "429" || "$code" == "503" ]]; then
      printf "${yellow}WARN %s${reset} ${cyan}%s${reset} %s\n" "$code" "$url" "$filepath"
      exit 0
    fi
    if [ "$code" -lt 200 ] || [ "$code" -ge 400 ]; then
      printf "${red}FAIL %s${reset} ${yellow}%s${reset} %s\n" "$code" "$url" "$filepath" >&2
      exit 1
    else
      printf "${green} OK  %s${reset} ${cyan}%s${reset} %s\n" "$code" "$url" "$filepath"
      exit 0
    fi
  ) &
  pids+=($!)
  while [ "$(running_jobs)" -ge "$max_jobs" ]; do
    sleep 1
  done
done < "$temp_dir/urls"

for pid in "${pids[@]}"; do
  wait "$pid" 2>/dev/null || {
    case $? in
      1) status=1 ;;
      127) ;;  # ignore "not a child" noise
      *) exit $? ;;
    esac
  }
done

exit $status
