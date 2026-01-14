#!/bin/bash
# Apply patches to external/pdebench to fix upstream bugs
#
# Usage: ./patches/apply-patches.sh [--check|--reverse]
#
# Options:
#   --check    Check if patches can be applied (dry run)
#   --reverse  Reverse/unapply the patches

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PDEBENCH_DIR="$PROJECT_ROOT/external/pdebench"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo "========================================"
echo "PDEBench Upstream Bug Patches"
echo "========================================"
echo ""

# Parse arguments
CHECK_ONLY=false
REVERSE=false
for arg in "$@"; do
    case $arg in
        --check)
            CHECK_ONLY=true
            ;;
        --reverse)
            REVERSE=true
            ;;
    esac
done

# Function to apply a patch
apply_patch() {
    local patch_file="$1"
    local patch_name="$(basename "$patch_file" .patch)"

    echo -n "Patch: $patch_name ... "

    if $CHECK_ONLY; then
        if patch -p1 -d "$PDEBENCH_DIR" --dry-run < "$patch_file" > /dev/null 2>&1; then
            echo -e "${GREEN}can be applied${NC}"
            return 0
        elif patch -p1 -d "$PDEBENCH_DIR" -R --dry-run < "$patch_file" > /dev/null 2>&1; then
            echo -e "${YELLOW}already applied${NC}"
            return 0
        else
            echo -e "${RED}FAILED (conflicts)${NC}"
            return 1
        fi
    elif $REVERSE; then
        if patch -p1 -d "$PDEBENCH_DIR" -R --dry-run < "$patch_file" > /dev/null 2>&1; then
            patch -p1 -d "$PDEBENCH_DIR" -R < "$patch_file"
            echo -e "${GREEN}reversed${NC}"
            return 0
        else
            echo -e "${YELLOW}not applied (skipping)${NC}"
            return 0
        fi
    else
        # Check if already applied
        if patch -p1 -d "$PDEBENCH_DIR" -R --dry-run < "$patch_file" > /dev/null 2>&1; then
            echo -e "${YELLOW}already applied${NC}"
            return 0
        fi
        # Apply the patch
        if patch -p1 -d "$PDEBENCH_DIR" < "$patch_file"; then
            echo -e "${GREEN}applied${NC}"
            return 0
        else
            echo -e "${RED}FAILED${NC}"
            return 1
        fi
    fi
}

# List of patches to apply
PATCHES=(
    "$SCRIPT_DIR/unet-device-fix.patch"
    "$SCRIPT_DIR/pinn-seed-fix.patch"
)

# Track results
FAILED=0

for patch in "${PATCHES[@]}"; do
    if [ -f "$patch" ]; then
        if ! apply_patch "$patch"; then
            ((FAILED++))
        fi
    else
        echo -e "${RED}Patch not found: $patch${NC}"
        ((FAILED++))
    fi
done

echo ""
echo "========================================"
if [ $FAILED -eq 0 ]; then
    if $CHECK_ONLY; then
        echo -e "${GREEN}All patches can be applied${NC}"
    elif $REVERSE; then
        echo -e "${GREEN}All patches reversed${NC}"
    else
        echo -e "${GREEN}All patches applied successfully${NC}"
    fi
    exit 0
else
    echo -e "${RED}$FAILED patch(es) failed${NC}"
    exit 1
fi
