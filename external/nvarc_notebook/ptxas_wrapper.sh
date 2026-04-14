#!/bin/bash
# ptxas wrapper to handle .version 8.8 -> 8.7 mismatch on Kaggle

# Find the real ptxas
REAL_PTXAS="/usr/local/cuda-12.8/bin/ptxas"
if [ ! -f "$REAL_PTXAS" ]; then
    REAL_PTXAS=$(which ptxas)
fi

# We are looking for a .ptx file in the arguments
PTX_FILE=""
for arg in "$@"; do
    if [[ "$arg" == *.ptx ]]; then
        PTX_FILE="$arg"
        break
    fi
done

if [ -n "$PTX_FILE" ] && [ -f "$PTX_FILE" ]; then
    # Create a temporary file for the patched PTX
    TEMP_PTX=$(mktemp)
    sed 's/\.version 8\.[89]/\.version 8.7/g' "$PTX_FILE" > "$TEMP_PTX"
    
    # Replace the original file or just point to the new one?
    # Subprocess.run usually passes the file path.
    # If we modify the file in-place, it's safer.
    cp "$TEMP_PTX" "$PTX_FILE"
    rm "$TEMP_PTX"
fi

# Call the real ptxas with all original arguments
exec "$REAL_PTXAS" "$@"
