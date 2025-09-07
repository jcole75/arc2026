#!/usr/bin/env python3
import os
import sys
import fnmatch

# --- Configuration ---
# The number of files to show in the output.
# This can be overridden by a command-line argument.
DEFAULT_TOP_N = 20

# The metric to sort files by. Options: 'bytes', 'lines', 'chars', 'tokens'
SORT_BY = 'bytes'

# The directory to search in.
SEARCH_DIR = '.'

# Set to a list of extensions to filter by, e.g., ['.py', '.md']
# Set to None to include all files.
ALLOWED_EXTENSIONS = ['.py', '.ipynb', '.md']
# ---------------------

def get_file_stats(path):
    """Gathers statistics for a single file."""
    try:
        bytes_size = os.path.getsize(path)
        
        lines = 0
        chars = 0
        
        # Heuristic: if a file has a null byte in the first 1KB, it's likely binary.
        # This avoids reading huge binary files into memory for char/line counts.
        is_binary = False
        try:
            with open(path, 'rb') as f:
                if b'\0' in f.read(1024):
                    is_binary = True
        except IOError:
            # Can't read the file, skip char/line counting
            is_binary = True

        if not is_binary:
            try:
                with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read()
                    lines = content.count('\n')
                    # If the file is not empty and doesn't end with a newline,
                    # the last line is not counted by .count(), so add 1.
                    if content and not content.endswith('\n'):
                        lines += 1
                    chars = len(content)
            except Exception:
                # Ignore files that can't be read as text for any reason
                pass
        else:
            # For binary files, we can still get a line count based on newline bytes.
            try:
                with open(path, 'rb') as f:
                    lines = sum(1 for _ in f)
            except Exception:
                lines = 0
            # Character count as defined by text characters is not meaningful for binary files.
            chars = 0

        return {
            'path': path,
            'lines': lines,
            'chars': chars,
            'bytes': bytes_size,
            'tokens': chars // 4
        }
    except (IOError, OSError):
        # Return None if file is inaccessible (e.g., broken symlink)
        return None

def get_gitignore_patterns(path='.'):
    """Reads and parses gitignore patterns from the .gitignore file."""
    gitignore_path = os.path.join(path, '.gitignore')
    patterns = []
    if os.path.exists(gitignore_path):
        with open(gitignore_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#'):
                    patterns.append(line)
    return patterns

def is_ignored(path, gitignore_patterns):
    """Checks if a file path matches any of the gitignore patterns."""
    # Normalize path to use forward slashes, which is what .gitignore uses
    path = path.replace(os.sep, '/')
    
    for pattern in gitignore_patterns:
        # Handle directory-only patterns (e.g., 'build/')
        if pattern.endswith('/'):
            # Match if the path starts with the pattern, or is the directory itself
            if path.startswith(pattern[:-1]) and (len(path) == len(pattern) - 1 or path[len(pattern) - 1] == '/'):
                return True
        # Handle file/wildcard patterns
        elif fnmatch.fnmatch(path, pattern) or \
             any(fnmatch.fnmatch(part, pattern) for part in path.split('/')):
            return True
    return False

def main():
    """Main function to find, sort, and print top N files."""
    
    # Allow overriding DEFAULT_TOP_N from the command line.
    if len(sys.argv) > 1:
        try:
            n = int(sys.argv[1])
        except ValueError:
            print(f"Usage: python3 {sys.argv[0]} [number_of_files]", file=sys.stderr)
            sys.exit(1)
    else:
        n = DEFAULT_TOP_N

    gitignore_patterns = get_gitignore_patterns(SEARCH_DIR)
    all_stats = []

    for root, dirs, files in os.walk(SEARCH_DIR):
        # Prune ignored directories from traversal
        # A copy of the list is needed because we are modifying it in place
        dirs[:] = [d for d in dirs if not is_ignored(os.path.join(root, d) + '/', gitignore_patterns)]
        
        for name in files:
            path = os.path.join(root, name)

            # Skip ignored files
            if is_ignored(path, gitignore_patterns):
                continue

            # If filtering by extension, skip files that don't match
            if ALLOWED_EXTENSIONS and not name.endswith(tuple(ALLOWED_EXTENSIONS)):
                continue
            
            # os.path.isfile() is important to avoid broken symlinks
            if os.path.isfile(path):
                stats = get_file_stats(path)
                if stats:
                    all_stats.append(stats)

    # Sort the collected stats based on the configured key
    all_stats.sort(key=lambda x: x[SORT_BY], reverse=True)

    # Print a formatted header for the output table
    print(f"{'BYTES':>12} {'LINES':>10} {'CHARS':>12} {'TOKENS':>10}   {'FILE'}")
    print("-" * 80)

    # Print the stats for the top N files
    for stats in all_stats[:n]:
        path_str = stats['path']
        
        # Truncate long paths for cleaner display
        if len(path_str) > 60:
            path_str = "..." + path_str[-57:]
        
        print(
            f"{stats['bytes']:>12,d} {stats['lines']:>10,d} {stats['chars']:>12,d} "
            f"{stats['tokens']:>10,d}   {path_str}"
        )

if __name__ == "__main__":
    main()
