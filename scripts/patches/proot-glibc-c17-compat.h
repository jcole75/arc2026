/*
 * Keep a PRoot binary built on a newer glibc runnable on Kaggle's glibc 2.35.
 *
 * Modern glibc enables the ISO C23 strtol/scanf symbol redirects whenever
 * _GNU_SOURCE is enabled.  PRoot needs GNU interfaces, but it does not need
 * the C23 0b integer parsing extension.  Pre-include this header when building
 * PRoot so those calls retain their long-established symbol versions.
 */
#include <features.h>

#undef __GLIBC_USE_C2X_STRTOL
#define __GLIBC_USE_C2X_STRTOL 0
