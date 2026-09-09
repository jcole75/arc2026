/*
 * Small compatibility shim for Bun/OpenCode under PRoot 5.1.0.
 *
 * PRoot 5.1.0 on the Vast container returns ENOENT for the statx syscall
 * even when newfstatat/open work. Bun's native file tools use statx and then
 * report an existing workspace file as missing. Keep this shim narrow: use
 * the host libc statx implementation first, and fall back to the translated
 * newfstatat syscall only for the ENOENT/EINVAL/ENOSYS failures observed in
 * the PRoot guest. It is loaded only inside an isolated PRoot guest.
 */

#define _GNU_SOURCE

#include <errno.h>
#include <fcntl.h>
#include <linux/stat.h>
#include <stdarg.h>
#include <stdint.h>
#include <string.h>
#include <dlfcn.h>
#include <sys/syscall.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

static void fill_statx(struct statx *out, const struct stat *in, unsigned int mask) {
    memset(out, 0, sizeof(*out));
    out->stx_mask = mask;
    out->stx_blksize = (uint32_t)in->st_blksize;
    out->stx_nlink = (uint32_t)in->st_nlink;
    out->stx_uid = (uint32_t)in->st_uid;
    out->stx_gid = (uint32_t)in->st_gid;
    out->stx_mode = (uint16_t)in->st_mode;
    out->stx_ino = (uint64_t)in->st_ino;
    out->stx_size = (uint64_t)in->st_size;
    out->stx_blocks = (uint64_t)in->st_blocks;
    out->stx_attributes_mask = 0;
    out->stx_atime.tv_sec = in->st_atim.tv_sec;
    out->stx_atime.tv_nsec = in->st_atim.tv_nsec;
    out->stx_mtime.tv_sec = in->st_mtim.tv_sec;
    out->stx_mtime.tv_nsec = in->st_mtim.tv_nsec;
    out->stx_ctime.tv_sec = in->st_ctim.tv_sec;
    out->stx_ctime.tv_nsec = in->st_ctim.tv_nsec;
    out->stx_btime.tv_sec = 0;
    out->stx_btime.tv_nsec = 0;
    out->stx_rdev_major = major(in->st_rdev);
    out->stx_rdev_minor = minor(in->st_rdev);
    out->stx_dev_major = major(in->st_dev);
    out->stx_dev_minor = minor(in->st_dev);
}

int statx(int dirfd, const char *pathname, int flags, unsigned int mask, struct statx *buf) {
    long rc = syscall(SYS_statx, dirfd, pathname, flags, mask, buf);
    if (rc == 0) {
        return 0;
    }
    int saved = errno;
    if (saved != ENOENT && saved != EINVAL && saved != ENOSYS) {
        return (int)rc;
    }

    struct stat legacy;
    int at_flags = flags & (AT_SYMLINK_NOFOLLOW | AT_EMPTY_PATH);
    rc = syscall(SYS_newfstatat, dirfd, pathname, &legacy, at_flags);
    if (rc != 0) {
        return (int)rc;
    }
    fill_statx(buf, &legacy, mask);
    return 0;
}

/* Bun's libuv build may call the imported libc syscall() entry point instead
 * of the exported statx() wrapper. Intercept that one syscall number too. */
static long (*real_syscall)(long number, ...) = NULL;

__attribute__((constructor)) static void init_real_syscall(void) {
    real_syscall = (long (*)(long, ...))dlsym(RTLD_NEXT, "syscall");
}

long syscall(long number, ...) {
    if (real_syscall == NULL) {
        errno = ENOSYS;
        return -1;
    }
    va_list ap;
    va_start(ap, number);
    unsigned long a1 = va_arg(ap, unsigned long);
    unsigned long a2 = va_arg(ap, unsigned long);
    unsigned long a3 = va_arg(ap, unsigned long);
    unsigned long a4 = va_arg(ap, unsigned long);
    unsigned long a5 = va_arg(ap, unsigned long);
    unsigned long a6 = va_arg(ap, unsigned long);
    va_end(ap);
    if (number != SYS_statx) {
        return real_syscall(number, a1, a2, a3, a4, a5, a6);
    }

    int dirfd = (int)a1;
    const char *pathname = (const char *)a2;
    int flags = (int)a3;
    unsigned int mask = (unsigned int)a4;
    struct statx *buf = (struct statx *)a5;
    struct stat legacy;
    int at_flags = flags & (AT_SYMLINK_NOFOLLOW | AT_EMPTY_PATH);
    long rc = real_syscall(SYS_newfstatat, dirfd, pathname, &legacy, at_flags, 0, 0);
    if (rc != 0) {
        return rc;
    }
    fill_statx(buf, &legacy, mask);
    return 0;
}
