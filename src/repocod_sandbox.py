"""Restricted local child for repository test execution."""
import ctypes as c
import errno
import json
import os
import platform
import resource
import sys
from pathlib import Path


def restrict_files(roots, writable):
    if platform.machine() != "x86_64":
        raise RuntimeError("This runner uses Linux x86-64 Landlock syscall numbers")
    libc = c.CDLL(None, use_errno=True)

    def syscall(number, *args):
        result = libc.syscall(number, *args)
        if result < 0:
            raise OSError(c.get_errno(), os.strerror(c.get_errno()))
        return result

    class Rule(c.Structure):
        _pack_ = 1
        _fields_ = [("allowed", c.c_uint64), ("fd", c.c_int32)]

    abi = syscall(444, None, 0, 1)
    if abi < 3:
        raise RuntimeError("Landlock ABI 3 or newer is required")
    handled = (1 << (16 if abi >= 5 else 15)) - 1
    access = c.c_uint64(handled)
    fd = syscall(444, c.byref(access), c.sizeof(access), 0)
    try:
        for path in [*roots, writable]:
            if not path.exists():
                continue
            rights = handled if path == writable else ((1 << 2) | (1 << 3) if path.is_dir() else 1 << 2)
            if path == Path("/dev/null"):
                rights |= (1 << 1) | (1 << 14)
            directory = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                rule = Rule(rights, directory)
                syscall(445, fd, 1, c.byref(rule), 0)
            finally:
                os.close(directory)
        if libc.prctl(38, 1, 0, 0, 0):
            raise OSError(c.get_errno(), "PR_SET_NO_NEW_PRIVS")
        syscall(446, fd, 0)
    finally:
        os.close(fd)


def restrict_syscalls():
    seccomp = c.CDLL("libseccomp.so.2")
    seccomp.seccomp_init.argtypes = [c.c_uint32]
    seccomp.seccomp_init.restype = c.c_void_p
    seccomp.seccomp_syscall_resolve_name.argtypes = [c.c_char_p]
    seccomp.seccomp_rule_add.argtypes = [c.c_void_p, c.c_uint32, c.c_int, c.c_uint]
    seccomp.seccomp_load.argtypes = [c.c_void_p]
    seccomp.seccomp_release.argtypes = [c.c_void_p]
    handle = seccomp.seccomp_init(0x7fff0000)
    if not handle:
        raise RuntimeError("Cannot initialize seccomp")
    deny = 0x00050000 | errno.EPERM
    try:
        for name in """socket connect bind listen accept accept4 execve execveat fork vfork clone clone3
                       kill tkill tgkill ptrace process_vm_readv process_vm_writev pidfd_getfd
                       pidfd_send_signal io_uring_setup io_uring_enter io_uring_register userfaultfd
                       bpf keyctl add_key request_key msgget semget shmget mount umount2 unshare
                       setns open_by_handle_at chmod fchmod fchmodat chown fchown fchownat
                       lchown""".split():
            number = seccomp.seccomp_syscall_resolve_name(name.encode())
            if number < 0 or seccomp.seccomp_rule_add(handle, deny, number, 0):
                raise RuntimeError(f"Cannot restrict {name}")
        if seccomp.seccomp_load(handle):
            raise RuntimeError("Cannot load seccomp")
    finally:
        seccomp.seccomp_release(handle)


def main():
    root, deps, work = map(Path, sys.argv[1:4])
    tests = sys.argv[4:]
    sys.path[:0] = [str(root), str(deps)]
    os.chdir(root)
    resource.setrlimit(resource.RLIMIT_CPU, (24, 25))
    resource.setrlimit(resource.RLIMIT_AS, (3 * 2**30, 3 * 2**30))
    resource.setrlimit(resource.RLIMIT_FSIZE, (2**20, 2**20))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    restrict_files([Path("/usr"), Path("/etc/localtime"), Path("/etc/ld.so.cache"),
                    Path("/dev/null"), Path("/dev/urandom"), Path(sys.prefix), root], work)
    restrict_syscalls()
    if tests == ["--sandbox-probe"]:
        import socket
        denied = 0
        for action in (lambda: Path("/etc/passwd").read_bytes(), socket.socket, os.fork):
            try:
                action()
            except PermissionError:
                denied += 1
        assert denied == 3
        return
    import pytest

    outcomes = {"passed": 0, "failed": 0, "skipped": 0}

    class Outcomes:
        def pytest_runtest_logreport(self, report):
            if report.when == "call" or report.skipped or report.failed:
                outcomes[report.outcome] += 1

    status = pytest.main(["-q", "-p", "no:cacheprovider", "--basetemp", str(work / "pytest"),
                          "-W", "ignore", *tests], plugins=[Outcomes()])
    print("AISYS_PYTEST " + json.dumps({"status": int(status), **outcomes}), flush=True)
    return int(status)


if __name__ == "__main__":
    raise SystemExit(main())
