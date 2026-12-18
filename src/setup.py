# Copyright (C) 2026 Simone Riva
#
# This file is part of Faddeeva-Function.
#
# This library is free software; you can redistribute it and/or modify it under
# the terms of the GNU Lesser General Public License version 2.1, as published
# by the Free Software Foundation.
#
# This library is distributed in the hope that it will be useful, but WITHOUT
# ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public License for more
# details.
#
# You should have received a copy of the GNU Lesser General Public License along
# with this library; if not, see <https://www.gnu.org/licenses/>.
#
# SPDX-License-Identifier: LGPL-2.1-only

"""Compiles the C99 kernels into fastwofz/libfaddeeva_c99.{so,dylib}; the metadata is in pyproject.toml.

The library is loaded with ctypes: it is a plain shared library, not a Python extension module,
so one wheel works with every Python 3 version on the same platform.

Environment variables:
  CC             compiler
  FASTWOFZ_ARCH  value of -march (default: native, i.e. optimized for this machine only);
                 "none" = no -march. Set it to build wheels for other machines, e.g. x86-64-v3.
"""
import os
import platform
import sys
import tempfile
from glob import glob

from setuptools import Extension, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_ext import build_ext
from setuptools.errors import CompileError, PlatformError

LIB_EXT = ".dylib" if sys.platform == "darwin" else ".so"


class BuildLibrary(build_ext):
    def get_ext_filename(self, fullname):
        # fixed name expected by fastwofz/__init__.py, without the Python ABI suffix
        return os.path.join(*fullname.split(".")) + LIB_EXT

    def accepts(self, flag):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "probe.c")
            with open(src, "w") as f:
                f.write("int probe(void) { return 0; }\n")
            try:
                self.compiler.compile([src], output_dir=tmp, extra_postargs=["-Werror", flag])
            except CompileError:
                return False
        return True

    def build_extension(self, ext):
        if self.compiler.compiler_type == "msvc":
            raise PlatformError("fastwofz: the C99 kernels have not been ported to MSVC")
        # same flags as the Makefile
        flags = ["-O3", "-std=c99", "-ffp-contract=fast"]
        arch = os.environ.get("FASTWOFZ_ARCH", "native")
        if arch == "native":
            if self.accepts("-march=native"):  # not accepted e.g. by macOS universal2 builds
                flags.append("-march=native")
        elif arch not in ("", "none"):
            flags.append("-march=" + arch)
        if platform.machine().lower() in ("x86_64", "amd64") and self.accepts("-mprefer-vector-width=512"):
            flags.append("-mprefer-vector-width=512")
        ext.extra_compile_args = flags
        super().build_extension(ext)


class PlatformWheel(bdist_wheel):
    def get_tag(self):
        return "py3", "none", super().get_tag()[2]


setup(
    ext_modules=[
        Extension(
            "fastwofz.libfaddeeva_c99",
            sources=["c99/fad_any_z.c", "c99/fad_fixed_y.c"],
            depends=sorted(glob("c99/*.h")),
            include_dirs=["c99"],
            libraries=["m"],
        )
    ],
    cmdclass={"build_ext": BuildLibrary, "bdist_wheel": PlatformWheel},
)
