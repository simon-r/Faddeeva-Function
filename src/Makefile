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

# Faddeeva w(z): builds the library and the programs in build/. Plain `make` runs nothing.
# The MIT Faddeeva sources (for compare, bench_rand and bench_tiles) are downloaded into build/mit/.
#   make                 build everything
#   make test            all the checks below except compare (no MIT sources needed)
#   make selftest        fad_selftest(), the check that a program can call, with the flags of the library
#   make acc             accuracy of the C99 functions on the 16 sets data/ref_*.txt.gz
#   make lower           relative error, overflow and signs for Im z < 0 (data/lower_half_plane.txt.gz)
#   make special         special values (inf, NaN, signed zeros, overflow, underflow)
#   make test_cpp        C++ interface and C99 against data/ref_mpmath.txt
#   make cxx_check       the C99 sources compile as C++17
#   make check_fastmath  the checks again on the sources compiled with -ffast-math, in build/fastmath
#   make check_speed     are the array functions vectorized? (make test only prints a warning)
#   make compare         comparison with the MIT package
#   make build/bench_tiles  build the tiled benchmark
#   make clean           remove build/ except the downloaded MIT sources
#   make clean_all       remove build/ including the downloaded MIT sources
# Variables: CXX CC ARCH VEC OPT BUILD, e.g. make CXX=icpx CC=icx
# make does not see a change of the variables: run `make clean` first or use another BUILD.

ARCH  ?= -march=native -mtune=native
OPT   ?= -O3
VEC   ?= $(if $(findstring x86_64,$(shell $(CXX) -dumpmachine)),-mprefer-vector-width=512)
BUILD ?= build

FLAGS    := $(OPT) $(ARCH) $(VEC) -Wall -Wextra -Ic99
CFLAGS   += $(FLAGS) -std=c99 -pedantic -ffp-contract=fast
CXXFLAGS += $(FLAGS) -std=c++17 -Icpp -Itests -I$(BUILD)/mit

HDRS     := $(wildcard c99/*.h cpp/*.h tests/*.hpp)
SRC      := $(addprefix c99/,fad_any_z.c fad_fixed_y.c fad_selftest.c)
OBJ      := $(SRC:c99/%.c=$(BUILD)/%.o)
LIB      := $(BUILD)/libfaddeeva_c99.so
C_APPS   := $(addprefix $(BUILD)/,example_c99 bench_c99 speed_c99 selftest_c99)
C_TESTS  := $(addprefix $(BUILD)/,acc_c99 lower_c99 special_c99)
MIT_APPS := $(addprefix $(BUILD)/,compare bench_rand bench_tiles)
CXX_APPS := $(addprefix $(BUILD)/,example_cpp test bench) $(MIT_APPS)

MIT_URL := http://ab-initio.mit.edu
MIT_SRC := $(BUILD)/mit/Faddeeva.cc $(BUILD)/mit/Faddeeva.hh
SHA256_Faddeeva.cc := 46dc0d4e7d81ddcce5a95953b97d31696ffb424228e751aac10dfd9aeb3430a0
SHA256_Faddeeva.hh := c21f02ba67af33f56eb89eba23286f0c01af3c9a3142b7664fa5303874e6316a

# reference sets; those of SETS_LINES are lines of constant y (fixed-y functions checked too)
SETS       := $(patsubst data/ref_%.txt.gz,%,$(wildcard data/ref_*.txt.gz))
SETS_LINES := lines lines0 lines2 stokes
ACC_RUNS   := $(addprefix acc-,$(SETS))

.PHONY: all clean clean_all test acc special selftest lower test_cpp cxx_check check_fastmath check_speed \
        warn_speed compare $(ACC_RUNS)
all: $(LIB) $(C_APPS) $(C_TESTS) $(CXX_APPS)

$(OBJ): $(BUILD)/%.o: c99/%.c $(HDRS) | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(LIB): $(SRC) $(HDRS) | $(BUILD)
	$(CC) $(CFLAGS) -fPIC -shared $(filter %.c,$^) -o $@ -lm

$(MIT_SRC): $(BUILD)/mit/%:
	mkdir -p $(@D)
	curl -fsSL $(MIT_URL)/$* -o $@.tmp
	echo "$(SHA256_$*)  $@.tmp" | sha256sum -c -
	mv $@.tmp $@

$(BUILD)/Faddeeva.o: $(MIT_SRC)
	$(CXX) $(OPT) $(ARCH) -std=c++17 -w -c $< -o $@

$(C_APPS): $(BUILD)/%: tests/%.c $(OBJ) $(HDRS)
	$(CC) $(CFLAGS) $(filter %.c %.o,$^) -o $@ -lm

# the library has the flags of the user; the programs that judge its results have IEEE arithmetic
$(C_TESTS): $(BUILD)/%: tests/%.c $(OBJ) $(HDRS)
	$(CC) $(CFLAGS) -fno-fast-math $(filter %.c %.o,$^) -o $@ -lm

$(MIT_APPS): $(BUILD)/Faddeeva.o $(MIT_SRC)
# These two check for non-finite results or compare bits, which fast-math would optimize away.
$(BUILD)/bench_tiles $(BUILD)/test: CXXFLAGS += -fno-fast-math
$(CXX_APPS): $(BUILD)/%: tests/%.cpp $(OBJ) $(HDRS)
	$(CXX) $(CXXFLAGS) $(filter %.cpp %.o,$^) -o $@ -lm

test: cxx_check selftest special lower test_cpp acc check_fastmath warn_speed

acc: $(ACC_RUNS)
$(ACC_RUNS): acc-%: $(BUILD)/acc_c99
	gzip -dc data/ref_$*.txt.gz > $(BUILD)/ref_$*.txt
	$(BUILD)/acc_c99 $(BUILD)/ref_$*.txt $* $(if $(filter $*,$(SETS_LINES)),lines)

special: $(BUILD)/special_c99
	$(BUILD)/special_c99

selftest: $(BUILD)/selftest_c99
	$(BUILD)/selftest_c99

lower: $(BUILD)/lower_c99
	gzip -dc data/lower_half_plane.txt.gz > $(BUILD)/lower_half_plane.txt
	$(BUILD)/lower_c99 $(BUILD)/lower_half_plane.txt

check_speed: $(BUILD)/speed_c99
	$(BUILD)/speed_c99 strict

warn_speed: $(BUILD)/speed_c99
	$(BUILD)/speed_c99

test_cpp: $(BUILD)/test
	$(BUILD)/test data/ref_mpmath.txt

compare: $(BUILD)/compare
	$(BUILD)/compare data/ref_mpmath.txt

cxx_check: | $(BUILD)
	for f in $(SRC); do \
	  $(CXX) $(FLAGS) -ffp-contract=fast -x c++ -std=c++17 -pedantic-errors -c $$f -o $(BUILD)/cxx_check.o || exit 1; \
	done

# GCC and clang only: the flag is theirs
check_fastmath:
	@if $(CC) -dM -E -x c /dev/null 2>/dev/null | grep -qE '__(GNUC|clang)__'; then \
	  $(MAKE) --no-print-directory BUILD=$(BUILD)/fastmath OPT="$(OPT) -ffast-math" \
	    selftest special lower acc-core acc-near_axis acc-negative_y acc-trapb; \
	else echo "check_fastmath: WARNING: skipped, $(CC) is neither GCC nor clang"; fi

$(BUILD):
	mkdir -p $@

clean:
	@if [ -d $(BUILD) ]; then \
	  find $(BUILD) -mindepth 1 -maxdepth 1 ! -name mit -exec rm -rf -- {} +; \
	fi

clean_all:
	rm -rf $(BUILD)
