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
#   make              build everything
#   make test         all the checks below except compare (no MIT sources needed)
#   make acc          accuracy of the C99 functions on the 16 sets data/ref_*.txt.gz
#   make special      special values (inf, NaN, signed zeros, overflow, underflow)
#   make test_cpp     C++ interface and C99 against data/ref_mpmath.txt
#   make cxx_check    the C99 sources compile as C++17
#   make check_guard  the C99 sources refuse -ffast-math, accept it with -fno-associative-math
#   make compare      comparison with the MIT package
#   make build/bench_tiles  build the tiled benchmark
#   make clean        remove build/ except the downloaded MIT sources
#   make clean_all    remove build/ including the downloaded MIT sources
# Variables: CXX CC ARCH VEC OPT BUILD, e.g. make CXX=icpx CC=icx
# make does not see a change of the variables: run `make clean` first or use another BUILD.

ARCH  ?= -march=native -mtune=native
OPT   ?= -O3 # -ffast-math
VEC   ?= $(if $(findstring x86_64,$(shell $(CXX) -dumpmachine)),-mprefer-vector-width=512)
BUILD ?= build

FLAGS    := $(OPT) $(ARCH) $(VEC) -Wall -Wextra -Ic99
CFLAGS   += $(FLAGS) -std=c99 -pedantic -ffp-contract=fast
CXXFLAGS += $(FLAGS) -std=c++17 -Icpp -Itests -I$(BUILD)/mit

HDRS     := $(wildcard c99/*.h cpp/*.h tests/*.hpp)
OBJ      := $(BUILD)/fad_fixed_y.o $(BUILD)/fad_any_z.o
LIB      := $(BUILD)/libfaddeeva_c99.so
C_APPS   := $(addprefix $(BUILD)/,example_c99 acc_c99 special_c99 bench_c99)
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

.PHONY: all clean clean_all test acc special test_cpp cxx_check check_guard compare $(ACC_RUNS)
all: $(LIB) $(C_APPS) $(CXX_APPS)

$(OBJ): $(BUILD)/%.o: c99/%.c $(HDRS) | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(LIB): c99/fad_fixed_y.c c99/fad_any_z.c $(HDRS) | $(BUILD)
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

$(MIT_APPS): $(BUILD)/Faddeeva.o $(MIT_SRC)
# The benchmark checks for non-finite results, which fast-math would optimize away.
$(BUILD)/bench_tiles: CXXFLAGS += -fno-fast-math
$(CXX_APPS): $(BUILD)/%: tests/%.cpp $(OBJ) $(HDRS)
	$(CXX) $(CXXFLAGS) $(filter %.cpp %.o,$^) -o $@ -lm

test: check_guard cxx_check special test_cpp acc

acc: $(ACC_RUNS)
$(ACC_RUNS): acc-%: $(BUILD)/acc_c99
	gzip -dc data/ref_$*.txt.gz > $(BUILD)/ref_$*.txt
	$(BUILD)/acc_c99 $(BUILD)/ref_$*.txt $* $(if $(filter $*,$(SETS_LINES)),lines)

special: $(BUILD)/special_c99
	$(BUILD)/special_c99

test_cpp: $(BUILD)/test
	$(BUILD)/test data/ref_mpmath.txt

compare: $(BUILD)/compare
	$(BUILD)/compare data/ref_mpmath.txt

cxx_check: | $(BUILD)
	$(CXX) $(FLAGS) -ffp-contract=fast -x c++ -std=c++17 -pedantic-errors -c c99/fad_any_z.c -o $(BUILD)/cxx_any_z.o
	$(CXX) $(FLAGS) -ffp-contract=fast -x c++ -std=c++17 -pedantic-errors -c c99/fad_fixed_y.c -o $(BUILD)/cxx_fixed_y.o

# the check of c99/fad_internal.h: -ffast-math must stop with its message, and compile with
# -fno-associative-math (only GCC and clang: the flags are theirs)
GUARD_MSG := floating point reassociation
check_guard: | $(BUILD)
	@if ! $(CC) -dM -E -x c /dev/null 2>/dev/null | grep -qE '__(GNUC|clang)__'; then \
	  echo "check_guard: WARNING: skipped, $(CC) is neither GCC nor clang"; exit 0; \
	fi; \
	for f in c99/fad_any_z.c c99/fad_fixed_y.c; do \
	  if $(CC) -Ic99 -std=c99 -ffast-math -c $$f -o $(BUILD)/guard.o 2> $(BUILD)/guard.log; then \
	    echo "check_guard: FAIL: $$f compiles with -ffast-math"; exit 1; \
	  fi; \
	  if ! grep -q '$(GUARD_MSG)' $(BUILD)/guard.log; then \
	    echo "check_guard: FAIL: $$f with -ffast-math stops for another reason:"; cat $(BUILD)/guard.log; exit 1; \
	  fi; \
	  if ! $(CC) -Ic99 -std=c99 -ffast-math -fno-associative-math -c $$f -o $(BUILD)/guard.o 2> $(BUILD)/guard.log; then \
	    echo "check_guard: FAIL: $$f does not compile with -ffast-math -fno-associative-math:"; \
	    cat $(BUILD)/guard.log; exit 1; \
	  fi; \
	done; \
	echo "check_guard: ok ($(CC): -ffast-math refused, -ffast-math -fno-associative-math accepted)"

$(BUILD):
	mkdir -p $@

clean:
	@if [ -d $(BUILD) ]; then \
	  find $(BUILD) -mindepth 1 -maxdepth 1 ! -name mit -exec rm -rf -- {} +; \
	fi

clean_all:
	rm -rf $(BUILD)
