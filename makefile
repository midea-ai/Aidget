# Static runtime build. Model conversion and host-side checks are separate tools.
.DEFAULT_GOAL := all
.DELETE_ON_ERROR:

-include make.inc

BUILD_DIR ?= build
OBJ_DIR := $(BUILD_DIR)/obj
TARGET_LIB := $(BUILD_DIR)/libaidget.a
TARGET_EXEC := $(BUILD_DIR)/aidget
PYTHON ?= python3
DEMO_DIR := $(BUILD_DIR)/demo
CC ?= cc
AR ?= ar
ifneq ($(strip $(CROSS_COMPILE)),)
CC := $(CROSS_COMPILE)gcc
AR := $(CROSS_COMPILE)ar
endif

GENERATED_DIR ?= models/generated
MODEL ?=
PROFILE ?= speed
ifeq ($(PROFILE),size)
OPT_FLAGS := -Os
else ifeq ($(PROFILE),speed)
OPT_FLAGS := -O3
SPEED_FLAGS := -DAIDGET_OPT_SPEED=1
else
$(error PROFILE must be size or speed)
endif
CFLAGS ?= $(OPT_FLAGS)
# Optional: LTO=1 requires compiler/linker support on the deployment toolchain.
ifeq ($(LTO),1)
CFLAGS += -flto
LDFLAGS += -flto
endif
# C_FLAGS_EXTRA and LDFLAGS_EXTRA remain supported for existing make.inc files.
C_FLAGS := $(CFLAGS) $(SPEED_FLAGS) -DUSE_TENSORFLOW_ROUNDING -DUSE_FAST_EXP
C_FLAGS += -ffunction-sections -fdata-sections $(C_FLAGS_EXTRA)
CPP_FLAGS := $(CPPFLAGS) -Iruntime/include -I$(GENERATED_DIR)
# Optional scalar column blocking: no packed weights or tensor workspace.
# Keep off by default: code size and register spills depend on the target.
MATMUL_BLOCK4 ?= 0
ifeq ($(MATMUL_BLOCK4),1)
CPP_FLAGS += -DAIDGET_MATMUL_BLOCK4=1
else ifneq ($(MATMUL_BLOCK4),0)
$(error MATMUL_BLOCK4 must be 0 or 1)
endif
GEMM_ROW2 ?= 0
ifeq ($(GEMM_ROW2),1)
CPP_FLAGS += -DAIDGET_GEMM_ROW2=1
else ifneq ($(GEMM_ROW2),0)
$(error GEMM_ROW2 must be 0 or 1)
endif
CONV_PACK4 ?= 0
ifeq ($(CONV_PACK4),1)
CPP_FLAGS += -DAIDGET_CONV_PACK4=1
else ifneq ($(CONV_PACK4),0)
$(error CONV_PACK4 must be 0 or 1)
endif
CONV_DIRECT ?= 0
ifeq ($(CONV_DIRECT),1)
ifneq ($(CONV_PACK4),1)
$(error CONV_DIRECT=1 requires CONV_PACK4=1)
endif
CPP_FLAGS += -DAIDGET_CONV_DIRECT=1
else ifneq ($(CONV_DIRECT),0)
$(error CONV_DIRECT must be 0 or 1)
endif
# Reuse one packed FP32 filter across two interior output positions.
CONV_ROW2 ?= 0
ifeq ($(CONV_ROW2),1)
ifneq ($(CONV_DIRECT),1)
$(error CONV_ROW2=1 requires CONV_DIRECT=1)
endif
CPP_FLAGS += -DAIDGET_CONV_ROW2=1
else ifneq ($(CONV_ROW2),0)
$(error CONV_ROW2 must be 0 or 1)
endif
# Optional ESP-IDF / official ESP-NN backend. Link the SDK-built package;
# do not rebuild or rename upstream sources as part of the generic Make build.
ESP_NN ?= 0
ESP_NN_PATH ?= third_party/esp-nn
ifeq ($(ESP_NN),1)
ifeq ($(wildcard $(ESP_NN_PATH)/include/esp_nn.h),)
$(error ESP_NN_PATH must point to the ESP-NN repository)
endif
CPP_FLAGS += -DAIDGET_ESP_NN=1 -I$(ESP_NN_PATH)/include -I$(ESP_NN_PATH)/src/common
else ifneq ($(ESP_NN),0)
$(error ESP_NN must be 0 or 1)
endif
ESP_NN_NATIVE ?= 0
ifeq ($(ESP_NN_NATIVE),1)
ifneq ($(ESP_NN),1)
$(error ESP_NN_NATIVE=1 requires ESP_NN=1)
endif
CPP_FLAGS += -DAIDGET_ESP_NN_NATIVE=1
else ifneq ($(ESP_NN_NATIVE),0)
$(error ESP_NN_NATIVE must be 0 or 1)
endif
# Optional CMSIS-NN scalar/DSP backend. Sources are compiled unchanged.
CMSIS_NN ?= 0
CMSIS_NN_PATH ?= third_party/CMSIS-NN
ifeq ($(CMSIS_NN),1)
ifeq ($(wildcard $(CMSIS_NN_PATH)/Include/arm_nnfunctions.h),)
$(error CMSIS_NN_PATH must point to the CMSIS-NN repository)
endif
CPP_FLAGS += -DAIDGET_CMSIS_NN=1 -I$(CMSIS_NN_PATH)/Include
CMSIS_NN_LIB := $(BUILD_DIR)/libcmsis-nn.a
CMSIS_NN_SRCS := $(filter-out %_f32.c %_f16.c,$(wildcard $(CMSIS_NN_PATH)/Source/*/*.c))
else ifneq ($(CMSIS_NN),0)
$(error CMSIS_NN must be 0 or 1)
endif
# Diagnostics are opt-in; plain make builds a silent deployment runtime.
DIAGNOSTIC_OPTIONS := AIDGET_ENABLE_LOGGING AIDGET_ENABLE_ASSERTS AIDGET_ENABLE_DEBUG_PRINTF AIDGET_ENABLE_TIME_TEST AIDGET_ENABLE_TENSOR_DUMP
CPP_FLAGS += $(foreach option,$(DIAGNOSTIC_OPTIONS),$(if $(filter 1 yes true,$($(option))),-D$(option)=1))

# Decide linker options from the compiler target, not the machine running Make.
TARGET_TRIPLE := $(shell $(CC) -dumpmachine 2>/dev/null)
ifneq ($(findstring darwin,$(TARGET_TRIPLE)),)
GC_FLAGS := -Wl,-dead_strip
else
GC_FLAGS := -Wl,--gc-sections
endif
LINK_FLAGS := $(LDFLAGS) $(GC_FLAGS) $(LDFLAGS_EXTRA)
LDLIBS ?= -lm

RUNTIME_DIRS := runtime/src runtime/src/common runtime/src/operators $(if $(filter 1,$(CMSIS_NN) $(ESP_NN)),runtime/src/backends) $(SOURCE_PATHS_EXTRA)
LIB_SRCS := $(sort $(foreach dir,$(RUNTIME_DIRS),$(wildcard $(dir)/*.c) $(wildcard $(dir)/*.S)))
CMSIS_NN_OBJS := $(addprefix $(OBJ_DIR)/,$(addsuffix .o,$(basename $(CMSIS_NN_SRCS))))
LIB_OBJS := $(addprefix $(OBJ_DIR)/,$(addsuffix .o,$(basename $(LIB_SRCS))))

# Never silently build a version-only program when a requested model is missing.
ifeq ($(CHECK),1)
$(error CHECK=1 is no longer supported; use make demo or make MODEL=name)
endif
ifneq ($(strip $(MODEL)),)
DEMO_SRC := $(GENERATED_DIR)/$(MODEL)_demo.c
endif
ifneq ($(strip $(DEMO_SRC)),)
DEMO_OBJ := $(OBJ_DIR)/$(basename $(DEMO_SRC)).o
all: $(TARGET_LIB) $(CMSIS_NN_LIB) $(TARGET_EXEC)
else
all: $(TARGET_LIB) $(CMSIS_NN_LIB)
endif

COMPILE_CONFIG := $(BUILD_DIR)/.compile-config
LINK_CONFIG := $(BUILD_DIR)/.link-config

# Content signatures also work with Make versions using one-second timestamps.
COMPILE_SIGNATURE := $(shell printf '%s\n' '$(CC)' '$(CPP_FLAGS)' '$(C_FLAGS)' | cksum)
LINK_SIGNATURE := $(shell printf '%s\n' '$(CC)' '$(AR)' '$(LINK_FLAGS)' '$(LDLIBS)' '$(ESP_NN_LIB)' '$(LIB_SRCS)' '$(CMSIS_NN_SRCS)' '$(DEMO_SRC)' | cksum)
ifneq ($(COMPILE_SIGNATURE),$(shell cat $(COMPILE_CONFIG) 2>/dev/null))
.PHONY: $(COMPILE_CONFIG)
endif
ifneq ($(LINK_SIGNATURE),$(shell cat $(LINK_CONFIG) 2>/dev/null))
.PHONY: $(LINK_CONFIG)
endif

$(COMPILE_CONFIG):
	@mkdir -p $(dir $@)
	@printf '%s\n' '$(COMPILE_SIGNATURE)' > $@

$(LINK_CONFIG):
	@mkdir -p $(dir $@)
	@printf '%s\n' '$(LINK_SIGNATURE)' > $@

$(OBJ_DIR)/%.o: %.c $(COMPILE_CONFIG)
	@mkdir -p $(dir $@)
	$(CC) $(CPP_FLAGS) $(C_FLAGS) -MMD -MP -c $< -o $@

$(OBJ_DIR)/%.o: %.S $(COMPILE_CONFIG)
	@mkdir -p $(dir $@)
	$(CC) $(CPP_FLAGS) $(C_FLAGS) -MMD -MP -c $< -o $@

$(TARGET_LIB): $(LIB_OBJS) $(LINK_CONFIG) $(COMPILE_CONFIG)
	@mkdir -p $(dir $@)
	@rm -f $@.tmp
	$(AR) rcs $@.tmp $(LIB_OBJS)
	@mv $@.tmp $@

ifeq ($(CMSIS_NN),1)
$(CMSIS_NN_LIB): $(CMSIS_NN_OBJS) $(LINK_CONFIG) $(COMPILE_CONFIG)
	@mkdir -p $(dir $@)
	@rm -f $@.tmp
	$(AR) rcs $@.tmp $(CMSIS_NN_OBJS)
	@mv $@.tmp $@
endif

ifneq ($(strip $(DEMO_SRC)),)
$(DEMO_SRC):
	@printf '%s\n' 'Missing $(DEMO_SRC). Convert the model before building MODEL=$(MODEL).' >&2
	@exit 1

$(TARGET_EXEC): $(DEMO_OBJ) $(TARGET_LIB) $(CMSIS_NN_LIB) $(LINK_CONFIG) $(COMPILE_CONFIG)
	$(CC) $(LINK_FLAGS) -o $@ $(DEMO_OBJ) $(TARGET_LIB) $(CMSIS_NN_LIB) $(ESP_NN_LIB) $(LDLIBS)
endif

$(BUILD_DIR)/aidget-version: $(OBJ_DIR)/tools/demo/version.o $(TARGET_LIB) $(CMSIS_NN_LIB) $(LINK_CONFIG) $(COMPILE_CONFIG)
	$(CC) $(LINK_FLAGS) -o $@ $(OBJ_DIR)/tools/demo/version.o $(TARGET_LIB) $(CMSIS_NN_LIB) $(ESP_NN_LIB) $(LDLIBS)

info: $(BUILD_DIR)/aidget-version
	$(BUILD_DIR)/aidget-version

test:
	$(PYTHON) -m pytest

# A reproducible native smoke test, without model downloads or TensorFlow.
demo:
	$(PYTHON) tools/demo/create_model.py "$(DEMO_DIR)/add.tflite"
	$(PYTHON) tools/converter/converter.py "$(DEMO_DIR)/add.tflite" add_demo --out-dir "$(DEMO_DIR)/generated" --alloc-method greedy_esf
	$(MAKE) MODEL=add_demo CHECK=0 GENERATED_DIR="$(DEMO_DIR)/generated" BUILD_DIR="$(DEMO_DIR)/runtime" all
	"$(DEMO_DIR)/runtime/aidget"

# Retain existing quality/style commands; generated and vendored code are excluded.
CHECKDIRS := tools tests examples
quality:
	$(PYTHON) -m ruff check $(CHECKDIRS) --exclude schema.py
	$(PYTHON) -m isort --check-only --profile black $(CHECKDIRS) --skip schema.py
	$(PYTHON) -m flake8 $(CHECKDIRS) --exclude schema.py --max-line-length 200 --extend-ignore E203

style:
	$(PYTHON) -m ruff format $(CHECKDIRS) --exclude schema.py
	$(PYTHON) -m isort --profile black $(CHECKDIRS) --skip schema.py

help:
	@printf '%s\n' 'make                        Build silent deployment runtime (diagnostics off)' \
	  'make PROFILE=size           Optimize code size (-Os)' \
	  'make PROFILE=speed          Optimize inference speed (-O3; default)' \
	  'make MATMUL_BLOCK4=1        Opt-in FP32 matmul column blocking (default: 0)' \
	  'make CONV_PACK4=1          Use converter --conv-pack4 weights (default: 0)' \
	  'make CONV_PACK4=1 CONV_DIRECT=1 CONV_ROW2=1  Optional paired direct convolution' \
	  'make GEMM_ROW2=1           Opt-in scalar FP32 GEMM row reuse (default: 0)' \
	  'make demo                   Convert, build and run a tiny local model' \
	  'make MODEL=name             Link models/generated/name_demo.c' \
	  'make info                   Run the host version example' \
	  'make AIDGET_ENABLE_LOGGING=1       Enable runtime logging for development' \
	  'make test PYTHON=python3     Run unit and build regression tests' \
	  'make runtime-format-check   Check operator C formatting' \
	  'make runtime-format         Format operator C sources' \
	  'make BUILD_DIR=build/target  Use a separate toolchain output directory' \
	  'make clean                  Remove the selected build directory'

clean:
	@test -n "$(BUILD_DIR)" && test "$(BUILD_DIR)" != / && test "$(BUILD_DIR)" != . && test "$(BUILD_DIR)" != ..
	rm -rf -- "$(BUILD_DIR)"

.PHONY: all clean test demo info help quality style
-include $(CMSIS_NN_OBJS:.o=.d) $(LIB_OBJS:.o=.d) $(DEMO_OBJ:.o=.d) $(OBJ_DIR)/tools/demo/version.d

# Host-only formatting; does not change deployment flags or dependencies.
CLANG_FORMAT ?= clang-format
OPERATOR_SOURCES := $(wildcard runtime/src/operators/*.c)
.PHONY: runtime-format runtime-format-check
runtime-format:
	$(CLANG_FORMAT) -i $(OPERATOR_SOURCES)

runtime-format-check:
	$(CLANG_FORMAT) --dry-run --Werror $(OPERATOR_SOURCES)
