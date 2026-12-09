DOCKER_REGISTRY          ?= docker.io
DOCKER_ORG               ?= $(shell docker info 2>/dev/null | sed '/Username:/!d;s/.* //')
DOCKER_IMAGE             ?= pytorch
DOCKER_FULL_NAME          = $(DOCKER_REGISTRY)/$(DOCKER_ORG)/$(DOCKER_IMAGE)

ifeq ("$(DOCKER_ORG)","")
$(warning WARNING: No docker user found using results from whoami)
DOCKER_ORG                = $(shell whoami)
endif

CUDA_VERSION_SHORT       ?= 12.6
CUDA_VERSION             ?= 12.6.3
CUDNN_VERSION            ?= 9
BASE_RUNTIME              = ubuntu:24.04
BASE_DEVEL                = ubuntu:24.04
CMAKE_VARS               ?=

# The conda channel to use to install cudatoolkit
CUDA_CHANNEL              = nvidia
# The conda channel to use to install pytorch / torchvision
INSTALL_CHANNEL          ?= whl

CUDA_PATH                ?= cpu
ifneq ("$(CUDA_VERSION_SHORT)","cpu")
CUDA_PATH                = cu$(subst .,,$(CUDA_VERSION_SHORT))
endif

PYTHON_VERSION           ?= 3.11
# Match versions that start with v followed by a number, to avoid matching with tags like ciflow
PYTORCH_VERSION          ?= $(shell git describe --tags --always --match "v[1-9]*.*")
# Can be either official / dev
BUILD_TYPE               ?= dev
BUILD_PROGRESS           ?= auto
# Intentionally left blank
TRITON_VERSION           ?=
# Changes on every invocation, so the Dockerfile step that resolves the torch
# dependency versions always runs; it is cheap and must see the current index.
RESOLVE_CACHE_BUST       ?= $(shell date -u +%Y%m%d%H%M%S)
BUILD_ARGS                = --build-arg BASE_IMAGE=$(BASE_IMAGE) \
							--build-arg PYTHON_VERSION=$(PYTHON_VERSION) \
							--build-arg CUDA_VERSION=$(CUDA_VERSION) \
							--build-arg CUDA_PATH=$(CUDA_PATH) \
							--build-arg PYTORCH_VERSION=$(PYTORCH_VERSION) \
							--build-arg INSTALL_CHANNEL=$(INSTALL_CHANNEL) \
							--build-arg TRITON_VERSION=$(TRITON_VERSION) \
							--build-arg RESOLVE_CACHE_BUST=$(RESOLVE_CACHE_BUST) \
							--build-arg BUILD_TYPE=$(BUILD_TYPE) \
							--build-arg CMAKE_VARS="$(CMAKE_VARS)"
EXTRA_DOCKER_BUILD_FLAGS ?=

BUILD                    ?= build
# Intentionally left blank
PLATFORMS_FLAG           ?=
PUSH_FLAG                ?=
USE_BUILDX               ?=
BUILD_PLATFORMS          ?=
WITH_PUSH                ?= false
# BuildKit registry cache (buildx only), e.g. ghcr.io/pytorch/pytorch-nightly:buildcache-x.
# Lets a builder with an empty local cache reuse the layers an earlier build
# produced, with the same digests, so the unchanged layers of a nightly image
# are not pushed, or pulled by users, again. Read on every build; written only
# when pushing, and a failure to write never fails the build.
CACHE_REF                ?=
# Setup buildx flags
ifneq ("$(USE_BUILDX)","")
BUILD                     = buildx build
ifneq ("$(BUILD_PLATFORMS)","")
PLATFORMS_FLAG            = --platform="$(BUILD_PLATFORMS)"
endif
# Only set platforms flags if using buildx
ifeq ("$(WITH_PUSH)","true")
PUSH_FLAG                 = --push
# Published builds share the BuildKit pods with PR builds, so they build
# without any cache a PR build could have written; --cache-to still refreshes
# CACHE_REF for later builds.
EXTRA_DOCKER_BUILD_FLAGS += --no-cache
endif
ifneq ("$(CACHE_REF)","")
EXTRA_DOCKER_BUILD_FLAGS += --cache-from=type=registry,ref=$(CACHE_REF)
ifeq ("$(WITH_PUSH)","true")
EXTRA_DOCKER_BUILD_FLAGS += --cache-to=type=registry,ref=$(CACHE_REF),mode=max,image-manifest=true,oci-mediatypes=true,ignore-error=true
endif
endif
endif

DOCKER_BUILD              = docker $(BUILD) \
								--progress=$(BUILD_PROGRESS) \
								$(EXTRA_DOCKER_BUILD_FLAGS) \
								$(PLATFORMS_FLAG) \
								$(PUSH_FLAG) \
								--target $(BUILD_TYPE) \
								-t $(DOCKER_FULL_NAME):$(DOCKER_TAG) \
								$(BUILD_ARGS) .
DOCKER_PUSH               = docker push $(DOCKER_FULL_NAME):$(DOCKER_TAG)

.PHONY: all
all: devel-image

DEVEL_TAG                 = $(PYTORCH_VERSION)-cuda$(CUDA_VERSION_SHORT)-cudnn$(CUDNN_VERSION)-devel
ifeq ("$(CUDA_VERSION_SHORT)","cpu")
RUNTIME_TAG               = $(PYTORCH_VERSION)-runtime
else
RUNTIME_TAG               = $(PYTORCH_VERSION)-cuda$(CUDA_VERSION_SHORT)-cudnn$(CUDNN_VERSION)-runtime
endif

devel-image devel-push print-devel-image-ref: DOCKER_TAG := $(DEVEL_TAG)
runtime-image runtime-push print-runtime-image-ref: DOCKER_TAG := $(RUNTIME_TAG)

.PHONY: print-devel-image-ref print-runtime-image-ref
print-devel-image-ref print-runtime-image-ref:
	@printf '%s\n' '$(DOCKER_FULL_NAME):$(DOCKER_TAG)'

.PHONY: devel-image
devel-image: BASE_IMAGE := $(BASE_DEVEL)
devel-image: BUILD_TYPE := dev
devel-image:
	$(DOCKER_BUILD)

.PHONY: devel-push
devel-push: BASE_IMAGE := $(BASE_DEVEL)
devel-push:
	$(DOCKER_PUSH)

.PHONY: runtime-image
runtime-image: BASE_IMAGE := $(BASE_RUNTIME)
runtime-image: BUILD_TYPE := official
runtime-image:
	$(DOCKER_BUILD)

.PHONY: runtime-push
runtime-push: BASE_IMAGE := $(BASE_RUNTIME)
runtime-push:
	$(DOCKER_PUSH)

.PHONY: clean
clean:
	-docker rmi -f $(shell docker images -q $(DOCKER_FULL_NAME))
