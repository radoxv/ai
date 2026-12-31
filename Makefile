SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
export V_C_ERROR_BUG_REPORT_DISABLED := 1

# Verified compiler baseline is pinned in .v-version and tools/v-commit.
# If bootstrapping a local compiler archive under .toolchain/v, verify its
# SHA-256 before extraction and remove .toolchain/v/AGENTS.md after unzipping.
V ?= $(or $(wildcard .toolchain/v/v),$(shell command -v v))
VLINT ?= $(shell command -v vlint)
DRIFT ?= $(shell command -v drift)
COUNTERGREEN_RUNNER ?= v-hermetic
VERSION := $(shell sed -n "s/^[[:space:]]*version: '\(.*\)'[[:space:]]*$$/\1/p" v.mod)
EPOCH := $(shell git log -1 --format=%ct 2>/dev/null || date +%s)
OUT ?= .build/dist
BIN ?=
MODULE_DIRS := models tokenizer kvcache guard multimodal structured inference generate retrieval eval toolcall runs training embodied serving skills agents edge tiny vla world
FMT_TARGETS := $(wildcard *.v) $(MODULE_DIRS) examples
VMOD_ROOT := $(CURDIR)/.build/vmodules
VMODULES_PATH := $(VMOD_ROOT):$(shell dirname '$(CURDIR)'):$(HOME)/.vmodules

COVERAGE_FILES := agents/agents.v ai.v edge/edge.v embodied/embodied.v eval/error_rate.v \
	eval/eval.v generate/generate.v guard/guard.v inference/finite_scan.v inference/inference.v \
	inference/timed.v kvcache/kvcache.v kvcache/radix.v models/models.v multimodal/multimodal.v \
	retrieval/retrieval.v runs/runs.v serving/serving.v skills/skills.v structured/structured.v \
	tiny/tiny.v tokenizer/tokenizer.v toolcall/toolcall.v training/training.v vla/vla.v world/world.v

.PHONY: vmod-shim test coverage fmt vet lsan lint tsan check check-ci-imports check-docs ext-probe drift-check drift-gate bridge-provenance countergreen check package clean

vmod-shim:
	@mkdir -p '$(VMOD_ROOT)'
	@ln -sfn '$(CURDIR)' '$(VMOD_ROOT)/ai'

test: vmod-shim
	V='$(V)' VMODULES='$(VMODULES_PATH)' python3 tools/test.py

coverage: vmod-shim
	rm -rf -- .build/cover
	mkdir -p .build/cover
	VMODULES='$(VMODULES_PATH)' '$(V)' -coverage .build/cover test ./*_test.v $(MODULE_DIRS)
	'$(V)' cover --json .build/cover/report.json .build/cover
	@set --; for file in $(COVERAGE_FILES); do \
		path=$$(realpath -e -- "$$file") || exit 1; set -- "$$@" --expect "$$path"; \
	done; python3 tools/check_v_coverage.py .build/cover/report.json --fail-under 55 "$$@"

fmt:
	'$(V)' fmt -verify $(FMT_TARGETS)

vet: vmod-shim
	@mapfile -t v_files < <(find . \( -path './tools' -o -path './.build' -o -path './.vendor' -o -path './.drift*' -o -path './.toolchain' \) -prune -o -type f -name '*.v' -print | sed 's|^\./||' | sort); \
	if [ "$${#v_files[@]}" -eq 0 ]; then echo "no .v files found" >&2; exit 1; fi; \
	out=$$(VMODULES='$(VMODULES_PATH)' '$(V)' vet "$${v_files[@]}" 2>&1); \
	if [ -n "$$out" ]; then echo "$$out" >&2; exit 1; fi

# Compile and run every module test binary AND public example directly under
# -gc none + ASan/LSan/UBSan to verify 0 leaks without instrumenting vtest.
lsan: vmod-shim
	@mkdir -p .build/lsan
	@mapfile -t test_files < <(find . \( -path './tools' -o -path './.build' -o -path './.vendor' -o -path './.drift*' -o -path './.toolchain' \) -prune -o -type f -name '*_test.v' -print | sed 's|^\./||' | sort); \
	if [ "$${#test_files[@]}" -eq 0 ]; then echo "no *_test.v files found" >&2; exit 1; fi; \
	for f in "$${test_files[@]}"; do \
		slug="$${f%.v}"; \
		slug="$${slug//\//_}"; \
		out=".build/lsan/$$slug"; \
		echo "[lsan] $$f"; \
		VMODULES='$(VMODULES_PATH)' '$(V)' -nocache -skip-running -gc none -cc gcc -cflags '-O0 -fsanitize=address,leak,undefined' -o "$$out" "$$f"; \
		ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 LSAN_OPTIONS=exitcode=23 \
		UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 "$$out"; \
	done
	@shopt -s nullglob; examples=(examples/*/main.v); \
	if [ "$${#examples[@]}" -eq 0 ]; then echo "no examples/*/main.v files found" >&2; exit 1; fi; \
	for f in "$${examples[@]}"; do \
		dir="$${f%/main.v}"; \
		out=".build/lsan/$${dir//\//_}"; \
		echo "[lsan] $$f"; \
		VMODULES='$(VMODULES_PATH)' '$(V)' -nocache -gc none -cc gcc -cflags '-O0 -fsanitize=address,leak,undefined' -o "$$out" "$$dir"; \
		ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 LSAN_OPTIONS=exitcode=23 \
		UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 "$$out" >/dev/null; \
	done

# Verify an external VMODULES consumer can import vlib/cache alongside ai and all
# 21 submodules (zero shadowing), compile transitive generic fields under
# -skip-unused (including ai.runs -> storage.journal), and run under both default
# GC and -gc none + ASan/LSan/UBSan.
ext-probe: vmod-shim
	@tmp='$(CURDIR)/.build/ext-probe.'$$$$; mkdir -p "$$tmp"; \
	trap 'rm -rf "$$tmp"' EXIT; \
	printf 'module main\nimport cache as vcache\nimport ai\nimport ai.kvcache\nfn main() {\n\t_ = vcache.new_lru[int, int](4)\n\t_ = ai.version\n\t_ = kvcache.EvictionPolicy.lru\n}\n' > "$$tmp/shadow_check.v"; \
	VMODULES='$(VMODULES_PATH)' '$(V)' -W -check "$$tmp/shadow_check.v"; \
	printf 'module main\nimport ai\nimport ai.models\nimport ai.tokenizer\nimport ai.kvcache\nimport ai.guard\nimport ai.multimodal\nimport ai.structured\nimport ai.inference\nimport ai.generate\nimport ai.retrieval\nimport ai.eval\nimport ai.toolcall\nimport ai.runs\nimport ai.training\nimport ai.embodied\nimport ai.serving\nimport ai.skills\nimport ai.agents\nimport ai.edge\nimport ai.tiny\nimport ai.vla\nimport ai.world\nimport base.context as bctx\nimport base.errors\nimport base.resources\nimport codec\nimport observe\nimport state\nimport storage.journal\nimport storage.pages\nfn probe() ! {\n\tassert ai.version == \x27$(VERSION)\x27\n\t_ = models.LicenseClass.permissive_oss\n\t_ = tokenizer.OffsetUnit.bytes\n\t_ = kvcache.EvictionPolicy.lru\n\t_ = guard.EffectKind.tool_invoke\n\t_ = multimodal.Modality.image\n\t_ = structured.GrammarKind.json_schema_object\n\t_ = inference.PrecisionMode.fp64_strict\n\t_ = generate.StopReason.eos_token\n\t_ = retrieval.err_invalid_config\n\t_ = eval.RiskweirOutcome.pass_zero\n\t_ = toolcall.allows_raw_shell_strings()\n\t_ = training.OptimizerKind.sgd\n\t_ = embodied.has_actuator_authority()\n\t_ = serving.FairnessPolicy.round_robin_tenant\n\t_ = skills.has_direct_resource_access()\n\t_ = agents.allows_direct_model_tool_execution()\n\t_ = edge.PrivacyTier.local_only_strict\n\t_ = tiny.is_desktop_tensor_compatible()\n\t_ = vla.allows_automatic_physical_execution()\n\t_ = world.predictions_are_observed_facts()\n\tclk := observe.system_clock_ref(.system_utc)!\n\tctx := bctx.background()\n\tmut sess := runs.open_run(&ctx, runs.RunId{ tenant_id: \x27t1\x27, id: \x27r1\x27 }, runs.RunStoreConfig{\n\t\tjournal_path: \x27%s/probe_run.jrnl\x27\n\t\tjournal_cfg: journal.JournalConfig{ durability: pages.DurabilityMode.buffered_write, checksum: codec.ChecksumPolicy.crc32c, recovery: journal.RecoveryMode.strict_fail, max_record_bytes: 4096, max_total_bytes: 65536 }\n\t\treceipt_cfg: state.ReceiptLedgerConfig{ max_entries: 16, capacity_policy: state.CapacityPolicy.reject_when_full, max_id_bytes: 128, max_payload_bytes: 4096 }\n\t\tmax_steps: 16\n\t\tmax_payload_bytes: 4096\n\t\tglobal_token_budget: resources.finite_limit(1000)\n\t\tglobal_effect_budget: resources.finite_limit(16)\n\t\tclock: clk\n\t})!\n\tdefer { sess.close() or { errors.destroy_error(err) }; sess.destroy() }\n\tassert sess.is_valid()\n}\nfn main() {\n\tprobe() or { errors.destroy_error(err); exit(1) }\n}\n' "$$tmp" > "$$tmp/shadow_probe.v"; \
	VMODULES='$(VMODULES_PATH)' '$(V)' -W -o "$$tmp/shadow_gc" "$$tmp/shadow_probe.v"; \
	"$$tmp/shadow_gc" >/dev/null; \
	rm -f "$$tmp/probe_run.jrnl"; \
	VMODULES='$(VMODULES_PATH)' '$(V)' -W -nocache -gc none -cc gcc -cflags '-O0 -fsanitize=address,leak,undefined' -o "$$tmp/shadow_lsan" "$$tmp/shadow_probe.v"; \
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 LSAN_OPTIONS=exitcode=23 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 "$$tmp/shadow_lsan" >/dev/null; \
	cp examples/basic/main.v "$$tmp/ext_probe.v"; \
	VMODULES='$(VMODULES_PATH)' '$(V)' -W -o "$$tmp/ext_gc" "$$tmp/ext_probe.v"; \
	"$$tmp/ext_gc" >/dev/null; \
	VMODULES='$(VMODULES_PATH)' '$(V)' -W -nocache -gc none -cc gcc -cflags '-O0 -fsanitize=address,leak,undefined' -o "$$tmp/ext_lsan" "$$tmp/ext_probe.v"; \
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 LSAN_OPTIONS=exitcode=23 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 "$$tmp/ext_lsan" >/dev/null

lint:
	@test -n '$(VLINT)' || { echo 'vlint not found in PATH' >&2; exit 2; }
	'$(VLINT)' check-config --config vlint.toml .
	'$(VLINT)' --config vlint.toml --fail-on-warn --check-suppressions .

check-imports:
	python3 tools/check_imports.py

check-docs: vmod-shim
	V='$(V)' VMODULES='$(VMODULES_PATH)' python3 tools/check_docs.py --check-snippets

drift-check:
	@test -n '$(DRIFT)' || { echo 'drift not found in PATH' >&2; exit 2; }
	'$(DRIFT)' check .drift

drift-gate: bridge-provenance vmod-shim
	@test -n '$(DRIFT)' || { echo 'drift not found in PATH' >&2; exit 2; }
	@rm -rf .build/events .build/mut-events .build/resolved
	@mkdir -p .build/resolved .build/events .build/mut-events
	'$(DRIFT)' show .drift/contracts --as json --out .build/resolved >/dev/null
	'$(DRIFT)' mutants .drift/contracts --out .build/mutants.json >/dev/null
	VJOBS=1 VMODULES='$(VMODULES_PATH):$(CURDIR)/tools/drift/bridges' DRIFT_CLI='$(DRIFT)' \
		DRIFT_RESOLVED=.build/resolved DRIFT_EVENTS=.build/events \
		DRIFT_MUTANTS=.build/mutants.json DRIFT_MUTATION_EVENTS=.build/mut-events \
		'$(V)' -W -gc none test tools/drift/tests
	'$(DRIFT)' gate .drift/contracts --events .build/events \
		--mutants .build/mutants.json --mutation-events .build/mut-events --explain

bridge-provenance:
	sha256sum -c --quiet tools/drift/bridges/drift_v/PROVENANCE.sha256

countergreen: export CG_DIR_INPUT := $(COUNTERGREEN_DIR)
countergreen: export CG_CONFIG_INPUT := $(COUNTERGREEN_CONFIG)
countergreen: export CG_RUNNER_INPUT := $(COUNTERGREEN_RUNNER)
countergreen:
	@repo=$$(pwd -P); \
	for name in COUNTERGREEN_DIR COUNTERGREEN_CONFIG; do \
		case "$$name" in \
			COUNTERGREEN_DIR) input="$$CG_DIR_INPUT";; \
			COUNTERGREEN_CONFIG) input="$$CG_CONFIG_INPUT";; \
		esac; \
		if [[ -z "$$input" ]]; then echo "countergreen: $$name is required and must be outside the candidate repo" >&2; exit 2; fi; \
		if ! path=$$(realpath -e -- "$$input"); then echo "countergreen: invalid $$name: $$input" >&2; exit 2; fi; \
		case "$$path" in "$$repo"|"$$repo"/*) echo "countergreen: $$name must be outside the candidate repo" >&2; exit 2;; esac; \
		case "$$name" in COUNTERGREEN_DIR) cg_dir="$$path";; COUNTERGREEN_CONFIG) config="$$path";; esac; \
	done; \
	if ! replay=$$(realpath -e -- "$$cg_dir/scripts/review_replay.py") || \
	   [[ ! -f "$$config" || ! -f "$$replay" || "$$replay" == "$$repo/"* ]]; then \
		echo "countergreen: expected an external policy file and Countergreen replay script" >&2; exit 2; \
	fi; \
	cd -- "$$(dirname -- "$$config")"; \
	python3 -B "$$replay" $(COUNTERGREEN_ARGS) --config "$$config" \
		--runner "$$CG_RUNNER_INPUT" --repo-root "$$repo"

check: check-imports check-docs ext-probe fmt vet test lsan lint drift-check drift-gate bridge-provenance


TSAN_TESTS := guard/guard_test.v runs/runs_test.v generate/generate_test.v inference/inference_test.v

tsan: vmod-shim
	@mkdir -p .build/tsan
	@for f in $(TSAN_TESTS); do \
		slug="$${f%.v}"; \
		slug="$${slug//\//_}"; \
		out=".build/tsan/$$slug"; \
		echo "[tsan] $$f"; \
		VMODULES='$(VMODULES_PATH)' '$(V)' -nocache -skip-running -gc none -cc gcc -cflags '-O0 -fsanitize=thread' -o "$$out" "$$f"; \
		TSAN_OPTIONS=halt_on_error=1 setarch "$$(uname -m)" -R "$$out"; \
	done

check-ci: check tsan

package:
	tools/package.sh ai '$(VERSION)' '$(EPOCH)' '$(OUT)' $(if $(BIN),'$(BIN)')

clean:
	rm -rf .build dist
