# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Build, validate, and benchmark the random LeNet-5 tutorial on the host."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import tflite

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = Path(__file__).resolve().parent
TOLERANCE = 1e-4


def profile_settings(profile):
    speed = int(profile == "speed")
    return {
        "LTO": 1,
        "CONV_PACK4": speed,
        "GEMM_ROW2": speed,
        "MATMUL_BLOCK4": speed,
    }


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def resources(args):
    report = json.loads(
        (args.generated_dir / "analysis/mnist/resources.json").read_text()
    )
    if report["model"] != "mnist" or report["source_sha256"] != digest(args.model):
        raise ValueError("Model and generated code differ. Repeat the conversion step.")
    expected_layout = "pack4" if args.profile == "speed" else "standard"
    if report["conv_weight_layout"] != expected_layout:
        option = (
            "with --conv-pack4" if args.profile == "speed" else "without --conv-pack4"
        )
        raise ValueError(f"The {args.profile} profile requires conversion {option}.")
    if (
        report["neon"]
        or report["int8_backend"] != "native"
        or report["fp32_conv_kernel"] != "im2col"
    ):
        raise ValueError(
            "This tutorial uses native C kernels without optional backends or --conv-direct."
        )
    model = tflite.Model.GetRootAsModel(args.model.read_bytes(), 0)
    if model.SubgraphsLength() != 1:
        raise ValueError("This runner requires the single-subgraph tutorial model.")
    graph = model.Subgraphs(0)
    for direction, shape in (("Inputs", [1, 32, 32, 1]), ("Outputs", [1, 10])):
        if getattr(graph, direction + "Length")() != 1:
            raise ValueError("The tutorial requires one input and one output.")
        tensor = graph.Tensors(getattr(graph, direction)(0))
        if (
            tensor.Type() != tflite.TensorType.FLOAT32
            or list(tensor.ShapeAsNumpy()) != shape
        ):
            raise ValueError(
                f"Expected FLOAT32 {direction.lower()} with shape {shape}."
            )
    for field, minimum in (("activation_arena", 1), ("scratch", 0)):
        value = report["bytes"][field]
        if not isinstance(value, int) or value < minimum:
            raise ValueError(f"Invalid {field} size in resources.json.")
    return report


def runner_path(args):
    return args.build_dir / (
        "mnist_runner.exe" if sys.platform == "win32" else "mnist_runner"
    )


def fingerprints(args):
    files = {
        "model": args.model,
        "header": args.generated_dir / "mnist.h",
        "parameters": args.generated_dir / "mnist_params.h",
        "resources": args.generated_dir / "analysis/mnist/resources.json",
        "runner_source": EXAMPLE / "run.c",
        "executable": runner_path(args),
    }
    return {name: digest(path) for name, path in files.items()}


def build(args, report):
    args.build_dir.mkdir(parents=True, exist_ok=True)
    optimization = "-O3" if args.profile == "speed" else "-Os"
    # Keep this native tutorial build independent of a local cross-toolchain make.inc.
    settings = {
        "MODEL": "mnist",
        "GENERATED_DIR": args.generated_dir,
        "BUILD_DIR": args.build_dir,
        "PROFILE": args.profile,
        "CC": args.cc,
        "AR": args.ar,
        "CROSS_COMPILE": "",
        # Command-line variables override Makefile +=, so include LTO explicitly.
        "CFLAGS": f"{optimization} -flto",
        "CPPFLAGS": "",
        "C_FLAGS_EXTRA": "",
        "LDFLAGS": "-flto",
        "LDFLAGS_EXTRA": "",
        "SOURCE_PATHS_EXTRA": "",
        "LDLIBS": "-lm",
        "CHECK": 0,
        **profile_settings(args.profile),
    }
    for option in (
        "CMSIS_NN",
        "ESP_NN",
        "ESP_NN_NATIVE",
        "CONV_DIRECT",
        "CONV_ROW2",
        "AIDGET_ENABLE_LOGGING",
        "AIDGET_ENABLE_ASSERTS",
        "AIDGET_ENABLE_DEBUG_PRINTF",
        "AIDGET_ENABLE_TIME_TEST",
        "AIDGET_ENABLE_TENSOR_DUMP",
    ):
        settings[option] = 0
    make_command = ["make", *[f"{key}={value}" for key, value in settings.items()]]
    compile_command = [
        args.cc,
        "-std=c11",
        optimization,
        "-flto",
        "-ffunction-sections",
        "-fdata-sections",
        "-DUSE_TENSORFLOW_ROUNDING",
        "-DUSE_FAST_EXP",
        f"-I{ROOT / 'runtime/include'}",
        f"-I{args.generated_dir}",
        f"-DMNIST_ARENA_BYTES={report['bytes']['activation_arena']}",
        f"-DMNIST_SCRATCH_BYTES={report['bytes']['scratch']}",
        str(EXAMPLE / "run.c"),
        str(args.build_dir / "libaidget.a"),
        "-lm",
        "-Wl,-dead_strip" if sys.platform == "darwin" else "-Wl,--gc-sections",
        "-o",
        str(runner_path(args)),
    ]
    if args.profile == "speed":
        compile_command[2:2] = [
            "-DAIDGET_OPT_SPEED=1",
            "-DAIDGET_CONV_PACK4=1",
            "-DAIDGET_GEMM_ROW2=1",
            "-DAIDGET_MATMUL_BLOCK4=1",
        ]
    print(
        f"Building Aidget({args.profile}); weights: {report['weight_storage']}...",
        flush=True,
    )
    with (args.build_dir / "build.log").open("w") as log:
        for command in (make_command, compile_command):
            result = subprocess.run(
                command,
                check=False,
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            if result.returncode:
                raise RuntimeError(f"Build failed; see {args.build_dir / 'build.log'}")
    compiler = subprocess.check_output([args.cc, "--version"], text=True).splitlines()[
        0
    ]
    save_json(
        args.build_dir / "build_info.json",
        {
            "profile": args.profile,
            "settings": profile_settings(args.profile),
            "weight_storage": report["weight_storage"],
            "compiler": compiler,
            "fingerprints": fingerprints(args),
            "commands": [make_command, compile_command],
        },
    )
    print(f"Demo:   {args.build_dir / 'aidget'}")
    print(f"Runner: {runner_path(args)}")


def require_build(args):
    info = json.loads((args.build_dir / "build_info.json").read_text())
    if (
        info["profile"] != args.profile
        or info.get("settings") != profile_settings(args.profile)
        or info["fingerprints"] != fingerprints(args)
    ):
        raise ValueError("Files changed since compilation. Repeat the build step.")
    return info


def run_native(args, image, warmup=0, runs=1):
    # Native-endian FP32 is shared by Python and the executable on this host.
    image = np.asarray(image, dtype=np.float32)
    if image.shape != (1, 32, 32, 1) or not np.all(np.isfinite(image)):
        raise ValueError("Input must be finite FLOAT32 data with shape [1, 32, 32, 1].")
    with tempfile.TemporaryDirectory(prefix="input-", dir=args.build_dir) as directory:
        input_path = Path(directory) / "input.f32"
        image.tofile(input_path)
        result = subprocess.run(
            [str(runner_path(args)), str(input_path), str(warmup), str(runs)],
            capture_output=True,
            text=True,
            check=False,
        )
    if result.returncode:
        raise RuntimeError(
            result.stderr.strip() or result.stdout.strip() or "Native inference failed."
        )
    data = json.loads(result.stdout)
    output = np.asarray(data["output"], dtype=np.float64)
    latency = np.asarray(data["latency_ms"], dtype=np.float64)
    if output.shape != (10,) or not np.all(np.isfinite(output)):
        raise ValueError("Native output is invalid.")
    if (
        latency.shape != (runs,)
        or not np.all(np.isfinite(latency))
        or np.any(latency < 0)
    ):
        raise ValueError("Native timing samples are invalid.")
    return output, latency


def validation_inputs():
    shape = (1, 32, 32, 1)
    yield "zeros", np.zeros(shape, dtype=np.float32)
    yield "ones", np.ones(shape, dtype=np.float32)
    yield "ramp", np.linspace(0, 1, 1024, dtype=np.float32).reshape(shape)
    yield (
        "checkerboard",
        (np.indices((32, 32)).sum(axis=0) % 2).astype(np.float32).reshape(shape),
    )
    rng = np.random.default_rng(42)
    for i in range(8):
        yield f"random_{i}", rng.uniform(0, 1, shape).astype(np.float32)


def check(args, info):
    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    interpreter = Interpreter(
        model_path=str(args.model),
        num_threads=1,
        experimental_op_resolver_type=OpResolverType.BUILTIN_REF,
    )
    interpreter.allocate_tensors()
    input_index = interpreter.get_input_details()[0]["index"]
    output_index = interpreter.get_output_details()[0]["index"]
    cases = []
    for name, image in validation_inputs():
        interpreter.set_tensor(input_index, image)
        interpreter.invoke()
        expected = interpreter.get_tensor(output_index).reshape(-1).astype(np.float64)
        # Repeated calls exercise input restoration and static buffer reuse.
        actual, _ = run_native(args, image, warmup=1, runs=3)
        finite = expected.shape == (10,) and np.all(np.isfinite(expected))
        error = float(np.max(np.abs(actual - expected))) if finite else None
        passed = error is not None and error <= TOLERANCE
        cases.append(
            {
                "input": name,
                "passed": passed,
                "max_abs_error": error,
                "aidget": actual.tolist(),
                "tflite": expected.tolist(),
            }
        )
        print(f"{'PASS' if passed else 'FAIL'}  {name:12s}  max_abs_error={error}")
    passed = all(case["passed"] for case in cases)
    output = args.build_dir / "consistency.json"
    save_json(
        output,
        {
            "passed": passed,
            "absolute_tolerance": TOLERANCE,
            "cases": cases,
            "litert_version": importlib.metadata.version("ai-edge-litert"),
            "reference": "LiteRT BUILTIN_REF",
            "build": info,
        },
    )
    if not passed:
        raise ValueError(f"Consistency check failed. Details: {output}")
    print(f"PASS: {len(cases)} synthetic inputs; all 10 outputs within {TOLERANCE:g}.")
    print(f"Results: {output}")


def benchmark(args, report, info):
    _, samples = run_native(args, np.ones((1, 32, 32, 1)), args.warmup, args.runs)
    mean = float(np.mean(samples))
    if mean <= 0:
        raise ValueError("Timer resolution is insufficient for this measurement.")
    summary = {
        "mean_ms": mean,
        "median_ms": float(np.median(samples)),
        "p95_ms": float(np.percentile(samples, 95)),
        "min_ms": float(np.min(samples)),
        "max_ms": float(np.max(samples)),
        "inference_calls_per_second": 1000.0 / mean,
    }
    output = args.build_dir / "benchmark.json"
    save_json(
        output,
        {
            "profile": args.profile,
            "settings": profile_settings(args.profile),
            "weight_storage": report["weight_storage"],
            "host": platform.platform(),
            "cpu": platform.machine(),
            "warmup": args.warmup,
            "runs": args.runs,
            "input": "ones",
            "timing_scope": "mnist_model_run only; input restoration and I/O excluded; timer overhead included",
            "summary": summary,
            "samples_ms": samples.tolist(),
            "model_file_bytes": args.model.stat().st_size,
            "runner_file_bytes": runner_path(args).stat().st_size,
            "model_resources": report["bytes"],
            "build": info,
        },
    )
    print(f"Aidget({args.profile}): {args.warmup} warmups, {args.runs} measured calls")
    print(f"Weight storage: {report['weight_storage']}; LTO: on")
    print(
        f"Latency (ms): mean {mean:.6f}, median {summary['median_ms']:.6f}, p95 {summary['p95_ms']:.6f}"
    )
    print(f"Inference-only rate: {summary['inference_calls_per_second']:.2f} calls/s")
    print(
        f"Activation arena: {report['bytes']['activation_arena']} bytes; separate scratch: {report['bytes']['scratch']} bytes"
    )
    print(f"Results: {output}")


def bounded_count(minimum):
    def parse(text):
        value = int(text)
        if not minimum <= value <= 1000000:
            raise argparse.ArgumentTypeError(f"Must be between {minimum} and 1000000.")
        return value

    return parse


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("build", "check", "benchmark"):
        command = commands.add_parser(name)
        command.add_argument("--profile", choices=("speed", "size"), default="speed")
        command.add_argument(
            "--model", type=Path, default=EXAMPLE / "lenet5_random.tflite"
        )
        command.add_argument(
            "--generated-dir",
            type=Path,
            help="Generated sources (default: build/mnist/generated/<profile>)",
        )
        command.add_argument("--build-dir", type=Path)
        if name == "build":
            command.add_argument(
                "--cc", default="cc", help="Native GCC/Clang compiler executable"
            )
            command.add_argument("--ar", default="ar")
        if name == "benchmark":
            command.add_argument("--warmup", type=bounded_count(0), default=20)
            command.add_argument("--runs", type=bounded_count(1), default=200)
    args = parser.parse_args(argv)
    args.model = args.model.resolve()
    args.generated_dir = (
        args.generated_dir or ROOT / "build/mnist/generated" / args.profile
    ).resolve()
    args.build_dir = (args.build_dir or ROOT / "build/mnist" / args.profile).resolve()
    try:
        report = resources(args)
        if args.command == "build":
            build(args, report)
        elif args.command == "check":
            check(args, require_build(args))
        else:
            benchmark(args, report, require_build(args))
    except (
        OSError,
        ValueError,
        KeyError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
