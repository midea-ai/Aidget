# TFLite and Aidget output validation

Dependencies and execution steps are documented in the [usage guide](../../../../docs/USAGE.md#reference-output-validation). This directory provides result parsing, reference inference, and numerical comparisons.

## Command

```sh
python -m pytest tools/check/tflite/consistency/consistency_check.py \
  --reference result.txt --input-mode ones
```

- `--reference`: select a `.txt` or `.json` result file explicitly; defaults to `result.txt`.
- `--input-mode ones`: the default, matching generated demos.
- `--input-mode linear`: an optional increasing sequence for floating-point inputs; INT8/UINT8 inputs remain filled with ones.

Real application inputs require a separate validation workflow. The checker does not infer data sources from tensor sizes.

## Result format

The text format is:

```text
[tflite model] models/example.tflite
Output 0 (tensor 27): [0.1, 0.2, 0.3]
```

Each `[tflite model]` entry starts an independent execution case, even if the model path is repeated. `Output 0` identifies the zero-based position in the model's output list; `tensor 27` is the TFLite tensor index used for reference comparisons. Multiple outputs are printed on separate lines with their own positions and tensor indices. Values are comma-separated inside brackets.

The parser also accepts the earlier `output identifier[27]0.1 0.2 0.3` format, so existing logs remain usable.

Convert a text result to JSON without TensorFlow:

```sh
python tools/check/tflite/consistency/export_result_json.py result.txt -o result.json
```

```json
{
  "cases": [
    {
      "tflite_model": "models/example.tflite",
      "tensors": [
        {"index": 27, "is_output": true, "values": [0.1, 0.2, 0.3]}
      ]
    }
  ]
}
```

Model paths are relative to the command's working directory. A single-case JSON object is also accepted. Export rejects empty logs; comparison rejects empty tensors, mismatched lengths, and non-finite values.

## Code responsibilities

- `results.py`: shared text/JSON parsing, independent of TensorFlow and pytest.
- `validation.py`: input construction, reference execution, and numerical comparison; imports TensorFlow only when inference is requested.
- `consistency_check.py`: pytest integration assertions.
- `conftest.py`: validation command-line options.
- `export_result_json.py`: JSON export entry point using `results.py`.

Each case runs the reference model once. Reading intermediate tensors enables preservation of all tensors, increasing memory use; do not use that mode for performance measurements. Integer error criteria are selected from the compared tensor's data type, not the input's data type.
