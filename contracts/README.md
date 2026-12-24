# Output contract

- `ocr_result.schema.json`: the MQTT payload, version 1.0.0.
- `validator.py`: the same rules without dependencies; the runtime checks every message with it.
- `samples/`: standard cases with an input, the expected output and the allowed error.

The samples describe model outputs, not images: `regions` are rectangles `[left, top, right, bottom]` in the detector's probability map, and `recognition` is the text the recognition model returns for each box, in reading order. They check everything between the models and the published message, on any CPU. Accuracy of the models themselves is not covered.

`tests/test_contract_samples.py` runs them against `core/`. Another implementation, such as the C++ app for reCamera 2002, can feed the same values into its own post-processing and compare with `expected`.
