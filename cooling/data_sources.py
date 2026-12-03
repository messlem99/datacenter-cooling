"""Recreate the bundled public workload and thermal datasets."""

import argparse
import csv
from datetime import datetime
from hashlib import sha256
from io import StringIO
from pathlib import Path
from urllib.request import Request, urlopen


AZURE = "https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_conv_1week.csv"
THERMAL = (
    "https://raw.githubusercontent.com/APMonitor/arduino/"
    "f36e65a70dd7122d1829883899e40e56bf6c4279/"
    "2_Regression/Energy_balance_MIMO/Python_minimize/data.txt"
)


AZURE_SOURCES = (
    (
        0,
        "deff8d9847cfcfd0802ac25ae7b06b8511d6dc2ff2f969385c831559205814be",
        "2024-05-12T00:00:00+00:00",
        4320,
    ),
    (
        350000000,
        "1b9ef880bf7bc5f19c62ea9b21051b8c3a4467e5161ac36b983e9da4f8c541d5",
        "2024-05-14T08:00:00+00:00",
        2160,
    ),
    (
        750000000,
        "030644c2a82c2144e781e6d77fc580437723447ff8ea1dda282b7f07ae381adc",
        "2024-05-16T10:00:00+00:00",
        2160,
    ),
)
THERMAL_EXCITATION = (
    "https://raw.githubusercontent.com/APMonitor/arduino/"
    "f36e65a70dd7122d1829883899e40e56bf6c4279/"
    "2_Regression/2nd_order_MIMO/GEKKO/data.txt"
)


def download(url, digest, byte_range=None):
    request = Request(url, headers={} if byte_range is None else {"Range": byte_range})
    with urlopen(request, timeout=30) as response:
        payload = response.read(33_554_433)
    if sha256(payload).hexdigest() != digest:
        raise ValueError(f"Unexpected source checksum for {url}")
    return payload.decode("utf-8", errors="strict")


def workload(text):
    buckets = [[0, 0, 0] for _ in range(4320)]
    origin = None
    for index, row in enumerate(csv.DictReader(StringIO(text))):
        timestamp = datetime.fromisoformat(row["TIMESTAMP"])
        if origin is None:
            origin = timestamp.replace(microsecond=0)
        bucket = int((timestamp - origin).total_seconds()) // 5
        if bucket >= len(buckets):
            return ([5 * i, *tokens] for i, tokens in enumerate(buckets))
        buckets[bucket][index % 3] += int(row["ContextTokens"]) + int(row["GeneratedTokens"])
    raise ValueError("Source range does not cover the specified six-hour window")


def arrival_window(text, start, intervals):
    origin = datetime.fromisoformat(start)
    buckets = [[0, 0, 0] for _ in range(intervals)]
    arrivals = 0
    for timestamp, input_tokens, _ in csv.reader(StringIO(text.split("\n", 1)[1])):
        offset = (datetime.fromisoformat(timestamp) - origin).total_seconds()
        if offset < 0:
            continue
        bucket = int(offset // 5)
        if bucket >= intervals:
            return [(start, 5 * i, *tokens) for i, tokens in enumerate(buckets)]
        buckets[bucket][arrivals % 3] += int(input_tokens)
        arrivals += 1
    raise ValueError(f"Source does not cover the specified window starting {start}")


def heater_rows(text):
    samples = csv.reader(StringIO(text))
    next(samples)
    return ([f"{float(value):.9f}" for value in row[:5]] for row in samples)


def reconstruct(output):
    windows = []
    for offset, digest, start, intervals in AZURE_SOURCES:
        trace = download(AZURE, digest, f"bytes={offset}-{offset+33554431}")
        if offset == 0:
            azure = trace
        windows.extend(arrival_window(trace, start, intervals))
    thermal = download(THERMAL, "10278caee2b095cca028e19acd9146157a75cdd8426e0490231de7a9def8ebdc")
    excitation = download(
        THERMAL_EXCITATION, "60d009e96a592c3379cf2808cc06180ff517fd28b133eea9edf7038ce2d76b01"
    )
    output.mkdir(parents=True, exist_ok=True)
    temperature_header = (
        "time_s",
        "heater_1_pct",
        "heater_2_pct",
        "temperature_1_c",
        "temperature_2_c",
    )
    tokens_header = ("time_s", "rack_1_tokens", "rack_2_tokens", "rack_3_tokens")
    datasets = (
        ("azure_chat_5s.csv", tokens_header, workload(azure)),
        ("azure_input_5s.csv", ("window_start", *tokens_header), windows),
        ("tclab_two_heater.csv", temperature_header, heater_rows(thermal)),
        ("tclab_random_steps.csv", temperature_header, heater_rows(excitation)),
    )
    for name, header, rows in datasets:
        with (output / name).open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("datasets"))
    args = parser.parse_args()
    reconstruct(args.output)


if __name__ == "__main__":
    main()
