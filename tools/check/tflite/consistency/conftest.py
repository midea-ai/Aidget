# Copyright (c) 2023-2026 Midea.
# SPDX-License-Identifier: Apache-2.0

"""Explicit options for the opt-in TensorFlow integration test."""


def pytest_addoption(parser):
    group = parser.getgroup("aidget")
    group.addoption(
        "--reference", default="result.txt", help="Aidget .txt or .json result path"
    )
    group.addoption(
        "--input-mode",
        choices=("ones", "linear"),
        default="ones",
        help="ones: generated demo; linear: deterministic ramp input",
    )
