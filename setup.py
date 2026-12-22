# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Falcon Sparse project
"""Mark wheels containing our optional native libraries platform-specific."""

from pathlib import Path

from setuptools import Distribution, setup


class DistributionWithKernels(Distribution):
    def has_ext_modules(self):
        return any(Path("src/falcon_sparse/_native").glob("*.so"))


setup(distclass=DistributionWithKernels)
