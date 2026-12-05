
# SPDX-License-Identifier: GPL-3.0-or-later
import pytest

from scripts.build_nvn_ps5 import (
    VULKAN_REQUIRED_SYMBOLS,
    select_vulkan_headers,
)


def make_headers(root, compatible):
    vulkan = root / "vulkan"
    vulkan.mkdir(parents=True)
    (root / "vk_video").mkdir()

    (vulkan / "vulkan.h").write_text(
        '#include "vulkan_core.h"'
    )

    symbols = VULKAN_REQUIRED_SYMBOLS if compatible else (
        "VkPhysicalDeviceLineRasterizationFeaturesEXT",
    )

    (vulkan / "vulkan_core.h").write_text(chr(10).join(symbols))
    return root


def test_selects_compatible_headers_over_old_headers(tmp_path):
    old = make_headers(tmp_path / "old", False)
    new = make_headers(tmp_path / "new", True)

    assert select_vulkan_headers(
        tmp_path, candidates=[old, new]
    ) == new.resolve()


def test_rejects_outdated_headers(tmp_path):
    old = make_headers(tmp_path / "old", False)

    with pytest.raises(RuntimeError, match="outdated headers"):
        select_vulkan_headers(tmp_path, candidates=[old])


def test_rejects_missing_headers(tmp_path):
    with pytest.raises(RuntimeError, match="missing Vulkan headers"):
        select_vulkan_headers(
            tmp_path, candidates=[tmp_path / "missing"]
        )


def test_rejects_incomplete_header_installation(tmp_path):
    root = make_headers(tmp_path / "incomplete", True)
    (root / "vk_video").rmdir()

    with pytest.raises(RuntimeError, match="missing vk_video"):
        select_vulkan_headers(tmp_path, candidates=[root])
