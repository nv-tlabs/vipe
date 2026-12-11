# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""World-frame 3D point tracks from a 4D prior's tracks and fixed cameras.

Tracks the prior calls static are fused to one world point each. Tracks it calls dynamic keep their pixel
position and get their depth along the viewing ray refined. Runs on CPU.
"""

from .refine import refine_tracks

__all__ = ["refine_tracks"]
