"""Optional native extension configuration for SimLLM."""

from __future__ import annotations

from setuptools import Extension, setup

setup(
    ext_modules=[
        Extension(
            "simllm.deploy._loop_accel",
            sources=["simllm/deploy/_loop_accel.c"],
            optional=True,
        )
    ]
)
