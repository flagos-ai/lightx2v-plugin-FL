# SPDX-License-Identifier: Apache-2.0
"""Invoke the unchanged LightX2V CLI with official MAGI-2 model adapters."""


def main():
    import lightx2v_platform  # noqa: F401 - complete both registration stages

    from .adapter import activate

    with activate():
        from lightx2v.infer import main as native_main

        native_main()


if __name__ == "__main__":
    main()
