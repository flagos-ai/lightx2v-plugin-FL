# SPDX-License-Identifier: Apache-2.0
"""Invoke the unchanged LightX2V CLI with official MAGI-2 model adapters."""
def main():
    from lightx2v_platform.base.global_var import AI_DEVICE
    from lightx2v.infer import main as native_main
    from .adapter import activate

    with activate():
        native_main()


if __name__ == "__main__":
    main()
