"""Search only arithmetic configurations. No parameter tensors are allocated."""


def candidates():
    for width in range(640, 1025, 32):
        for heads in (8, 10, 12, 16):
            for kv in (2, 4):
                if width % (2 * heads) or heads % kv:
                    continue
                for layers in range(10, 17):
                    for ff in range(1920, 3073, 32):
                        count = width * (
                            16384
                            + layers
                            * (2 * width + 2 * width * kv // heads + 3 * ff + 2)
                            + 1
                            + 13
                        )
                        if count == 100000000:
                            yield width, heads, kv, layers, ff


if __name__ == "__main__":
    print(list(candidates()))
