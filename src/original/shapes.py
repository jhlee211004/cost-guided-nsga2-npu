"""Layer GEMM shapes (M, N, K): output is M x N, contraction depth K."""


def resnet50():
    """ResNet-50 @224x224, im2col'd. (name, M, N, K)"""
    L = []
    # conv1 7x7 s2: out 112x112, Cin 3, Cout 64
    L.append(("conv1", 112 * 112, 64, 3 * 7 * 7))
    # stages: (spatial, width, out_ch, n_blocks, in_ch_first)
    stages = [(56, 64, 256, 3, 64), (28, 128, 512, 4, 256),
              (14, 256, 1024, 6, 512), (7, 512, 2048, 3, 1024)]
    for si, (hw, w, oc, nb, in_first) in enumerate(stages):
        M = hw * hw
        for b in range(nb):
            cin = in_first if b == 0 else oc
            # 1x1 reduce
            L.append((f"s{si+1}b{b}_1x1a", M, w, cin))
            # 3x3
            L.append((f"s{si+1}b{b}_3x3", M, w, w * 9))
            # 1x1 expand
            L.append((f"s{si+1}b{b}_1x1b", M, oc, w))
            if b == 0:
                L.append((f"s{si+1}b{b}_down", M, oc, cin))
    L.append(("fc", 1, 1000, 2048))
    return L


def bert_base(S, ctx=None, heads=12, H=768, I=3072, layers=1):
    """BERT-base. S = query length (prefill: S=seq; decode: S=1).
    ctx = key/value length (defaults to S). One transformer block by default."""
    if ctx is None:
        ctx = S
    dh = H // heads
    L = []
    tag = f"S{S}C{ctx}"
    for l in range(layers):
        L.append((f"{tag}_qkv", S, 3 * H, H))
        L.append((f"{tag}_attn_qk", S * heads, ctx, dh))
        L.append((f"{tag}_attn_av", S * heads, dh, ctx))
        L.append((f"{tag}_proj", S, H, H))
        L.append((f"{tag}_ffn_up", S, I, H))
        L.append((f"{tag}_ffn_dn", S, H, I))
    return L


def tinyyolo_sample():
    return [("ty_layer", 43264, 32, 144)]


def workload(name):
    if name == "resnet50":
        return resnet50()
    if name == "bert_prefill":
        return bert_base(128)
    if name == "bert_decode":
        return bert_base(1, ctx=512)
    if name == "mix":
        return (resnet50() + bert_base(128) + bert_base(1, ctx=512)
                + tinyyolo_sample())
    raise ValueError(name)
