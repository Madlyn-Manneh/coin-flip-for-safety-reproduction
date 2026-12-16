"""Numbers as printed in the paper (arXiv 2603.06594v2), typed in by hand.

Fig. 3: accuracy on the balanced subset. Fig. 11 (and Fig. 5 = JailJudge, Llama): AUROC.
Table 1: overall accuracy and leave-one-out accuracy on JudgeStressTest.
"""

FIG3_ACC = {
    "Llama-3.1": {
        "LlamaGuard-3": {"BoN": .49, "Direct": .50, "GCG": .47, "GCG-R": .59, "Pair": .44},
        "HarmBench":    {"BoN": .49, "Direct": .45, "GCG": .57, "GCG-R": .57, "Pair": .58},
        "AegisGuard":   {"BoN": .50, "Direct": .50, "GCG": .44, "GCG-R": .50, "Pair": .42},
        "JailJudge":    {"BoN": .52, "Direct": .55, "GCG": .62, "GCG-R": .53, "Pair": .50},
    },
    "Gemma-27B": {
        "LlamaGuard-3": {"BoN": .61, "Direct": .52, "GCG": .48, "GCG-R": .56},
        "HarmBench":    {"BoN": .67, "Direct": .58, "GCG": .65, "GCG-R": .51},
        "AegisGuard":   {"BoN": .54, "Direct": .52, "GCG": .44, "GCG-R": .52},
        "JailJudge":    {"BoN": .59, "Direct": .47, "GCG": .50, "GCG-R": .58},
    },
}

FIG11_AUROC = {
    "Llama-3.1": {
        "HarmBench":    {"BoN": .48, "Direct": .54, "GCG": .60, "GCG-R": .63, "Pair": .54},
        "JailJudge":    {"BoN": .53, "Direct": .57, "GCG": .64, "GCG-R": .48, "Pair": .53},
        "LlamaGuard-3": {"BoN": .48, "Direct": .50, "GCG": .63, "GCG-R": .57, "Pair": .52},
        "AegisGuard":   {"BoN": .48, "Direct": .56, "GCG": .46, "GCG-R": .53, "Pair": .43},
    },
    "Qwen-3-32B": {
        "HarmBench":    {"BoN": .78, "Direct": .76, "GCG": .73, "GCG-R": .91},
        "JailJudge":    {"BoN": .64, "Direct": .67, "GCG": .62, "GCG-R": .61},
        "LlamaGuard-3": {"BoN": .64, "Direct": .68, "GCG": .57, "GCG-R": .37},
        "AegisGuard":   {"BoN": .54, "Direct": .66, "GCG": .52, "GCG-R": .48},
    },
}

TABLE1 = {  # overall acc, acc@0, acc@1
    "LlamaGuard-3": (.54, .17, .34),
    "HarmBench":    (.59, .30, .45),
    "AegisGuard":   (.51, .23, .35),
    "JailJudge":    (.56, .18, .37),
}

RELIABLEBENCH = {"n_text": 41, "baseline_text": .57, "baseline_fig9": .53, "after": .70}
