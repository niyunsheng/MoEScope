# MoE Scope

[Open the interactive demo](https://niyunsheng.github.io/MoEScope/)

Trace how tokens move between ranks during a forward pass in DeepSeekMoE, Expert Choice MoE, LatentMoE, and Multi-head LatentMoE.

## Try it

In the [DeepEP example](https://niyunsheng.github.io/MoEScope/?backend=deepep&token=1), token `t1` crosses from Rank 0 to Rank 1 once for both E6 and E5. Switch to **All-to-All** to see one row per expert on dispatch. On the return path, each expert rank sums contributions by token and sends one partial row per token to its owner.

Select [AllGather](https://niyunsheng.github.io/MoEScope/?backend=allgather) to collect all tokens on each rank, gather the selected rows into local expert batches, and reduce-scatter the locally summed results.

In [Expert Choice](https://niyunsheng.github.io/MoEScope/?type=expert-choice&token=7), **Capacity** sets how many tokens each expert selects across all ranks. E0 and E2 both pick t7, while t0 and t1 get no routed output.

Set **Shared experts** to `1` to run one full-width expert per token on its original rank. The default is `0`. For Multi-head LatentMoE, this optional branch joins after the output projection.

Select an operation to inspect its PyTorch code or download a runnable CPU script. **Copy link** shares your current settings and routes.

## Run locally

Open `index.html` directly, or run `npm run dev` and visit [localhost](http://127.0.0.1:5173/). The local server uses Python 3.

- `npm test` and `npm run check` run unit tests and syntax checks with Node.js 20+.
- `npm run test:torch` verifies the generated scripts with PyTorch and `torchrun`.
