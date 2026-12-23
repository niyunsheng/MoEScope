# MoE Scope

[Open the interactive demo](https://niyunsheng.github.io/MoEScope/)

Trace how tokens move between ranks during a forward pass in DeepSeekMoE, Expert Choice MoE, LatentMoE, and Multi-head LatentMoE.

## Try it

The default view shows expert parallelism (EP). Set **EP ranks**, **Tokens / rank** and **Top-k**, then select a token to trace its path. Switch **Dispatcher** to compare All-to-All, AllGather and Flex / DeepEP with the same routes.

## Optional TP/SP examples

Open [TP 2](https://niyunsheng.github.io/MoEScope/?tp=2) or [TP 4](https://niyunsheng.github.io/MoEScope/?tp=4) to show the **TP/SP** control. Set it to `1` to return to the default view. TP splits each expert's hidden channels across ranks. Sequence parallelism (SP) gives each rank a distinct set of input tokens. Each lane represents one global rank, numbered by `global_rank = ep_rank * TP + tp_rank`.

Change **Dispatcher** to compare three [Megatron-Core communication strategies](https://github.com/NVIDIA/Megatron-LM/blob/612a1f2cbb76361dfb82f232d50dbb7076d504e3/megatron/core/transformer/moe/token_dispatcher.py). Try the same token in each example below. With EP 2 × TP 2 and four tokens per rank, R0 owns t0–t3, R1 owns t4–t7, R2 owns t8–t11 and R3 owns t12–t15. The router sends t1 to E6 and E5. R2 and R3 each hold one shard of both experts.

| Dispatcher | Before expert computation | After expert computation |
| --- | --- | --- |
| [All-to-All](https://niyunsheng.github.io/MoEScope/?tp=2&token=1) | EP All-to-All keeps the TP index fixed. R0 sends two rows for t1 to R2, one per expert. TP AllGather shares them with R3. | TP ReduceScatter sums each expert's partial outputs on R2. R2 combines the weighted contributions and returns one row to R0 via EP All-to-All. |
| [AllGather](https://niyunsheng.github.io/MoEScope/?tp=2&backend=allgather&token=1) | AllGather across the joint EP × TP group gives t1 to every rank. R2 and R3 select it for local expert computation. | ReduceScatter across the same group sums the weighted outputs and returns t1 to R0. R0 and R1 contribute zeros for t1. |
| [Flex / DeepEP](https://niyunsheng.github.io/MoEScope/?tp=2&backend=deepep&token=1) | Flex expands each expert route to all its TP shards. R0 sends t1 once to R2 and once to R3. Each destination reuses its copy for both experts. | Each destination sums its weighted expert contributions locally. Flex combines the partial sums for t1 at R0 across the joint EP × TP group. |

The diagram shows logical transfers. The exported CPU script uses PyTorch and Gloo to model the communication, including Flex's routing and aggregation. Running it requires no DeepEP kernels.

Each lane shows its global rank, EP and TP coordinates, and local experts. Select a transfer to inspect its endpoints. Changing TP keeps edited router rows whose IDs and widths still fit and fills the remaining rows from the original preset. Multi-head LatentMoE uses Head Parallel in place of EP.

In [Expert Choice](https://niyunsheng.github.io/MoEScope/?type=expert-choice&token=7), **Capacity** sets how many tokens each expert selects across all ranks. E0 and E2 both pick t7, while t0 and t1 get no routed output.

Set **Shared experts** to `1` to run one full-width expert per token outside EP routing. The default is `0`. With TP/SP, this branch uses its own TP AllGather and ReduceScatter for every dispatcher. For Multi-head LatentMoE, this optional branch joins after the output projection.

Select an operation to inspect its PyTorch code or download a runnable CPU script. **Copy link** shares your current settings and routes.

## Run locally

Open `index.html` directly, or run `npm run dev` and visit [localhost](http://127.0.0.1:5173/). The local server uses Python 3.

- `npm test` and `npm run check` run unit tests and syntax checks with Node.js 20+.
- `npm run test:torch` verifies the generated scripts with PyTorch and `torchrun`.
