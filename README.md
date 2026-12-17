# MoE Scope

[Open the interactive demo](https://niyunsheng.github.io/MoEScope/)

Trace how tokens move between ranks during a forward pass in Standard MoE, LatentMoE, Multi-head LatentMoE, and FacetMoE.

## Try it

In the [DeepEP example](https://niyunsheng.github.io/MoEScope/?backend=deepep&token=1), token `t1` crosses from Rank 0 to Rank 1 once for both E6 and E5. Switch to **Standard All-to-All** to see one row per expert.

Edit the router to try another path. Select an operation to inspect its PyTorch code or download a runnable CPU script. **Copy link** shares your current settings and routes.

## Run locally

Open `index.html` directly, or run `npm run dev` and visit [localhost](http://127.0.0.1:5173/). The local server uses Python 3.

- `npm test` and `npm run check` run unit tests and syntax checks with Node.js 20+.
- `npm run test:torch` verifies the generated scripts with PyTorch and `torchrun`.
