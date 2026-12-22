# Vision example

`decode -> model -> post`: synthetic frames, a segmentation network
(random weights: real compute cost, no download), argmax + colour mask.
`bench/chain_bench.py` runs the same stages in one process, as isolated
plugins on `nodecage.bus`, and as isolated processes that copy through sockets.

```
uv run nodecage run examples/vision --duration 10
uv run python bench/chain_bench.py --device cpu --model tiny --size 128 --iters 30
python bench/chain_bench.py --device cuda --model deeplab-mbv3   # Linux GPU, torchvision
```
