# VRAM example

Two "big models" in one chain (`frames -> big_a -> logits -> big_b -> result`),
each a real segmentation network plus 3000 MB of ballast standing in for large
weights. With a 6 GB broker budget they cannot be resident together, so the VRAM
broker loads and unloads them in turn (network to host memory and back).

```
python bench/vram_bench.py --device cuda --model deeplab-r50 --budget-mb 6000   # Linux GPU
uv run python bench/vram_bench.py --device cpu --frames 20                     # harness check
```
