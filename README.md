# LSB image watermarking

Install the dependency with `python -m pip install -r requirements.txt`.

```python
from lsb import embed_watermark, extract_watermark

embed_watermark("original.png", "watermarked.png", "My watermark")
print(extract_watermark("watermarked.png"))
```

Save the watermarked image as PNG to preserve the embedded bits.
